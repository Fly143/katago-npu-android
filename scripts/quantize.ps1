<#
.SYNOPSIS
  Batch-quantize KataGo weights into dlc (f16) or tflite (fp32 heads + int8 weights).

.DESCRIPTION
  For each *.bin.gz / *.txt.gz in -InDir:
    1. copy to an ASCII temp path (the katago exporter cannot open non-ASCII paths)
    2. dumponnx  -> onnx
    3. convert:
         -Mode dlc    : snpe-onnx-to-dlc --float_bitwidth16  -> <name>_f16.dlc
         -Mode tflite : onnx2tf -oiqt (dynamic-range int8 weights, fp32 heads)
                        with per-channel calibration from -CalibDir
                        -> <name>_int8.tflite
  Outputs go to -OutDir. Already-converted models are skipped.

.PREREQUISITES
  - QAIRT SDK2.51 (set $QnnSdk), python env with onnx/protobuf for snpe tools,
    python env with onnx2tf+tensorflow for tflite, and the built katago.exe
    (dumponnx) from this repo.
  - calibration data: scripts/make_calibration.py --dumps <dump_dir> --out <calib_dir>

.EXAMPLE
  powershell -File scripts\quantize.ps1 -Mode dlc -InDir D:\models\in -OutDir D:\models\out
  powershell -File scripts\quantize.ps1 -Mode tflite -InDir D:\models\in -OutDir D:\models\out `
      -CalibDir D:\calib -QnnSdk D:\tools\qairt\qairt\2.51.0.260929 `
      -PySnpe D:\venv310\Scripts\python.exe -PyTf D:\venv-quant\Scripts\python.exe `
      -Katago D:\repo\build\katago.exe
#>
param(
  [Parameter(Mandatory=$true)][ValidateSet("dlc","tflite")][string]$Mode,
  [Parameter(Mandatory=$true)][string]$InDir,
  [Parameter(Mandatory=$true)][string]$OutDir,
  [string]$CalibDir = "",
  [string]$QnnSdk = "D:\DS\tools\qairt\qairt\2.51.0.260929",
  [string]$PySnpe = "D:\DS\venv310\Scripts\python.exe",
  [string]$PyTf = "D:\DS\venv-quant\Scripts\python.exe",
  [string]$Katago = "D:\DS\katago-npu-android\build-onnx-big\katago.exe",
  [int]$Board = 19
)
$ErrorActionPreference = "Continue"
$env:PYTHONPATH = "$QnnSdk\lib\python"
$env:PATH = "$QnnSdk\bin\x86_64-windows-msvc;$env:PATH"
$env:QNN_SDK_ROOT = $QnnSdk
$env:PYTHONIOENCODING = "utf-8"
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$conv = "$QnnSdk\bin\x86_64-windows-msvc\snpe-onnx-to-dlc"
# ASCII work dir on a data drive: the katago exporter cannot write under the
# user Temp path on some machines (permission), and inputs must be ASCII anyway.
$tmp = "D:\DS\_tmp\kquant"
New-Item -ItemType Directory -Force -Path $tmp, $OutDir | Out-Null
$out5 = @("--out_node","OutputPolicyPass","--out_node","OutputPolicy","--out_node","OutputValue",
          "--out_node","OutputScoreValue","--out_node","OutputOwnership")

if ($Mode -eq "tflite") {
  if (-not $CalibDir -or -not (Test-Path (Join-Path $CalibDir "sp.npy"))) {
    throw "tflite mode needs -CalibDir with sp/gl/mk npy (see scripts/make_calibration.py)"
  }
  # onnx2tf feeds the calibration arrays to the NHWC model verbatim, so build
  # NHWC-layout copies once. Two pitfalls this avoids (both cost a full rerun):
  #  * NCHW arrays -> conv prepare fails: "input_channel % filter_input_channel"
  #  * any (x-mean)/std normalization -> the net consumes RAW features, so the
  #    stats must be identity (mean 0 / std 1); quantize_tflite_int8 --cind-raw
  #    passes scalar 0.0/1.0 literals.
  & $PyTf -c @"
import numpy as np
c = r'$CalibDir'
sp = np.load(c + r'\sp.npy'); gl = np.load(c + r'\gl.npy'); mk = np.load(c + r'\mk.npy')
np.save(c + r'\sp_t.npy', np.transpose(sp, (0,2,3,1)))
np.save(c + r'\gl_t.npy', gl.reshape(gl.shape[0], gl.shape[1]))
np.save(c + r'\mk_t.npy', np.transpose(mk, (0,2,3,1)))
"@ 2>$null
  if (-not (Test-Path (Join-Path $CalibDir "sp_t.npy"))) { throw "failed to build NHWC calibration arrays" }
}

$models = Get-ChildItem $InDir -File | Where-Object { $_.Extension -eq ".gz" -and $_.Name -match "\.(bin|txt)\.gz$" }
foreach ($m in $models) {
  $base = $m.Name -replace "\.(bin|txt)\.gz$", ""
  $ext = if ($Mode -eq "dlc") { "_f16.dlc" } else { "_i8.tflite" }
  $out = Join-Path $OutDir ($base + $ext)
  Write-Output "=== [$Mode] $($m.Name) ==="
  if (Test-Path $out) { Write-Output "  exists, skip"; continue }

  # ASCII staging (katago.exe cannot open non-ASCII paths)
  $srcA = Join-Path $tmp $m.Name
  Copy-Item $m.FullName $srcA -Force
  $onnx = Join-Path $tmp ($base + ".onnx")

  & $Katago dumponnx -model $srcA -out $onnx -nn-x-len $Board -nn-y-len $Board -skip-scale8 2>&1 | Select-Object -Last 1
  if (-not (Test-Path $onnx)) { Write-Output "  DUMP FAILED"; continue }

  if ($Mode -eq "dlc") {
    $o = (& $PySnpe $conv --input_network $onnx -o $out `
      -d InputSpatial "1,22,$Board,$Board" -d InputGlobal "1,19,1,1" -d InputMask "1,1,$Board,$Board" `
      @out5 --float_bitwidth 16 --optimization_pass_mode ir_optimizer_disable 2>&1 | Out-String)
    if ($o -match "WRITE_SUCCESS") { Write-Output "  OK $([math]::Round((Get-Item $out).Length/1MB,1))MB" }
    else { Write-Output "  CONVERT FAILED"; ($o -split "`n") | Where-Object { $_ -match "ERROR" } | Select-Object -First 3 | ForEach-Object { "    $($_.Trim())" } }
  } else {
    # 1) flatten InputGlobal to rank-2 so the quantizer cannot mis-read the
    #    [batch,19,1,1] NCHW input as NHWC (C=1); failure is not fatal.
    $g2 = Join-Path $tmp ($base + "_g2.onnx")
    & $PySnpe (Join-Path $PSScriptRoot "flatten_global_input.py") --in $onnx --out $g2 2>&1 | Select-Object -Last 1
    $qin = if (Test-Path $g2) { $g2 } else { $onnx }

    # 2) full int8 (float32 IO, int8 weights+activations) with raw calibration
    $exp = Join-Path $tmp ("exp_" + $base)
    & $PyTf (Join-Path $PSScriptRoot "quantize_tflite_int8.py") --onnx $qin --outdir $exp --cind-raw --qt per-channel `
      --sp-npy (Join-Path $CalibDir "sp_t.npy") --sp-mean (Join-Path $CalibDir "sp_mean.npy") --sp-std (Join-Path $CalibDir "sp_std.npy") `
      --gl-npy (Join-Path $CalibDir "gl_t.npy") --gl-mean (Join-Path $CalibDir "gl_mean.npy") --gl-std (Join-Path $CalibDir "gl_std.npy") `
      --mk-npy (Join-Path $CalibDir "mk_t.npy") --mk-mean (Join-Path $CalibDir "mk_mean.npy") --mk-std (Join-Path $CalibDir "mk_std.npy") `
      > (Join-Path $tmp ("o2tf_" + $base + ".log")) 2>&1
    $tfl = Get-ChildItem $exp -Filter "*_integer_quant.tflite" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $tfl) {
      Write-Output "  INT8 FAILED (log: $tmp\o2tf_$base.log)"
      continue
    }
    # 3) the int8 converter reorders graph outputs; the engine reads them
    #    positionally, so restore the canonical order.
    $tmpOrdered = Join-Path $tmp ($base + "_ordered.tflite")
    & $PyTf (Join-Path $PSScriptRoot "reorder_tflite_outputs.py") --in $tfl.FullName --out $tmpOrdered 2>&1 | Select-Object -Last 1
    if (-not (Test-Path $tmpOrdered)) { Write-Output "  REORDER FAILED"; continue }
    Copy-Item $tmpOrdered $out -Force
    # 4) metadata-only sidecar stub (the split stub carries head weights and
    #    would push the engine into its trunk-only path; full-model exports
    #    need the tiny metadata stub so the engine uses the model's own heads)
    $stub = Join-Path $OutDir ($base + "_i8.bin.gz")
    & $PySnpe (Join-Path $PSScriptRoot "make_snpe_stub.py") --name $base --out $stub 2>&1 | Select-Object -Last 1
    Write-Output "  OK $([math]::Round((Get-Item $out).Length/1MB,1))MB + stub"
  }
}
Write-Output "=== done. output in $OutDir ==="
Get-ChildItem $OutDir -File -ErrorAction SilentlyContinue | ForEach-Object { "  $([math]::Round($_.Length/1MB,1))MB $($_.Name)" }
