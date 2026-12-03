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
  # inline mean/std literals for -cind (onnx2tf evals them as python)
  $vals = & $PyTf -c @"
import numpy as np
d = r'$CalibDir'
def lit(p): return repr(np.load(p).astype(float).tolist())
for k in ('sp','gl','mk'):
    print(f'{k.upper()}M=' + lit(d+r'\%s_mean.npy' % k))
    print(f'{k.upper()}S=' + lit(d+r'\%s_std.npy' % k))
"@ 2>$null
  $map = @{}
  foreach ($line in ($vals -split "`n")) { if ($line -match "^(\w+)=(.*)$") { $map[$Matches[1]] = $Matches[2] } }
  if ($map.Count -lt 6) { throw "failed to load calibration stats from $CalibDir" }
}

$models = Get-ChildItem $InDir -File | Where-Object { $_.Extension -eq ".gz" -and $_.Name -match "\.(bin|txt)\.gz$" }
foreach ($m in $models) {
  $base = $m.Name -replace "\.(bin|txt)\.gz$", ""
  $ext = if ($Mode -eq "dlc") { "_f16.dlc" } else { "_int8.tflite" }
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
    $exp = Join-Path $tmp ("exp_" + $base)
    & $PyTf -m onnx2tf -i $onnx -o $exp -oiqt -qt per-channel `
      -cind InputSpatial (Join-Path $CalibDir "sp.npy") $map['SPM'] $map['SPS'] `
      -cind InputGlobal  (Join-Path $CalibDir "gl.npy") $map['GLM'] $map['GLS'] `
      -cind InputMask    (Join-Path $CalibDir "mk.npy") $map['MKM'] $map['MKS'] `
      > (Join-Path $tmp ("o2tf_" + $base + ".log")) 2>&1
    $tfl = Get-ChildItem $exp -Filter "*dynamic_range_quant*.tflite" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($tfl) { Copy-Item $tfl.FullName $out -Force; Write-Output "  OK $([math]::Round((Get-Item $out).Length/1MB,1))MB" }
    else { Write-Output "  O2TF FAILED (log: $tmp\o2tf_$base.log)" }
  }
}
Write-Output "=== done. output in $OutDir ==="
Get-ChildItem $OutDir -File -ErrorAction SilentlyContinue | ForEach-Object { "  $([math]::Round($_.Length/1MB,1))MB $($_.Name)" }
