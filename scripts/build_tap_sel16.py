#!/usr/bin/env python3
"""build_tap_sel16.py -- 16-bit activations for a chosen SET of tensors.

Unlike build_tap_blk16.py (which widens whole trunk blocks by index), this one
takes tensor-name substrings, so a handful of outliers can be widened without
paying for a whole block.

Why this exists: the `gpsum` tensors (global-pool sums, `AveragePool(19x19)*361`)
have enormous ranges -- block 11 spans [-97, 3079], block 8 [-106, 1143] -- so
their 8-bit step is 12.45. After the in-graph `/361` that error lands at 0.0173,
which is the same order as the gpool output's own 8-bit step (0.0345). In other
words gpsum quantisation noise dominates the gpool path. Widening just those 7
tensors to 16-bit drops the propagated error to 6.7e-5 (514x below the gpool
step) at the cost of 7 tensors.

Usage:
  python scripts/build_tap_sel16.py <tag> <substr1,substr2,...>

Example:
  python scripts/build_tap_sel16.py gpsum16 gpsum

Reads the baseline encodings from <TMP>/b18_taps_c_i8c_encoding.json (produced
by `build_t8pc.py all`, which passes --dump_encoding_json), rewrites the
selected tensors to 16-bit, and re-quantises.
"""
import json
import os
import subprocess
import sys

TMP = os.environ.get("KATAGO_TMP", r"D:\DS\_tmp")
SDK = os.environ.get("QAIRT_SDK", r"D:\DS\tools\qairt\qairt\2.51.0.260929")
PY = os.environ.get("KATAGO_PY", r"D:\DS\venv310\Scripts\python.exe")
BIN = SDK + r"\bin\x86_64-windows-msvc"
ONNX = os.environ.get("TAP_ONNX", TMP + r"\b18_taps_pool_c.onnx")
IL = os.environ.get("CALIB_IL", TMP + r"\calib_set\input_list_c.txt")
BASE_ENC = os.environ.get("BASE_ENC", TMP + r"\b18_taps_c_i8c_encoding.json")
TAPS = ["model.policy_head.conv1p/918",
        "model.policy_head.biasg/bias/921",
        "model.value_head.conv1/944"]
RANGES = {
    "model.policy_head.conv1p/918": (-16.0, 10.0),
    "model.policy_head.biasg/bias/921": (-12.0, 11.0),
    "model.value_head.conv1/944": (-70.0, 60.0),
}

env = dict(os.environ)
env["PYTHONPATH"] = SDK + r"\lib\python"
env["PATH"] = BIN + os.pathsep + env["PATH"]
env["QNN_SDK_ROOT"] = SDK


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                       encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-900:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    tag = sys.argv[1]
    sel = sys.argv[2]
    # Two selection modes:
    #   "gpsum,normactconvq"  -> tensor-name substrings
    #   "scale>0.15"          -> widen every tensor whose 8-bit step exceeds it
    min_scale = None
    subs = []
    if sel.startswith("scale>"):
        min_scale = float(sel.split(">", 1)[1])
    else:
        subs = [s for s in sel.split(",") if s]
    F32 = TMP + rf"\exp_{tag}_f32.dlc"
    I8 = TMP + rf"\exp_{tag}_i8c.dlc"
    OVR = TMP + rf"\override_{tag}.json"

    base = json.load(open(BASE_ENC))["activation_encodings"]
    act = {}
    n16 = 0
    for name, v in base.items():
        v = v[0] if isinstance(v, list) else v
        lo, hi = v["min"], v["max"]
        hit = (min_scale is not None and (hi - lo) / 255.0 > min_scale) or \
              (min_scale is None and any(s in name for s in subs))
        if hit and hi > lo:
            bw = 16
            n16 += 1
        else:
            bw = 8
        scale = (hi - lo) / float((1 << bw) - 1)
        act[name] = [{"bitwidth": bw, "min": lo, "max": hi,
                      "scale": scale, "offset": round(-lo / scale)}]
    for name, (lo, hi) in RANGES.items():
        # Keep the bitwidth the selection above chose for this tensor; only
        # override the range. Otherwise a tap selected for 16-bit silently
        # falls back to 8-bit.
        bw = 16 if (act.get(name) and act[name][0]["bitwidth"] == 16) else 8
        scale = (hi - lo) / float((1 << bw) - 1)
        act[name] = [{"bitwidth": bw, "min": lo, "max": hi,
                      "scale": scale, "offset": round(-lo / scale)}]
    json.dump({"activation_encodings": act, "param_encodings": {}},
              open(OVR, "w"), indent=2)
    print(f"[{tag}] 16-bit tensors: {n16}  "
          f"({'scale>' + str(min_scale) if min_scale is not None else 'substrings: ' + str(subs)})")

    if os.path.exists(F32):
        os.remove(F32)
    args = [PY, TMP + r"\conv_wrap.py",
            "--input_network", ONNX, "--output_path", F32,
            "-d", "InputSpatial", "1,22,19,19",
            "-d", "InputMask", "1,1,19,19",
            "-d", "ginputresult", "1,384,1,1"]
    for t in TAPS:
        args += ["--out_name", t]
    args += ["--quantization_overrides", OVR]
    run(args)
    print("f32 size:", os.path.getsize(F32))

    if os.path.exists(I8):
        os.remove(I8)
    cmd = [PY, BIN + r"\qairt-quantizer",
           "--input_dlc", F32, "--output_dlc", I8,
           "--input_list", IL,
           "--act_quantizer_calibration", "min-max",
           "--act_quantizer_schema", "asymmetric",
           "--param_quantizer_calibration", "min-max",
           "--param_quantizer_schema", "asymmetric",
           "--apply_algorithms", "cle",
           "--use_per_channel_quantization",
           "--target_backend", "HTP",
           "--act_bitwidth", "8", "--weights_bitwidth", "8",
           "--bias_bitwidth", "8", "--float_bitwidth", "32"]
    run(cmd)
    print(f"[{tag}] i8 size:", os.path.getsize(I8))

    # ---- HTP 离线缓存（必须，否则运行期 HTP 算不出结果）----
    # 实测：不跑这一步时 SNPE Build 会返回 OK，但 HTP 执行后三个 tap 输出
    # 恒为量化零点（OUTG1=128 / OUTP1=185 / OUTV1=135），CPU runtime 下
    # 数值正常。表现为 winrate 恒为 0、policy 均匀。缺这一步的典型日志：
    #   ValidateCache -> FAIL  error 1700
    #   QnnDsp <E> unexpected GraphHtpSettings option 66
    # --htp_socs 必须覆盖目标 SoC（SM8550 -> v73，SM8850 -> v81）。
    HTP = TMP + rf"\exp_{tag}_i8c_htp.dlc"
    if os.path.exists(HTP):
        os.remove(HTP)
    socs = os.environ.get("HTP_SOCS", "sm8550")
    vtcm = os.environ.get("VTCM_OVERRIDE")
    prep = [BIN + r"\snpe-dlc-graph-prepare.exe",
            "--input_dlc", I8, "--output_dlc", HTP,
            "--htp_socs", socs]
    for t in TAPS:
        prep += ["--set_output_layers", t]
    if vtcm:
        prep += ["--vtcm_override", vtcm]
    run(prep)
    if not os.path.exists(HTP):
        raise SystemExit(f"[{tag}] HTP prepare failed (no {HTP})")
    print(f"[{tag}] htp size:", os.path.getsize(HTP), "socs:", socs)
    # 引擎按同基名找 .dlc，这里直接把 prepared 版本作为交付物
    if os.path.exists(I8):
        os.remove(I8)
    os.rename(HTP, I8)


if __name__ == "__main__":
    main()
