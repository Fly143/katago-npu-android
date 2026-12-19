"""Build v4 with 16-bit activations for selected trunk blocks.

Hypothesis: the trunk's internal quantisation is the accuracy bottleneck
(tap-precision experiments all came back neutral). Widening the bitwidth for the
last few blocks -- the ones feeding the taps -- should recover accuracy at a
small speed cost.

Usage: python build_blk16.py <tag> <block1,block2,...>
"""
import json
import os
import subprocess
import sys
import re

SDK = r"D:\DS\tools\qairt\qairt\2.51.0.260929"
PY = r"D:\DS\venv310\Scripts\python.exe"
BIN = SDK + r"\bin\x86_64-windows-msvc"
ONNX = r"D:\DS\_tmp\b18_taps_pool_c.onnx"
IL = r"D:\DS\_tmp\calib_set\input_list_c.txt"
BASE_ENC = r"D:\DS\_tmp\b18_taps_c_i8c_encoding.json"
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
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-900:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def main():
    tag = sys.argv[1]
    blocks = {int(x) for x in sys.argv[2].split(",")}
    F32 = rf"D:\DS\_tmp\exp_{tag}_f32.dlc"
    I8 = rf"D:\DS\_tmp\exp_{tag}_i8c.dlc"
    OVR = rf"D:\DS\_tmp\override_{tag}.json"

    base = json.load(open(BASE_ENC))["activation_encodings"]
    act = {}
    n16 = 0
    for name, v in base.items():
        v = v[0] if isinstance(v, list) else v
        lo, hi = v["min"], v["max"]
        m = re.search(r"blocks\.(\d+)", name)
        b = int(m.group(1)) if m else -1
        if b in blocks and hi > lo:
            bw = 16
            n16 += 1
        else:
            bw = 8
        scale = (hi - lo) / float((1 << bw) - 1)
        zp = round(-lo / scale)
        act[name] = [{"bitwidth": bw, "min": lo, "max": hi, "scale": scale, "offset": zp}]
    for name, (lo, hi) in RANGES.items():
        scale = (hi - lo) / 255.0
        act[name] = [{"bitwidth": 8, "min": lo, "max": hi, "scale": scale, "offset": round(-lo / scale)}]
    json.dump({"activation_encodings": act, "param_encodings": {}}, open(OVR, "w"), indent=2)
    print(f"[{tag}] 16-bit tensors: {n16} (blocks {sorted(blocks)})")

    if os.path.exists(F32):
        os.remove(F32)
    args = [PY, r"D:\DS\_tmp\conv_wrap.py",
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


if __name__ == "__main__":
    main()
