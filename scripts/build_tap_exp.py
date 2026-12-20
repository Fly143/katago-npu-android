"""Parameterized v4 build: try different quantiser settings.

Usage:
  python build_exp.py <tag> [act_calib] [param_calib] [bias_bw] [extra...]

Example:
  python build_exp.py mse mse min-max 8
  python build_exp.py mse16 mse min-max 16

Produces <KATAGO_TMP>/exp_<tag>.dlc and prints the tap encodings.
"""
import json
import os
import subprocess
import sys
import glob

SDK = r"D:\DS\tools\qairt\qairt\2.51.0.260929"
PY = r"D:\DS\venv310\Scripts\python.exe"
BIN = SDK + r"\bin\x86_64-windows-msvc"
ONNX = r"D:\DS\_tmp\b18_taps_pool_c.onnx"
IL = os.environ.get("CALIB_IL", r"D:\DS\_tmp\calib_set\input_list_c.txt")
TAPS = ["model.policy_head.conv1p/918",
        "model.policy_head.biasg/bias/921",
        "model.value_head.conv1/944"]

env = dict(os.environ)
env["PYTHONPATH"] = SDK + r"\lib\python"
env["PATH"] = BIN + os.pathsep + env["PATH"]
env["QNN_SDK_ROOT"] = SDK


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-800:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def main():
    tag = sys.argv[1]
    act_calib = sys.argv[2] if len(sys.argv) > 2 else "min-max"
    param_calib = sys.argv[3] if len(sys.argv) > 3 else "min-max"
    bias_bw = sys.argv[4] if len(sys.argv) > 4 else "8"
    w_bw = os.environ.get("W_BW", "8")
    extra = sys.argv[5:]

    F32 = rf"D:\DS\_tmp\exp_{tag}_f32.dlc"
    I8 = rf"D:\DS\_tmp\exp_{tag}_i8c.dlc"

    # convert (f32) -- reuse the already-converted v4 f32 if present
    base_f32 = r"D:\DS\_tmp\b18_taps_c_f32.dlc"
    if not os.path.exists(base_f32):
        args = [PY, r"D:\DS\_tmp\conv_wrap.py",
                "--input_network", ONNX, "--output_path", base_f32,
                "-d", "InputSpatial", "1,22,19,19",
                "-d", "InputMask", "1,1,19,19",
                "-d", "ginputresult", "1,384,1,1"]
        for t in TAPS:
            args += ["--out_name", t]
        run(args)
    print("using f32:", base_f32, os.path.getsize(base_f32))

    if os.path.exists(I8):
        os.remove(I8)
    cmd = [PY, BIN + r"\qairt-quantizer",
           "--input_dlc", base_f32, "--output_dlc", I8,
           "--input_list", IL,
           "--act_quantizer_calibration", act_calib,
           "--act_quantizer_schema", "asymmetric",
           "--param_quantizer_calibration", param_calib,
           "--param_quantizer_schema", "asymmetric",
           "--apply_algorithms", "cle",
           "--use_per_channel_quantization",
           "--target_backend", "HTP",
           "--act_bitwidth", os.environ.get("A_BW","8"), "--weights_bitwidth", w_bw,
           "--bias_bitwidth", bias_bw, "--float_bitwidth", "32",
           "--dump_encoding_json"] + extra
    run(cmd)
    print(f"[{tag}] i8 size:", os.path.getsize(I8))
    enc = I8.replace(".dlc", "_encoding.json")
    if os.path.exists(enc):
        doc = json.load(open(enc))
        for t in TAPS:
            v = doc.get("activation_encodings", {}).get(t)
            if v:
                v = v[0] if isinstance(v, list) else v
                print(f"  {t[-14:]} min={v['min']:.3f} max={v['max']:.3f} scale={v['scale']:.5f}")


if __name__ == "__main__":
    main()
