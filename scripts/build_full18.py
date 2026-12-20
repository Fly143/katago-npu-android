#!/usr/bin/env python3
"""build_full18.py -- 完整图（head 在图内）量化，对齐官方结构。

与 build_tap_sel16.py 的区别：
  * 不切 tap，保留完整 head（policy/value/score/ownership 全在图内）
  * 输出 5 个头，而不是 3 个 tap
  * 输入是 InputSpatial / InputMask / InputGlobal（不是 tap-split 的 ginputresult）

官方 v1.20.5 的 DLC 就是这个结构（PartitionedCall/OutputOp* 三个输出）。

实测对照（BadukAI eng8 + SNPE 2.51，4 线程，400 visits）：
  官方 b18（v1.20.5）  head 在图内   384.56 nnEvals/s
  本方案（完整图）      head 在图内   356.74 nnEvals/s   -7.2%
  旧 tap-split         head 在 CPU   348.96 nnEvals/s   -9.3%

精度（q000：单白子 D16，贴目 7.5）：
  官方    whiteWin 1.000000  whiteLead 34.901
  本方案  whiteWin 1.000000  whiteLead 34.167
  tap-split whiteWin 0.991537 whiteLead 15.599

Usage:
  python scripts/build_full18.py <tag> [substr1,substr2,...]

环境变量：
  KATAGO_TMP    临时目录（默认 D:\\DS\\_tmp）
  QAIRT_SDK     QAIR/T 安装路径
  CALIB_IL      校准列表（默认 _tmp/calib_set/input_list_c.txt）
  FULL_ONNX     完整图 onnx（默认 _tmp/bf2.onnx）
  BASE_ENC      基准编码 JSON（默认 _tmp/b18_taps_c_i8c_encoding.json）

前置：pool_rewrite.py + mask_const.py 改写后的完整图（_tmp/bf2.onnx）。
"""
import json
import os
import subprocess
import sys

TMP = os.environ.get("KATAGO_TMP", r"D:\DS\_tmp")
SDK = os.environ.get("QAIRT_SDK", r"D:\DS\tools\qairt\qairt\2.51.0.260929")
PY = os.environ.get("KATAGO_PY", r"D:\DS\venv310\Scripts\python.exe")
BIN = SDK + r"\bin\x86_64-windows-msvc"

ONNX = os.environ.get("FULL_ONNX", TMP + r"\bf2.onnx")
IL = os.environ.get("CALIB_IL", TMP + r"\calib_set\input_list_c.txt")
BASE_ENC = os.environ.get("BASE_ENC", TMP + r"\b18_taps_c_i8c_encoding.json")

# 完整图的 5 个输出头
OUTS = [
    "OutputPolicy",
    "OutputValue",
    "OutputScoreValue",
    "OutputOwnership",
    "OutputPolicyPass",
]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-1200:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    tag = sys.argv[1]
    subs = [s for s in sys.argv[2].split(",") if s] if len(sys.argv) > 2 else []

    F32 = TMP + rf"\full_{tag}_f32.dlc"
    I8 = TMP + rf"\full_{tag}_i8c.dlc"
    OVR = TMP + rf"\full_{tag}_override.json"

    base = json.load(open(BASE_ENC))["activation_encodings"]
    act = {}
    n16 = 0
    for name, v in base.items():
        v = v[0] if isinstance(v, list) else v
        lo, hi = v["min"], v["max"]
        hit = any(s in name for s in subs)
        bw = 16 if (hit and hi > lo) else 8
        if bw == 16:
            n16 += 1
        scale = (hi - lo) / float((1 << bw) - 1)
        act[name] = [{"bitwidth": bw, "min": lo, "max": hi,
                      "scale": scale, "offset": round(-lo / scale)}]
    json.dump({"activation_encodings": act, "param_encodings": {}},
              open(OVR, "w"), indent=2)
    print(f"[{tag}] 16-bit tensors: {n16}  substrings={subs}")

    if os.path.exists(F32):
        os.remove(F32)
    args = [PY, TMP + r"\conv_wrap.py",
            "--input_network", ONNX, "--output_path", F32,
            "-d", "InputSpatial", "1,22,19,19",
            "-d", "InputMask", "1,1,19,19",
            "-d", "InputGlobal", "1,19,1,1"]
    for o in OUTS:
        args += ["--out_name", o]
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
