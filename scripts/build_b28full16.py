#!/usr/bin/env python3
"""build_b28full16.py -- b28 完整图 + value head v1 支路 16-bit（HTP 定案）。

为什么需要这个脚本
------------------
b28c512nbt 在 HTP 上**只能走完整图**（head 在图内）。tap-split 图
（3 个输出：OUTP1/OUTG1 各 23104 元素、OUTV1 46208 元素）在 HTP 上输出恒为
量化零点 —— 见 docs/Pitfalls.md §3.16。

完整图的 ownership 头在 8-bit 下与 float 完全不相关（corr -0.055）：
`model.value_head.bias1/bias/1469`（conv1 融合 BN 的输出）量程 ±50，
min-max 校准给 0.39 的步长，而 ownership 是 128 通道 1x1 卷积，
权重最大的 8 个通道在 ±0.2..±1.0，0.39 的输入误差直接放大成 0.1..0.3。
value 头走 gpsum -> gpmean 空间平均，误差被抵消，所以只有 ownership 崩。

把下面 10 个张量升到 16-bit 后 ownership corr 从 -0.055 升到 0.719，
速度不变（180.1 vs 181.3 nnEvals/s，噪声内）。
见 docs/Pitfalls.md §3.17 与 docs/Quantization.md §七之二。

用法
----
    python scripts/build_b28full16.py <tag>

环境变量（都有默认值）：
    QAIRT_SDK    QAIR/T 安装路径
    KATAGO_PY    snpe-onnx-to-dlc 用的 python（venv310）
    QUANT_PY     qairt-quantizer 用的 python（venv312）
    FULL_ONNX    完整图 onnx
    CALIB_IL     校准列表（三列：mask spatial global，按 dlc 输入顺序）
    MODEL_NAME   产物名
    OUT_DIR      产物目录

产物：
    <OUT_DIR>/<MODEL_NAME>_f32.dlc   带 16-bit override 的 f32
    <OUT_DIR>/<MODEL_NAME>.dlc       量化后的 i8/i16 混合
    <OUT_DIR>/<MODEL_NAME>.bin.gz    配套存根（9 字段 + 5 个输出层名）

注意
----
* 存根第 5 行**不能**是 "trunk"，否则引擎走 fullModelSidecar 分支，
  会去找头部权重而不是用图内输出。
* pass 头必须是 `model.policy_head.linear_pass2`。`linear_pass` 是
  192->64 的中间层，取到它会让 pass 输出变成 64 元素的偏置张量。
* 部署到设备时运行目录必须有 hexagon/ 子目录（skel 所在）。
"""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 默认路径全部从仓库位置推导，换机器/换目录都能跑（要覆盖就设环境变量）
SDK = os.environ.get(
    "QAIRT_SDK",
    os.path.abspath(os.path.join(REPO, "..", "tools", "qairt", "qairt",
                                 "2.51.0.260929")))
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")
PY = os.environ.get(
    "KATAGO_PY",
    os.path.abspath(os.path.join(REPO, "..", "venv310", "Scripts", "python.exe")))
QPY = os.environ.get(
    "QUANT_PY",
    os.path.abspath(os.path.join(REPO, "..", "venv312", "Scripts", "python.exe")))
TMP = os.environ.get("KATAGO_TMP", os.path.join(REPO, "build-tmp"))

ONNX = os.environ.get("FULL_ONNX", os.path.join(TMP, "full.onnx"))
# 校准集在仓库里（模型无关，任何 19x19 convnet 都能用）
IL = os.environ.get("CALIB_IL", os.path.join(REPO, "calib", "conv-19x19-60", "input_list.txt"))
MODEL_NAME = os.environ.get("MODEL_NAME", "b28full16")
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(REPO, "build-b28"))

# 存根头部（第 5 行是 numValueChannels，不能是 "trunk"）
STUB_HEADER = [
    "kata1-b28c512nbt-s13255194368-d5935380940",
    "10008",   # modelVersion
    "22",      # numInputChannels
    "19",      # numInputGlobalChannels
    "3",       # numValueChannels
    "6",       # numScoreValueChannels
    "1",       # numPolicyChannels
    "1",       # numOwnershipChannels
]
STUB_OUTS = [
    "model.policy_head.conv2p",
    "model.policy_head.linear_pass2",   # 注意是 2，不是 linear_pass
    "model.value_head.linear_valuehead",
    "model.value_head.linear_miscvaluehead",
    "model.value_head.conv_ownership",
]

# v1 + gp 支路（10 个）。不要加 act2/bias2/linear_*，实测会更差。
V16_TARGETS = [
    "model.value_head.bias1/bias/1469",
    "model.value_head.act1/softplus/1470",
    "model.value_head.act1/tanh/1471",
    "model.value_head.act1/1472",
    "model.value_head/v1/mask/1473",
    "model.value_head/v/gpsum/1474",
    "model.value_head/v/gpmean/1475",
    "model.value_head/v/gpmeanscale/1476",
    "model.value_head/v/gpmeanquad/1477",
    "model.value_head/v/gpconcat/1478",
]

OUTS = ["OutputPolicy", "OutputValue", "OutputScoreValue",
        "OutputOwnership", "OutputPolicyPass"]


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-1200:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def dump_encodings(f32, probe_dlc):
    """跑一遍量化器，dump 出逐张量编码作为 override 基底。"""
    if os.path.exists(probe_dlc):
        os.remove(probe_dlc)
    run([QPY, BIN + r"\qairt-quantizer",
         "--input_dlc", f32, "--output_dlc", probe_dlc,
         "--input_list", IL,
         "--act_quantizer_calibration", "min-max",
         "--act_quantizer_schema", "asymmetric",
         "--param_quantizer_calibration", "min-max",
         "--param_quantizer_schema", "asymmetric",
         "--apply_algorithms", "cle",
         "--use_per_channel_quantization",
         "--target_backend", "HTP",
         "--act_bitwidth", "8", "--weights_bitwidth", "8",
         "--bias_bitwidth", "8", "--float_bitwidth", "32",
         "--dump_encoding_json"])
    return probe_dlc + "_encoding.json"


def make_override(enc_json, out_json):
    d = json.load(open(enc_json))
    act = d.get("activation_encodings", {})
    out, n16, missing = {}, 0, []
    for name, v in act.items():
        v = v[0] if isinstance(v, list) else v
        lo, hi = v["min"], v["max"]
        bw = 16 if name in V16_TARGETS else 8
        if bw == 16:
            n16 += 1
        scale = (hi - lo) / float((1 << bw) - 1)
        out[name] = [{"bitwidth": bw, "min": lo, "max": hi,
                      "scale": scale, "offset": round(-lo / scale)}]
    for t in V16_TARGETS:
        if t not in act:
            missing.append(t)
    if missing:
        raise SystemExit("这些张量不在编码 dump 里，名字对不上：\n  "
                         + "\n  ".join(missing))
    json.dump({"activation_encodings": out,
               "param_encodings": d.get("param_encodings", {})},
              open(out_json, "w"), indent=2)
    print(f"[override] 16-bit 张量 {n16}/{len(V16_TARGETS)}")
    return n16


def write_stub(path):
    import gzip
    data = ("\n".join(STUB_HEADER) + "\n"
            + ",".join(STUB_OUTS) + "\n").encode()
    with gzip.GzipFile(filename="", mode="wb",
                       fileobj=open(path, "wb"), mtime=0) as f:
        f.write(data)
    print(f"[stub] {path} ({len(data)} bytes)")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    tag = sys.argv[1]

    F32 = os.path.join(OUT_DIR, f"{MODEL_NAME}_f32.dlc")
    I8 = os.path.join(OUT_DIR, MODEL_NAME + ".dlc")
    OVR = os.path.join(OUT_DIR, f"{MODEL_NAME}_{tag}_override.json")
    ENC = os.path.join(OUT_DIR, f"{MODEL_NAME}_{tag}_encoding.json")
    PROBE = os.path.join(OUT_DIR, f"_{MODEL_NAME}_probe.dlc")

    # 1) dump 编码
    if not os.path.exists(ENC):
        got = dump_encodings(F32, PROBE)
        if os.path.exists(got):
            os.replace(got, ENC)
    print(f"[enc] {ENC}")

    # 2) 生成 override
    make_override(ENC, OVR)

    # 3) 带 override 重新转换
    if os.path.exists(F32):
        os.remove(F32)
    args = [PY, os.path.join(TMP, "conv_wrap.py"),
            "--input_network", ONNX, "--output_path", F32,
            "-d", "InputSpatial", "1,22,19,19",
            "-d", "InputMask", "1,1,19,19",
            "-d", "InputGlobal", "1,19,1,1"]
    for o in OUTS:
        args += ["--out_name", o]
    args += ["--quantization_overrides", OVR]
    run(args)
    print(f"[f32] {F32} ({os.path.getsize(F32)} bytes)")

    # 4) 量化
    if os.path.exists(I8):
        os.remove(I8)
    run([QPY, BIN + r"\qairt-quantizer",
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
         "--bias_bitwidth", "8", "--float_bitwidth", "32"])
    print(f"[i8] {I8} ({os.path.getsize(I8)} bytes)")

    # 5) 存根
    write_stub(os.path.join(OUT_DIR, MODEL_NAME + ".bin.gz"))

    print("\n完成。部署时把 <MODEL_NAME>.dlc 与 <MODEL_NAME>.bin.gz 同名成对"
          "放进 App 的 external_model/，并删掉旧的 .cache。")


if __name__ == "__main__":
    main()
