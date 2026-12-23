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
  MODEL_NAME    产物名（默认从 onnx 名推）
  OUT_DIR       产物目录（默认 KATAGO_TMP）
  STUB_BASE     存根骨架（默认 _tmp/aki/b18_off2.bin.gz）

产物：
  <OUT_DIR>/<MODEL_NAME>.dlc      量化后的网络
  <OUT_DIR>/<MODEL_NAME>.bin.gz   配套存根（含正确的 SNPE_OUTPUT_LAYERS）

前置：pool_rewrite.py + mask_const.py 改写后的完整图（_tmp/bf2.onnx）。

⚠️ 部署到设备时，**运行目录必须有 hexagon/ 子目录**（skel 所在）。
   引擎不只看 ADSP_LIBRARY_PATH，还会从 cwd 找 hexagon/。
   缺了会报：
     No backend could validate Op=model.conv_spatial Type=Conv2d error code=3110
   这不是模型或环境问题，是目录缺 hexagon/。
   解法：ln -s <有 hexagon 的目录>/hexagon <运行目录>/hexagon
"""
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 默认路径全部从仓库位置推导，换机器/换目录都能跑（要覆盖就设环境变量）
TMP = os.environ.get("KATAGO_TMP", os.path.join(REPO, "build-tmp"))
SDK = os.environ.get(
    "QAIRT_SDK",
    os.path.abspath(os.path.join(REPO, "..", "tools", "qairt", "qairt",
                                 "2.51.0.260929")))
PY = os.environ.get(
    "KATAGO_PY",
    os.path.abspath(os.path.join(REPO, "..", "venv310", "Scripts", "python.exe")))
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")

ONNX = os.environ.get("FULL_ONNX", os.path.join(TMP, "bf2.onnx"))
IL = os.environ.get("CALIB_IL", os.path.join(REPO, "calib", "conv-19x19-60", "input_list.txt"))
BASE_ENC = os.environ.get("BASE_ENC", os.path.join(TMP, "b18_taps_c_i8c_encoding.json"))

# 产物名（DLC 与存根都用这个名字，与最终模型文件名一致）
# 默认从 onnx 的文件名推，也可用 MODEL_NAME 覆盖
MODEL_NAME = os.environ.get(
    "MODEL_NAME",
    os.path.splitext(os.path.basename(ONNX))[0].replace("_n4", "").replace("_n3", ""))
OUT_DIR = os.environ.get("OUT_DIR", TMP)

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

    F32 = os.path.join(OUT_DIR, rf"{MODEL_NAME}_f32.dlc")
    I8 = os.path.join(OUT_DIR, MODEL_NAME + ".dlc")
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
    if os.environ.get("DUMP_ENC"):
        cmd.append("--dump_encoding_json")
    run(cmd)
    print(f"[{tag}] i8 size:", os.path.getsize(I8))

    # ---- HTP 离线缓存（必须）----
    # 不跑这一步时 SNPE Build 仍返回 OK，但 HTP 执行后输出恒为量化零点
    # （winrate 恒 0、policy 均匀），CPU runtime 下正常。典型日志：
    #   ValidateCache -> FAIL  error 1700
    #   QnnDsp <E> unexpected GraphHtpSettings option 66
    # 产物必须与交付 dlc 同基名，引擎按同名配对。
    HTP = os.path.join(OUT_DIR, MODEL_NAME + "_htp.dlc")
    if os.path.exists(HTP):
        os.remove(HTP)
    socs = os.environ.get("HTP_SOCS", "sm8550")
    prep = [BIN + r"\snpe-dlc-graph-prepare.exe",
            "--input_dlc", I8, "--output_dlc", HTP,
            "--htp_socs", socs]
    for o in OUTS:
        prep += ["--set_output_layers", o]
    vtcm = os.environ.get("VTCM_OVERRIDE")
    if vtcm:
        prep += ["--vtcm_override", vtcm]
    run(prep)
    if not os.path.exists(HTP):
        raise SystemExit(f"[{tag}] HTP prepare failed (no {HTP})")
    print(f"[{tag}] htp size:", os.path.getsize(HTP), "socs:", socs)
    if os.path.exists(I8):
        os.remove(I8)
    os.rename(HTP, I8)

    # ---- 生成配套存根（.bin.gz）----
    # 引擎从存根读模型结构 + SNPE_OUTPUT_LAYERS。后者必须填 NODE 名，
    # 填 tensor 名会报 error 204（One or more specified output layers don't exist）。
    # 这里从 DLC 里自动提取节点名，避免手工查 qairt-dlc-info 时填错。
    stub = write_stub(I8, tag, OUTS)
    print(f"[{tag}] stub:", stub, os.path.getsize(stub), "bytes")


def dlc_output_nodes(dlc_path):
    """从 DLC 元数据里提取输出节点名（APP_READ 张量所属节点的 name）。

    qairt-dlc-info 的表格行形如：
      | 847 | model.policy_head.conv2p | Conv2d | ... | OutputPolicy (... APP_READ) |
    取「Outputs 列含 APP_READ」的那些行的第 2 列。
    """
    import re
    import subprocess as sp
    info = os.path.join(BIN, "qairt-dlc-info")
    env = dict(os.environ)
    env["PYTHONPATH"] = SDK + r"\lib\python"
    p = sp.run([PY, info, "-i", dlc_path], capture_output=True, text=True,
               encoding="utf-8", errors="replace", env=env)
    out = (p.stdout or "") + (p.stderr or "")
    nodes = []
    for line in out.splitlines():
        if "APP_READ" not in line:
            continue
        cells = [c.strip() for c in line.split("|")]
        # cells: ['', '847', 'model.policy_head.conv2p', 'Conv2d', ...]
        if len(cells) >= 4 and cells[2]:
            nodes.append(cells[2])
    # 去重保序
    seen = set()
    return [n for n in nodes if not (n in seen or seen.add(n))]


def write_stub(dlc_path, tag, out_tensors):
    """生成 .bin.gz 存根（与 DLC 同名）。

    结构（引擎 snpebackend 的解析顺序）：
      行 0-3 : name / modelVersion / numInputChannels / numInputGlobalChannels
      行 4   : trunk            <- 完整模型标记，引擎据此走 fullModelSidecar 分支
      行 5-10: trunk 结构（块数 + 各 stage 通道）
      ...    : 主干权重 + ginputw + trunk/norm + 头部权重
      尾部   : SNPE_OUTPUT_LAYERS=<节点名,...>

    这里的权重直接从 onnx 里搬不现实（要按 KataGo 文本格式序列化），
    所以复用现成的官方存根骨架，只替换末尾的 SNPE_OUTPUT_LAYERS。

    输出文件名**与 DLC 同名**（<name>.dlc -> <name>.bin.gz），
    引擎按同名配对找 tflite/dlc，名字不一致会加载失败。
    """
    import gzip
    import re

    nodes = dlc_output_nodes(dlc_path)
    if not nodes:
        raise SystemExit(
            f"[{tag}] 无法从 DLC 提取输出节点名 -- 检查 qairt-dlc-info 是否可用")

    base = os.environ.get("STUB_BASE", TMP + r"\aki\b18_off2.bin.gz")
    if not os.path.exists(base):
        raise SystemExit(
            f"[{tag}] 找不到存根骨架 {base}；"
            "用 STUB_BASE 环境变量指定一个官方 b18 存根")

    raw = gzip.decompress(open(base, "rb").read())
    line = ("SNPE_OUTPUT_LAYERS=" + ",".join(nodes) + "\n").encode()

    if b"SNPE_OUTPUT_LAYERS=" in raw:
        i = raw.rindex(b"SNPE_OUTPUT_LAYERS=")
        j = raw.find(b"\n", i)
        raw = raw[:i] + line + (raw[j + 1:] if j >= 0 else b"")
    else:
        raw = raw.rstrip(b"\n") + b"\n\n" + line

    # 模型名 = DLC 文件名（不含扩展名）
    name = os.path.splitext(os.path.basename(dlc_path))[0]
    # 存根首行也必须是这个名字
    nl = raw.find(b"\n")
    raw = name.encode() + raw[nl:]

    dst = os.path.join(os.path.dirname(dlc_path), name + ".bin.gz")
    with gzip.open(dst, "wb", compresslevel=9) as f:
        f.write(raw)
    return dst


if __name__ == "__main__":
    main()
