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

# qairt-quantizer / snpe-dlc-info 都 `import qti.*`，需要 $QAIRT_SDK/lib/python
# 在 sys.path 上。conv_wrap.py 自己会加，但 quantizer 是独立进程，得靠环境变量。
_pp = os.path.join(SDK, "lib", "python")
if os.path.isdir(_pp):
    _old = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = _pp + (os.pathsep + _old if _old else "")

ONNX = os.environ.get("FULL_ONNX", os.path.join(TMP, "bf2.onnx"))
IL = os.environ.get("CALIB_IL", os.path.join(REPO, "calib", "conv-19x19-60", "input_list.txt"))
# 混合精度才需要基准编码 JSON（全 8-bit 不需要）。
# 外部用户从零跑全 8-bit 时**不要**设这个变量。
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


def onnx_input_dim(onnx_path, name):
    """读 ONNX 里某个输入的通道数；不存在返回 0。

    version 15 的模型（humanv0 / M2）有 InputMeta，通道数随模型变
    （humanv0 是 192），不能写死。
    """
    try:
        import onnx
    except ImportError:
        return 0
    try:
        m = onnx.load(onnx_path, load_external_data=False)
    except Exception:
        return 0
    for i in m.graph.input:
        if i.name == name:
            dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
            return dims[1] if len(dims) >= 2 else 0
    return 0


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-1200:]
    if p.returncode != 0:
        print(tail)
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def make_abs_input_list(il_path, work_dir):
    """把 input_list 里的相对路径改写成绝对路径。

    qairt-quantizer 按**进程 CWD** 解析 input_list 里的路径，而脚本可能从
    仓库根、也可能从别处调用。相对路径会直接导致
    `Netrun failure while generating activations!`（Pitfalls §3.20）。
    这里把每个路径解析成绝对路径再交给量化器。
    """
    roots = [REPO, os.getcwd(), os.path.dirname(os.path.abspath(il_path))]
    out = []
    for ln in open(il_path, encoding="utf-8").read().splitlines():
        if not ln.strip():
            continue
        parts = []
        for p in ln.split():
            if os.path.isabs(p):
                parts.append(p)
                continue
            hit = None
            for r in roots:
                cand = os.path.join(r, p)
                if os.path.exists(cand):
                    hit = cand
                    break
            if hit is None:
                raise SystemExit(
                    f"校准文件找不到：{p}\n"
                    f"  已尝试：{roots}\n"
                    f"  检查 {il_path} 里的路径是否与仓库布局一致")
            parts.append(hit)
        out.append(" ".join(parts))
    dst = os.path.join(work_dir, "input_list_abs.txt")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return dst


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    tag = sys.argv[1]
    subs = [s for s in sys.argv[2].split(",") if s] if len(sys.argv) > 2 else []

    F32 = os.path.join(OUT_DIR, rf"{MODEL_NAME}_f32.dlc")
    I8 = os.path.join(OUT_DIR, MODEL_NAME + ".dlc")

    # 只有混合精度（带 subs）才需要 quantization_overrides。
    # 全 8-bit 不需要基准编码 JSON —— 外部用户从零跑时不会/也不该有这个文件。
    OVR = None
    if subs:
        if not os.path.exists(BASE_ENC):
            raise SystemExit(
                f"[{tag}] 混合精度需要基准编码 JSON：{BASE_ENC}\n"
                "  全 8-bit 不需要，去掉 subs 参数即可；\n"
                "  或者用 BASE_ENC 指向一份已有的 encoding json。")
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
        OVR = os.path.join(TMP, rf"full_{tag}_override.json")
        json.dump({"activation_encodings": act, "param_encodings": {}},
                  open(OVR, "w"), indent=2)
        print(f"[{tag}] 16-bit tensors: {n16}  substrings={subs}")
    else:
        print(f"[{tag}] 全 8-bit，不需要 quantization_overrides")

    if os.path.exists(F32):
        os.remove(F32)
    # BOARD 从环境变量读（默认 19）。50 路版用 BOARD=50，
    # 配合 -DUSE_BIGGER_BOARDS_EXPENSIVE=1 编译的引擎。
    board = int(os.environ.get("BOARD", "19"))
    print(f"[{tag}] 棋盘 {board}x{board}")
    args = [PY, os.path.join(REPO, "scripts", "conv_wrap.py"),
            "--input_network", ONNX, "--output_path", F32,
            "-d", "InputSpatial", f"1,22,{board},{board}",
            "-d", "InputMask", f"1,1,{board},{board}",
            "-d", "InputGlobal", "1,19,1,1"]
    # version 15 的模型（humanv0 / M2 等）多一个 InputMeta，
    # 由 model.sgf_metadata_encoder.mul1 消费，缺了会报 KeyError: 'InputMeta'。
    # 通道数从 ONNX 里读，不写死。
    meta_dim = onnx_input_dim(ONNX, "InputMeta")
    if meta_dim:
        args += ["-d", "InputMeta", "1,%d,1,1" % meta_dim]
        print(f"[{tag}] 检测到 InputMeta，通道数 {meta_dim}")
    for o in OUTS:
        args += ["--out_name", o]
    if OVR:
        args += ["--quantization_overrides", OVR]
    run(args)
    print("f32 size:", os.path.getsize(F32))

    if os.path.exists(I8):
        os.remove(I8)
    cmd = [PY, BIN + r"\qairt-quantizer",
           "--input_dlc", F32, "--output_dlc", I8,
           "--input_list", make_abs_input_list(IL, OUT_DIR),
           "--act_quantizer_calibration", "min-max",
           "--act_quantizer_schema", "asymmetric",
           "--param_quantizer_calibration", "min-max",
           "--param_quantizer_schema", "asymmetric",
           "--apply_algorithms", "cle",
           "--use_per_channel_quantization",
           "--target_backend", "HTP",
           "--act_bitwidth", os.environ.get("QUANT_ACT_BITWIDTH", "8"),
           "--weights_bitwidth", "8",
           "--bias_bitwidth", "8", "--float_bitwidth", "32"]
    if os.environ.get("DUMP_ENC"):
        cmd.append("--dump_encoding_json")
    run(cmd)
    print(f"[{tag}] i8 size:", os.path.getsize(I8))

    # ---- HTP 离线缓存（可选，默认不做）----
    # 引擎首次启动会现场编译（约 20 秒），之后走缓存几秒。`go/newfolder/3/`
    # 的 b18/b28 就是**没做** HTP 预处理的版本（28.7 MB / 77.3 MB），
    # 设备上加载正常。
    #
    # 需要预先离线编译时设 HTP_PREPARE=1。注意这一步会把 dlc 撑大近一倍
    # （b28 77 MB -> 152 MB），且需要 hexagon/ skel 目录，否则报
    #   SNPE HTP Offline Prepare: Htp Offline Prepare Initialization failed.
    if os.environ.get("HTP_PREPARE") == "1":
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
    else:
        print(f"[{tag}] 跳过 HTP 预处理（设 HTP_PREPARE=1 可开启）")

    # ---- 生成配套存根（.bin.gz）----
    # 引擎从存根读模型结构 + SNPE_OUTPUT_LAYERS。后者必须填 NODE 名，
    # 填 tensor 名会报 error 204（One or more specified output layers don't exist）。
    # 这里从 DLC 里自动提取节点名，避免手工查 qairt-dlc-info 时填错。
    # version 15 + metaEncoderVersion=1 的模型（humanv0）必须把第 10 字段写进
    # 存根，否则 snpebackend 解析出 metaEncoderVersion=0 -> numInputMetaChannels=0
    # -> requiresSGFMetadata() false -> 引擎拒绝 humanSLProfile，且 InputMeta 被
    # 喂零，人谱先验静默丢失（见 docs/Quantization.md §11.2）。
    meta_ver = "1" if meta_dim else None
    pp = onnx_postprocess(ONNX)
    if pp is None:
        print(f"[{tag}] 警告：ONNX 元数据里没有 katago.postProcess.*，存根将不含"
              " postProcessParams —— SNPE 后端会用默认值解码，policy/value 会错")
    stub = write_stub(I8, tag, OUTS, meta_ver, pp)
    print(f"[{tag}] stub:", stub, os.path.getsize(stub), "bytes"
          + (f" (metaEncoderVersion={meta_ver})" if meta_ver else "")
          + (f" (postProcess={','.join(pp)})" if pp else ""))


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


def onnx_postprocess(onnx_path):
    """读 ONNX 元数据里的 8 个 postProcess 参数；读不到返回 None。

    `katago.postProcess.*` 是导出时写进图里的（见 dumponnx.cpp），顺序与
    ModelPostProcessParams 一致。缺了它们，SNPE 后端只能用 ModelDesc 的默认值
    （全 1.0），policy logits 会小 8 倍、noResult 从 0.0001 涨到 0.12。
    """
    try:
        import onnx
    except ImportError:
        return None
    try:
        m = onnx.load(onnx_path, load_external_data=False)
    except Exception:
        return None
    props = {p.key: p.value for p in m.metadata_props}
    keys = [
        "katago.postProcess.tdScoreMultiplier",
        "katago.postProcess.scoreMeanMultiplier",
        "katago.postProcess.scoreStdevMultiplier",
        "katago.postProcess.leadMultiplier",
        "katago.postProcess.varianceTimeMultiplier",
        "katago.postProcess.shorttermValueErrorMultiplier",
        "katago.postProcess.shorttermScoreErrorMultiplier",
        "katago.postProcess.outputScaleMultiplier",
    ]
    vals = []
    for k in keys:
        if k not in props:
            return None
        vals.append(props[k])
    return vals


def write_stub(dlc_path, tag, out_tensors, meta_encoder_version=None, postprocess=None):
    """生成 .bin.gz 存根（与 DLC 同名），**从 DLC 自身推导，不依赖外部骨架**。

    结构（引擎 snpebackend 的解析顺序）：
      行 0    : name            = DLC 文件名（不含扩展名）
      行 1    : modelVersion    = 10008（sidecar 格式，主解析失败后回退）
      行 2-7  : 通道数          22 / 19 / 3 / 6 / 1 / 1
      行 8    : 5 个输出**节点**名，逗号分隔
      行 9    : metaEncoderVersion（可选，仅 InputMeta 模型，humanv0 = 1）

    通道数对 b18/b28 都一样，用环境变量可覆盖（STUB_NUM_VALUE 等）。
    输出层名从 DLC 里自动提取（dlc_output_nodes），避免手工查 qairt-dlc-info
    时填错 —— b18 是 linear_pass，b28 是 linear_pass2，填错报 error 204。

    输出文件名**与 DLC 同名**（<name>.dlc -> <name>.bin.gz），
    引擎按同名配对找 tflite/dlc，名字不一致会加载失败。
    """
    import gzip

    nodes = dlc_output_nodes(dlc_path)
    if not nodes:
        raise SystemExit(
            f"[{tag}] 无法从 DLC 提取输出节点名 -- 检查 qairt-dlc-info 是否可用")

    name = os.path.splitext(os.path.basename(dlc_path))[0]
    lines = [
        name,
        os.environ.get("STUB_MODEL_VERSION", "10008"),
        os.environ.get("STUB_NUM_INPUT", "22"),
        os.environ.get("STUB_NUM_GLOBAL", "19"),
        os.environ.get("STUB_NUM_VALUE", "3"),
        os.environ.get("STUB_NUM_SCORE", "6"),
        os.environ.get("STUB_NUM_POLICY", "1"),
        os.environ.get("STUB_NUM_OWNERSHIP", "1"),
        ",".join(nodes),
    ]
    # 第 10 字段：metaEncoderVersion。**总是写**（无 InputMeta 的模型写 0），
    # 否则第 11 字段起的 postProcessParams 会被误读成 metaEncoderVersion。
    if meta_encoder_version is None:
        meta_encoder_version = "0"
    lines.append(str(meta_encoder_version))
    # 第 11-18 字段：ModelPostProcessParams。缺了它们 SNPE 后端只能用默认值
    # （全 1.0），policy/value/score 全部解码错误（见 snpebackend.cpp 注释）。
    if postprocess is not None:
        lines.extend(postprocess)
    raw = ("\n".join(lines) + "\n").encode("ascii")

    dst = os.path.join(os.path.dirname(dlc_path), name + ".bin.gz")
    # mtime=0 保证同一份 DLC 每次生成逐字节相同（gzip 默认会写当前时间戳）
    with open(dst, "wb") as f:
        f.write(gzip.compress(raw, compresslevel=9, mtime=0))
    return dst


if __name__ == "__main__":
    main()
