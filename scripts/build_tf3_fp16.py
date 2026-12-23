#!/usr/bin/env python3
"""build_tf3_fp16.py -- TF3 transformer 的 fp16 构建（从原始 .bin.gz 到可部署产物）。

为什么 TF3 用 fp16 而不是 int8
------------------------------
TF3（kata1-tf3-b11c768）是 transformer 架构（RMSNorm + RoPE 注意力 + SwiGLU）。
实测（SM8550 / HTP，同一检查点 s12652M，-v 60 -t 2）：

    fp16（本脚本产出）     32.40 nnEvals/s  value = [-0.268, 0.455, -9.656]
    int8（qairt-quantizer）18.99 nnEvals/s  value = [ 1.154, -0.977, -9.944]  <- 错乱
    float32 基准                             value = [-0.257, 0.446, -9.710]

int8 的**量化本身没问题**（CPU runtime 与 float 一致：[-0.266, 0.444, -9.944]），
真正原因是 **transformer 主干在 int8 下精度不足**：主干输出 act_trunkfinal
与 CPU 的 corr 只有 0.698，误差经 11 层 attention 累积，到 value head 完全错乱。
fp16 在 HTP 上有原生路径，既更快又正确。见 docs/Pitfalls.md §3.22。

⚠️ 必须用**重新构建过的** katago.exe
------------------------------------
RoPE 的 split-half 修复在 cpp/neuralnet/onnxmodelbuilder.cpp（2026-12-17）。
如果 build-win/katago.exe 比这个提交旧，dumponnx 会导出 swap-Gather 变体：

    旧 exe：Conv 13 / Gather 66 / Split 0  -> fp16 只有  6.15 nnEvals/s
    新 exe：Conv 79 / Gather 0  / Split 33 -> fp16       32.40 nnEvals/s

脚本会检查 exe 的 mtime 并警告。重建：cd <repo> && build-win.bat
（沙箱里 vcvars 需要 reg.exe 会被拦；此时手工设 INCLUDE/LIB 再 ninja）。

用法
----
    python scripts/build_tf3_fp16.py <model.bin.gz> [tag]

    tag 只影响产物名，默认取模型名（bin.gz 的第一行）。

环境变量（都有默认值，可用绝对路径覆盖）：
    QAIRT_SDK    QAirT 安装路径              默认 ../tools/qairt/qairt/2.51.0.260929
    KATAGO_EXE   katago.exe                默认 <repo>/build-win/katago.exe
    CONV_PY      snpe-onnx-to-dlc 的 python  默认 ../venv310/Scripts/python.exe
    OUT_DIR      产物目录                   默认 <repo>/build-tf3
    TRANSFORMER_NHWC  true/false            默认 true（NHWC，fp16 下更快）

产物：
    <OUT_DIR>/<name>.onnx     中间产物（可删）
    <OUT_DIR>/<name>.dlc      部署用（fp16）
    <OUT_DIR>/<name>.bin.gz   配套存根（8 字段 + 5 个输出层名）

注意
----
* 存根第 5 行不能是 "trunk"，否则引擎走 fullModelSidecar 分支。
* modelVersion 写 8：>= 13 会去读 7 个 postProcessParams，
  而 9 字段存根只有 4 个通道数，会报 "failed to parse varianceTimeMultiplier"。
* 字段顺序是 numValue / numScore / numPolicy / numOwnership
  （aki65 的存根是 policy/value/score/ownership，顺序不同，别照抄）。
* 部署时运行目录必须有 hexagon/ 子目录（skel 所在）。
"""
import gzip
import os
import re
import shutil
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SDK = os.environ.get(
    "QAIRT_SDK",
    os.path.abspath(os.path.join(REPO, "..", "tools", "qairt", "qairt",
                                 "2.51.0.260929")))
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")
KATAGO_EXE = os.environ.get("KATAGO_EXE",
                            os.path.join(REPO, "build-win", "katago.exe"))
CONV_PY = os.environ.get(
    "CONV_PY", os.path.abspath(os.path.join(REPO, "..", "venv310",
                                            "Scripts", "python.exe")))
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(REPO, "build-tf3"))
NHWC = os.environ.get("TRANSFORMER_NHWC", "true").lower() != "false"

# TF3 的通道数（b11c768：11 block / 768 维）
NUM_VALUE_CHANNELS = 3
NUM_SCORE_VALUE_CHANNELS = 6
NUM_POLICY_CHANNELS = 2
NUM_OWNERSHIP_CHANNELS = 1
NUM_INPUT_CHANNELS = 22
NUM_INPUT_GLOBAL_CHANNELS = 19

OUTS = ["OutputPolicy", "OutputValue", "OutputScoreValue",
        "OutputOwnership", "OutputPolicyPass"]


def die(msg):
    print("ERROR: " + msg, file=sys.stderr)
    raise SystemExit(1)


def check_deps(src):
    missing = []
    if not os.path.exists(KATAGO_EXE):
        missing.append(f"KATAGO_EXE 不存在：{KATAGO_EXE}\n"
                       f"  先构建 Windows 引擎：cd <repo> && build-win.bat")
    if not os.path.exists(os.path.join(BIN, "snpe-onnx-to-dlc")):
        missing.append(f"QAirT SDK 缺 snpe-onnx-to-dlc：{BIN}\n"
                       f"  设 QAIRT_SDK 指向 QAirT 安装目录")
    if not os.path.exists(CONV_PY):
        missing.append(f"CONV_PY 不存在：{CONV_PY}\n"
                       f"  设 CONV_PY 指向带 snpe 工具的 python")
    if not os.path.exists(src):
        missing.append(f"输入模型不存在：{src}")
    if missing:
        die("\n".join(missing))
    # RoPE split-half 修复（onnxmodelbuilder.cpp, 2026-12-17）之后的 exe 才会
    # 导出 Conv79/Gather0/Split33 的图。旧 exe 导出 swap-Gather，fp16 慢 5 倍。
    # 这里只能按 mtime 粗判；真正可靠的是导出后数 Gather 个数（见 verify_onnx）。
    mtime = os.path.getmtime(KATAGO_EXE)
    import datetime
    stamp = datetime.datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")
    if mtime < 1765000000:   # 约 2025-12-06，留给用户自行判断
        print(f"[warn] katago.exe 构建于 {stamp}，可能早于 RoPE split-half 修复。")
        print("       若导出后 Gather 数 > 0，fp16 会慢 5 倍 —— 请重建 build-win。")


def run(cmd, what):
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-1500:]
    if p.returncode != 0:
        print(tail)
        die(f"{what} 失败 rc={p.returncode}")
    return p.stdout + p.stderr


def gunzip_model(src, dst):
    """引擎的 dumponnx 不吃 gzip，先解压。"""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        print(f"[gunzip] 已存在，跳过：{dst}")
        return
    with gzip.open(src, "rb") as f, open(dst, "wb") as o:
        shutil.copyfileobj(f, o, 1 << 20)
    print(f"[gunzip] {dst} ({os.path.getsize(dst):,} bytes)")


def read_model_name(bin_path):
    """推断完整模型名，优先用文件名，其次 bin.gz 第一行。

    为什么不能只读第一行：官方 TF3 权重的头部第一行是**架构描述**
    （如 `b10c512h8nbt3tflrs-fson-silu-rsnh-swa`），不是完整模型名。
    完整名（`kata1-tf3-b10c512-s3203M-d5937M`）在文件名里。

    推断顺序：
      1. 文件名（去掉 .bin.gz）如果以 kata1- 开头 -> 用它
      2. bin.gz 第一行如果以 kata1- 开头 -> 用它
      3. 都不是 -> 用第一行，并警告（产物名可能不对）
    """
    base = os.path.basename(bin_path)
    for suf in (".bin.gz", ".bin"):
        if base.endswith(suf):
            base = base[: -len(suf)]
            break

    with gzip.open(bin_path, "rb") as f:
        head = f.readline().decode("utf-8", "replace").strip()

    if base.startswith("kata1-"):
        return base
    if head.startswith("kata1-"):
        return head
    if not head:
        die("bin.gz 第一行是空的，且文件名也不是 kata1- 开头，读不到模型名")
    print(f"[warn] 模型名推断不明确：文件名 {base!r} 与第一行 {head!r} 都不是"
          f" kata1- 开头的完整名。")
    print(f"       产物将用 {head!r}。要指定完整名，传第二个参数：")
    print(f"         python scripts/build_tf3_fp16.py {bin_path} <完整模型名>")
    return head


def dump_onnx(bin_path, onnx_path):
    if os.path.exists(onnx_path):
        print(f"[onnx] 已存在，跳过：{onnx_path}")
    else:
        nhwc = "true" if NHWC else "false"
        run([KATAGO_EXE, "dumponnx", "-model", bin_path, "-out", onnx_path,
             "-nn-x-len", "19", "-nn-y-len", "19",
             "-transformer-nhwc", nhwc],
            "dumponnx")
        print(f"[onnx] {onnx_path} ({os.path.getsize(onnx_path):,} bytes) "
              f"transformerNHWC={nhwc}")
    verify_onnx(onnx_path)


def verify_onnx(onnx_path):
    """数一下 Gather / Conv / Split，确认 RoPE 修复生效。

    正确（split-half）：Conv 79 / Gather 0 / Split 33
    错误（swap-Gather）：Conv 13 / Gather 66 / Split 0  -> fp16 慢 5 倍
    """
    try:
        import onnx
    except ImportError:
        print("[verify] 没装 onnx，跳过图结构检查")
        return
    m = onnx.load(onnx_path)
    from collections import Counter
    c = Counter(n.op_type for n in m.graph.node)
    gather, conv, split = c.get("Gather", 0), c.get("Conv", 0), c.get("Split", 0)
    print(f"[verify] Conv={conv} Gather={gather} Split={split} "
          f"nodes={len(m.graph.node)}")
    if gather > 0:
        print("[verify] ⚠️ Gather > 0：RoPE 修复没生效（用了旧 katago.exe）。")
        print("         这个图的 fp16 只有约 6 nnEvals/s，正确版本约 32。")
        print("         重建 build-win 后重跑：cd <repo> && build-win.bat")
    elif split == 0:
        print("[verify] ⚠️ Split = 0：可能是非 transformer 模型，或导出异常。")
    else:
        print("[verify] ✅ RoPE split-half 生效（Gather=0, Split>0）。")


def convert_fp16(onnx_path, dlc_path):
    """snpe-onnx-to-dlc --float_bitwidth 16。

    用仓库里的 conv_wrap.py 包一层：转换器在 Windows 上会因 rmtree
    临时目录失败而中止，那个包装吞掉这个清理错误。
    """
    if os.path.exists(dlc_path):
        print(f"[dlc] 已存在，跳过：{dlc_path}")
        return
    wrap = os.path.join(REPO, "scripts", "conv_wrap.py")
    if not os.path.exists(wrap):
        die(f"缺 scripts/conv_wrap.py：{wrap}")
    args = [CONV_PY, wrap,
            "--input_network", onnx_path, "--output_path", dlc_path,
            "-d", "InputSpatial", "1,22,19,19",
            "-d", "InputMask", "1,1,19,19",
            "-d", "InputGlobal", "1,19,1,1"]
    for o in OUTS:
        args += ["--out_name", o]
    args += ["--float_bitwidth", "16"]
    run(args, "snpe-onnx-to-dlc")
    print(f"[dlc] {dlc_path} ({os.path.getsize(dlc_path):,} bytes)")


def find_output_layers(dlc_path):
    """从 dlc 里查出 5 个输出节点名。

    优先用 snpe-dlc-info（解析 APP_READ 行）；它偶尔会段错误，
    此时退回直接读 dlc 内嵌的 JSON 元数据。
    """
    info = os.path.join(BIN, "snpe-dlc-info")
    names = []
    if os.path.exists(info):
        # snpe-dlc-info 是 python 脚本，不是 exe；且需要 $QAIRT_SDK/lib/python
        # 在 PYTHONPATH 上才能 import qti.*。
        env = dict(os.environ)
        pp = os.path.join(SDK, "lib", "python")
        if os.path.isdir(pp):
            env["PYTHONPATH"] = pp + (
                os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            p = subprocess.run([CONV_PY, info, "-i", dlc_path],
                               capture_output=True, text=True,
                               encoding="utf-8", errors="replace", env=env)
            txt = (p.stdout or "") + (p.stderr or "")
            for m in re.finditer(r"^\|\s*\d+\s*\|\s*([A-Za-z0-9_./]+)\s*\|",
                                 txt, re.M):
                n = m.group(1)
                if any(k in n for k in ("conv2p", "linear_pass", "linear_valuehead",
                                        "linear_miscvaluehead", "conv_ownership")):
                    if n not in names:
                        names.append(n)
        except Exception as e:
            print(f"[layers] snpe-dlc-info 调用失败（{e}），退回读元数据")
    if len(names) < 5:
        print("[layers] snpe-dlc-info 没解析全，退回读 dlc 元数据")
        names = _layers_from_dlc_json(dlc_path)
    names = _dedupe_pass(names)
    if len(names) != 5:
        die(f"输出层名只找到 {len(names)} 个，需要 5 个：{names}\n"
            f"  用 snpe-dlc-info -i {dlc_path} 手工确认")
    return names


def _dedupe_pass(names):
    """linear_pass 是 192->64 的中间层，linear_pass2 才是真正的 pass 输出。

    b28/b18 的图里两个节点都在，只取 linear_pass2；b18 某些导出只有
    linear_pass（单层结构），此时保留它。见 docs/Pitfalls.md §3.19。
    """
    if "model.policy_head.linear_pass2" in names:
        names = [n for n in names if n != "model.policy_head.linear_pass"]
    return names


def _layers_from_dlc_json(dlc_path):
    """dlc 是 zip，里面有 JSON 描述图。找出 5 个输出节点名。"""
    import json
    import zipfile
    try:
        z = zipfile.ZipFile(dlc_path)
    except Exception:
        return []
    names = []
    for n in z.namelist():
        if not n.endswith(".json"):
            continue
        try:
            j = json.loads(z.read(n))
        except Exception:
            continue
        for layer in j.get("layers", []):
            name = layer.get("name", "")
            if any(k in name for k in ("conv2p", "linear_pass",
                                       "linear_valuehead",
                                       "linear_miscvaluehead",
                                       "conv_ownership")):
                if name not in names:
                    names.append(name)
    return names


def write_stub(path, model_name, layers):
    data = ("\n".join([
        model_name,
        "8",                              # modelVersion（<13，避开 postProcessParams）
        str(NUM_INPUT_CHANNELS),
        str(NUM_INPUT_GLOBAL_CHANNELS),
        str(NUM_VALUE_CHANNELS),
        str(NUM_SCORE_VALUE_CHANNELS),
        str(NUM_POLICY_CHANNELS),
        str(NUM_OWNERSHIP_CHANNELS),
    ]) + "\n" + ",".join(layers) + "\n").encode()
    with gzip.GzipFile(filename="", mode="wb",
                       fileobj=open(path, "wb"), mtime=0) as f:
        f.write(data)
    print(f"[stub] {path} ({len(data)} bytes)")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)
    src = os.path.abspath(sys.argv[1])
    check_deps(src)

    model_name = read_model_name(src)
    if len(sys.argv) >= 3:
        model_name = sys.argv[2]
    print(f"[model] {model_name}")

    os.makedirs(OUT_DIR, exist_ok=True)
    bin_path = os.path.join(OUT_DIR, model_name + ".bin")
    onnx_path = os.path.join(OUT_DIR, model_name + ".onnx")
    dlc_path = os.path.join(OUT_DIR, model_name + ".dlc")
    stub_path = os.path.join(OUT_DIR, model_name + ".bin.gz")

    gunzip_model(src, bin_path)
    dump_onnx(bin_path, onnx_path)
    convert_fp16(onnx_path, dlc_path)
    layers = find_output_layers(dlc_path)
    print(f"[layers] {len(layers)}: {', '.join(layers)}")
    write_stub(stub_path, model_name, layers)

    print("\n完成。部署：把 <name>.dlc 与 <name>.bin.gz 同名成对放进"
          " App 的 external_model/（hexagon/ 要在旁边），删掉旧的 .cache。")
    print(f"  验证：snpe-dlc-info -i {dlc_path} | grep -E 'Output|Total parameters'")


if __name__ == "__main__":
    main()