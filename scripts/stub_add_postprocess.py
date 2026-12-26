#!/usr/bin/env python3
"""stub_add_postprocess.py -- 给已有的 .bin.gz 存根补上 ModelPostProcessParams。

为什么需要
----------
9 字段存根里**没有** postProcessParams。SNPE 后端解析存根时只填 name/version/
通道数/输出层/metaEncoderVersion，`desc.postProcessParams` 一直是 ModelDesc 的
默认值（全 1.0），而真实模型需要：

    tdScore 20, scoreMean 20, scoreStdev 20, lead 20,
    varianceTime 40, shorttermValueError 0.25, shorttermScoreError 150,
    outputScaleMultiplier 8

（`outputScaleMultiplier = 8` 是 scale8 激活缩放的补偿，见 `desc.cpp:2886`。）

后果（SM8550 实测，修复前）：
  * policy logits 小 8 倍 → softmax 几乎均匀（峰值 0.007 而非 0.30）
  * noResult 从 0.0001 涨到 0.12
  * score / lead 差 20-40 倍

这些值在导出 ONNX 时写进了图的元数据（`katago.postProcess.*`，见
`dumponnx.cpp`），本脚本从 ONNX 读出来追加到存根尾部（第 11-18 字段）。

用法
----
    python scripts/stub_add_postprocess.py \
        --stub go/newfolder/3/kata1-b18c384nbt-....bin.gz \
        --onnx b18.onnx

    # 批量：--onnx 给一个目录，按文件名前缀匹配
    python scripts/stub_add_postprocess.py --stub-dir go/newfolder/3 --onnx-dir ./onnx

幂等：已经带 postProcessParams 的存根会被原样保留（除非 --force）。
"""
import argparse
import gzip
import os
import re

KEYS = [
    "katago.postProcess.tdScoreMultiplier",
    "katago.postProcess.scoreMeanMultiplier",
    "katago.postProcess.scoreStdevMultiplier",
    "katago.postProcess.leadMultiplier",
    "katago.postProcess.varianceTimeMultiplier",
    "katago.postProcess.shorttermValueErrorMultiplier",
    "katago.postProcess.shorttermScoreErrorMultiplier",
    "katago.postProcess.outputScaleMultiplier",
]


def read_onnx_params(onnx_path):
    import onnx
    m = onnx.load(onnx_path, load_external_data=False)
    props = {p.key: p.value for p in m.metadata_props}
    missing = [k for k in KEYS if k not in props]
    if missing:
        raise SystemExit("ONNX 缺元数据：%s" % ", ".join(missing))
    return [props[k] for k in KEYS]


def load_stub(path):
    with gzip.open(path, "rb") as f:
        return f.read().decode("ascii")


def save_stub(path, text):
    raw = text.encode("ascii")
    if not raw.endswith(b"\n"):
        raw += b"\n"
    with open(path, "wb") as f:
        f.write(gzip.compress(raw, compresslevel=9, mtime=0))


def add_params(text, params):
    """把 8 个参数追加为第 11-18 字段；已有则替换。

    第 10 字段必须是 metaEncoderVersion（无 InputMeta 的模型写 0）。少了它，
    第 11 字段起的 postProcessParams 会被引擎误读成 metaEncoderVersion。
    """
    lines = text.rstrip("\n").split("\n")
    if len(lines) < 10:
        lines.append("0")
    if len(lines) >= 18:
        return "\n".join(lines[:10] + params) + "\n"
    return "\n".join(lines[:10] + params) + "\n"


def main():
    ap = argparse.ArgumentParser(
        description="给存根补 ModelPostProcessParams",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--stub", help="单个存根路径")
    ap.add_argument("--onnx", help="对应的 ONNX（提供 katago.postProcess.*）")
    ap.add_argument("--stub-dir", help="批量：存根目录")
    ap.add_argument("--onnx-dir", help="批量：ONNX 目录（按文件名前缀匹配）")
    ap.add_argument("--force", action="store_true", help="已有参数也重写")
    args = ap.parse_args()

    if args.stub:
        if not args.onnx:
            raise SystemExit("--stub 需要配 --onnx")
        params = read_onnx_params(args.onnx)
        text = load_stub(args.stub)
        lines = text.rstrip("\n").split("\n")
        if len(lines) >= 18 and not args.force:
            print("已有 postProcess，跳过（--force 可重写）：%s" % args.stub)
            return
        save_stub(args.stub, add_params(text, params))
        print("%s: +%d 字段 %s（%d 字节）" % (args.stub, len(params), ",".join(params),
                                              os.path.getsize(args.stub)))
        return

    if args.stub_dir and args.onnx_dir:
        onnxes = {}
        for n in os.listdir(args.onnx_dir):
            if n.endswith(".onnx"):
                onnxes[n[:-5]] = os.path.join(args.onnx_dir, n)
        for n in sorted(os.listdir(args.stub_dir)):
            if not n.endswith(".bin.gz"):
                continue
            stem = n[:-len(".bin.gz")]
            hit = onnxes.get(stem)
            if hit is None:
                # 前缀匹配：存根名通常比 onnx 名长（带 -s...-d... 后缀）
                for k, v in onnxes.items():
                    if stem.startswith(k) or k.startswith(stem):
                        hit = v
                        break
            if hit is None:
                print("跳过（找不到 ONNX）：%s" % n)
                continue
            p = os.path.join(args.stub_dir, n)
            params = read_onnx_params(hit)
            text = load_stub(p)
            lines = text.rstrip("\n").split("\n")
            if len(lines) >= 18 and not args.force:
                print("已有 postProcess，跳过：%s" % n)
                continue
            save_stub(p, add_params(text, params))
            print("%s: +%s（%d 字节）" % (n, ",".join(params), os.path.getsize(p)))
        return

    raise SystemExit("需要 --stub/--onnx 或 --stub-dir/--onnx-dir")


if __name__ == "__main__":
    main()
