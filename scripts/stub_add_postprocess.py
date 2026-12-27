#!/usr/bin/env python3
"""stub_add_postprocess.py -- 给存根补 ModelPostProcessParams。

两种存根，两种写法
------------------
**元数据存根**（9~17 行纯文本，如 `kata1-b18c384nbt-….bin.gz`）：
postProcessParams 是**第 11-18 个字段**。第 10 字段必须是
`metaEncoderVersion`（无 InputMeta 的模型写 0），否则第 11 字段起的 pp 会被
引擎误读成 metaEncoderVersion。

**tap 存根**（`make_stub.py` 产出的完整模型文件 + 尾部标记，走
`fullModelSidecar` 分支）：没有 token 位，pp 用尾部标记声明：

    POST_PROCESS=tdScore,scoreMean,scoreStdev,lead,varTime,stValueError,stScoreError,outputScale

注意 tap 模式下 `outputScaleMultiplier` **必须是 1**。模型文件里写的是 8，
那是给完整图用的（图内 policy 被 scale8 压过，需要 ×8 补回来）；tap 模式的图
输出是卷积原始输出、value head 在 CPU 上算，再乘 8 会让三个 tap 特征整体放大
8 倍。

为什么需要
----------
不写 pp 时 `desc.postProcessParams` 停在 ModelDesc 的默认值：
`tdScore=20, scoreMean=20, scoreStdev=20, lead=20, varTime=40,
stValueError=0.25, stScoreError=30, osm=1`。

前 7 个里只有 `stScoreError` 与真实模型（150）不同，所以多数情况下看不出问题；
但手写错值会出大事故 —— 实测 M2 的 tap 存根写成 `0,20,20,20,20,40,0.25`
（相对正确值整体错位一格）时，`whiteLead` 偏到 **-72 目**（50 路棋盘满分 2500，
-72 明显不合理）。

用法
----
    # tap 存根（幂等，会替换已有的 POST_PROCESS 行）
    python scripts/stub_add_postprocess.py --tap --stub go/newfolder/3/b28.bin.gz

    # 从 ONNX 读（元数据里带 katago.postProcess.* 时）
    python scripts/stub_add_postprocess.py --tap --stub m2.bin.gz --onnx m2_50_ns8.onnx

    # 元数据存根（保持原行为：写第 11-18 字段）
    python scripts/stub_add_postprocess.py --stub kata1-b18....bin.gz --onnx b18.onnx

    # 批量
    python scripts/stub_add_postprocess.py --stub-dir go/newfolder/3 --onnx-dir ./onnx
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

# b18 / b28 / M2 / humanv0 的完整模型文件里就是这 7 个值。
# kata9x9 是 ver 12，模型文件里没有 pp 行，应保持默认（不加标记）。
DEFAULT_PP = ["20", "20", "20", "20", "40", "0.25", "150"]

TAP_MARKER = b"\nPOST_PROCESS="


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
    """把 8 个参数写成第 11-18 字段；已有则替换。

    第 10 字段必须是 metaEncoderVersion（无 InputMeta 的模型写 0）。少了它，
    第 11 字段起的 postProcessParams 会被引擎误读成 metaEncoderVersion。
    """
    lines = text.rstrip("\n").split("\n")
    if len(lines) < 10:
        lines.append("0")
    return "\n".join(lines[:10] + params) + "\n"


# ---------------------------------------------------------------- tap 存根

def fmt_num(s):
    """'20.0' -> '20'；其余原样。"""
    try:
        f = float(s)
    except (TypeError, ValueError):
        return str(s)
    return str(int(f)) if f == int(f) else repr(f)


def add_tap_marker(raw, params, force=False):
    """往 tap 存根（二进制）里写 POST_PROCESS 尾部标记。

    只取前 7 个值（tdScore..stScoreError），第 8 个（outputScale）在 tap 模式
    下固定为 1。
    """
    vals = [fmt_num(p) for p in params[:7]]
    line = TAP_MARKER + ",".join(vals).encode() + b",1"

    if TAP_MARKER in raw:
        if not force:
            return raw, None
        raw = re.sub(rb"\nPOST_PROCESS=[^\n]*", b"", raw)

    anchor = b"\nSNPE_OUTPUT_LAYERS="
    i = raw.find(anchor)
    out = raw[:i] + line + raw[i:] if i > 0 else raw.rstrip(b"\n") + line + b"\n"
    return out, ",".join(vals) + ",1"


def run_tap(path, params, force):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    out, used = add_tap_marker(raw, params, force=force)
    if used is None:
        print("已有 POST_PROCESS，跳过（--force 可重写）：%s" % path)
        return
    with gzip.open(path, "wb", compresslevel=9) as f:
        f.write(out)
    print("%s: POST_PROCESS=%s（%d -> %d 字节）" % (path, used, len(raw), len(out)))
    print("  注：tap 模式的 outputScale 固定为 1（模型文件里的 8 只适用于完整图）")


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser(
        description="给存根补 ModelPostProcessParams",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--tap", action="store_true",
                    help="tap 存根模式：写 POST_PROCESS 尾部标记（默认是元数据存根）")
    ap.add_argument("--stub", help="单个存根路径")
    ap.add_argument("--onnx", help="对应的 ONNX（提供 katago.postProcess.*）")
    ap.add_argument("--stub-dir", help="批量：存根目录")
    ap.add_argument("--onnx-dir", help="批量：ONNX 目录（按文件名前缀匹配）")
    ap.add_argument("--values", default=None,
                    help="直接给 7 个值，如 20,20,20,20,40,0.25,150（tap 模式常用）")
    ap.add_argument("--force", action="store_true", help="已有参数也重写")
    args = ap.parse_args()

    def resolve(onnx_path):
        if args.values:
            return [v.strip() for v in args.values.split(",")]
        if onnx_path:
            return read_onnx_params(onnx_path)
        return list(DEFAULT_PP)

    if args.stub:
        if not args.tap and not (args.onnx or args.values):
            raise SystemExit("元数据存根模式需要 --onnx（tap 模式可用 --values 或省略）")
        params = resolve(args.onnx)
        if args.tap:
            run_tap(args.stub, params, args.force)
            return
        text = load_stub(args.stub)
        lines = text.rstrip("\n").split("\n")
        if len(lines) >= 18 and not args.force:
            print("已有 postProcess，跳过（--force 可重写）：%s" % args.stub)
            return
        save_stub(args.stub, add_params(text, params))
        print("%s: +%d 字段 %s（%d 字节）" % (args.stub, len(params), ",".join(params),
                                              os.path.getsize(args.stub)))
        return

    if args.stub_dir:
        onnxes = {}
        if args.onnx_dir:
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
            p = os.path.join(args.stub_dir, n)
            if args.tap:
                run_tap(p, resolve(hit), args.force)
                continue
            if hit is None:
                print("跳过（找不到 ONNX）：%s" % n)
                continue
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
