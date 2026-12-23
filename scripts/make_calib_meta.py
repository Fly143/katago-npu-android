#!/usr/bin/env python3
"""make_calib_meta.py -- 给校准集加一列 InputMeta（全 0）。

为什么需要
----------
version 15 + `metaEncoderVersion = 1` 的模型（`b18c384nbt-humanv0`）有
`InputMeta [1,192,1,1]`。量化器的 `--input_list` 必须**每个输入一列**，
少一列就报：

    Netrun failure while generating activations!

`InputMeta` 是 SGF 元数据特征。GTP 对局没有元数据，引擎喂全 0
（`NNEvaluator::fillRowBufs` 在 `sgfMeta == NULL` 时会 fatal，
但配了 `humanSLProfile` 后会按档位填；量化校准阶段没有具体对局，
用全 0 是合理的——它覆盖的是"无元数据"这个最常见的情形）。

用法
----
    python scripts/make_calib_meta.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta --channels 192

产物
----
    <out>/meta_NNNN.raw     [channels] float32，全 0
    <out>/input_list.txt    四列：mask spatial global meta（绝对路径）

`--channels` 从 ONNX 的 `InputMeta` 维度读，humanv0 是 192。
"""
import argparse
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser(
        description="给校准集加一列 InputMeta（全 0）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--cal-dir", required=True,
                    help="源校准目录（含 spatial_*.raw / mask_*.raw / global_*.raw）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--channels", type=int, default=192,
                    help="InputMeta 通道数（humanv0 = 192）")
    ap.add_argument("--onnx", default=None,
                    help="可选：从 ONNX 自动读 InputMeta 通道数")
    args = ap.parse_args()

    channels = args.channels
    if args.onnx:
        try:
            import onnx
            m = onnx.load(args.onnx, load_external_data=False)
            for i in m.graph.input:
                if i.name == "InputMeta":
                    dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
                    if len(dims) >= 2 and dims[1] > 0:
                        channels = dims[1]
                    break
            print("从 ONNX 读到 InputMeta 通道数：%d" % channels)
        except ImportError:
            print("没装 onnx，用 --channels %d" % channels)

    masks = sorted(f for f in os.listdir(args.cal_dir)
                   if f.startswith("mask_") and f.endswith(".raw"))
    if not masks:
        raise SystemExit("找不到 mask_*.raw：%s" % args.cal_dir)

    os.makedirs(args.out, exist_ok=True)
    lines = []
    for name in masks:
        stem = name[len("mask_"):-len(".raw")]
        p_meta = os.path.join(args.out, "meta_" + stem + ".raw")
        np.zeros(channels, dtype=np.float32).tofile(p_meta)
        p_mk = os.path.abspath(os.path.join(args.cal_dir, name))
        p_sp = os.path.abspath(os.path.join(args.cal_dir, "spatial_" + stem + ".raw"))
        p_gl = os.path.abspath(os.path.join(args.cal_dir, "global_" + stem + ".raw"))
        for p in (p_mk, p_sp, p_gl):
            if not os.path.exists(p):
                raise SystemExit("缺文件：%s" % p)
        lines.append("%s %s %s %s" % (p_mk, p_sp, p_gl, os.path.abspath(p_meta)))

    dst = os.path.join(args.out, "input_list.txt")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("写出 %s（%d 组，meta %d 通道）" % (dst, len(lines), channels))
    print("  meta: %d B (expect %d)"
          % (os.path.getsize(lines[0].split()[3]), channels * 4))


if __name__ == "__main__":
    main()