#!/usr/bin/env python3
"""make_calib_board.py -- 把 19×19 校准集 padding 到任意棋盘尺寸。

为什么需要
----------
`calib/conv-19x19-60/` 只有 19×19 的采样。量化 50×50 的 DLC 时，
校准数据必须和图的输入尺寸一致（`[1,22,50,50]`），否则量化器报：

    Netrun failure while generating activations!

KataGo 把小棋盘**居中**放进 NN buffer（`NNPos::getLoc` 的 offset 是
`(nnXLen - xSize) / 2`），所以 padding 也要居中，不是左上角对齐。

用法
----
    # 50×50（M2 等）
    python scripts/make_calib_board.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-50x50-60 --board 50

    # 19×19（原样复制，用于验证脚本本身）
    python scripts/make_calib_board.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-copy --board 19

产物
----
    <out>/spatial_NNNN.raw   [22, board, board] float32
    <out>/mask_NNNN.raw      [1, board, board]  float32
    <out>/global_NNNN.raw    [19]               float32
    <out>/input_list.txt     三列：mask spatial global（绝对路径）

注意
----
* 只改 spatial 和 mask 的空间维度，global 原样复制。
* 棋盘外的点：spatial 填 0，mask 填 0（KataGo 用 mask 表达棋盘大小）。
* 居中偏移 `(board - 19) // 2`，和引擎的 `NNPos::getLoc` 一致。
"""
import argparse
import os

import numpy as np

SRC_BOARD = 19


def main():
    ap = argparse.ArgumentParser(
        description="把 19×19 校准集 padding 到任意棋盘尺寸",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--cal-dir", required=True,
                    help="源校准目录（含 spatial_*.raw / mask_*.raw / global_*.raw）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--board", type=int, default=50, help="目标棋盘尺寸（默认 50）")
    ap.add_argument("--layout", choices=("nhwc", "chw"), default="nhwc",
                    help="源数据布局。引擎 dump 的是 dlc 声明的布局，我们的 dlc "
                         "都是 NHWC（通道在最后一维），默认 nhwc")
    args = ap.parse_args()

    if args.board < SRC_BOARD:
        raise SystemExit(
            "目标尺寸 %d 小于源尺寸 %d，不能 padding。\n"
            "小棋盘请直接用 %d×%d 的校准集（引擎会 padding 进大图）。"
            % (args.board, SRC_BOARD, SRC_BOARD, SRC_BOARD))

    spatials = sorted(f for f in os.listdir(args.cal_dir)
                      if f.startswith("spatial_") and f.endswith(".raw"))
    if not spatials:
        raise SystemExit("找不到 spatial_*.raw：%s" % args.cal_dir)

    os.makedirs(args.out, exist_ok=True)
    off = (args.board - SRC_BOARD) // 2
    lines = []

    for i, name in enumerate(spatials):
        stem = name[len("spatial_"):-len(".raw")]
        # 引擎 dump 的是 DLC 声明的布局：我们的 dlc 都是 NHWC
        # （InputSpatial 1,19,19,22 / InputMask 1,19,19,1），
        # 通道在最后一维。**必须按 NHWC 解析**——早前按 CHW reshape 会把
        # padding 加到错误的轴上（通道被当成长宽），产出的 50×50 校准数据
        # 是垃圾，量化出的 M2 输出编码范围比真实值宽 100 倍
        # （OutputPolicy min −304 而非 −3），设备端输出全零。
        if args.layout == "nhwc":
            sp = np.fromfile(os.path.join(args.cal_dir, name),
                             dtype=np.float32).reshape(SRC_BOARD, SRC_BOARD, 22)
            mk = np.fromfile(os.path.join(args.cal_dir, "mask_" + stem + ".raw"),
                             dtype=np.float32).reshape(SRC_BOARD, SRC_BOARD, 1)
            sp_out = np.zeros((args.board, args.board, 22), dtype=np.float32)
            mk_out = np.zeros((args.board, args.board, 1), dtype=np.float32)
            sp_out[off:off + SRC_BOARD, off:off + SRC_BOARD, :] = sp
            mk_out[off:off + SRC_BOARD, off:off + SRC_BOARD, :] = mk
        else:
            sp = np.fromfile(os.path.join(args.cal_dir, name),
                             dtype=np.float32).reshape(22, SRC_BOARD, SRC_BOARD)
            mk = np.fromfile(os.path.join(args.cal_dir, "mask_" + stem + ".raw"),
                             dtype=np.float32).reshape(1, SRC_BOARD, SRC_BOARD)
            sp_out = np.zeros((22, args.board, args.board), dtype=np.float32)
            mk_out = np.zeros((1, args.board, args.board), dtype=np.float32)
            sp_out[:, off:off + SRC_BOARD, off:off + SRC_BOARD] = sp
            mk_out[:, off:off + SRC_BOARD, off:off + SRC_BOARD] = mk
        gl = np.fromfile(os.path.join(args.cal_dir, "global_" + stem + ".raw"),
                         dtype=np.float32)

        p_sp = os.path.join(args.out, "spatial_" + stem + ".raw")
        p_mk = os.path.join(args.out, "mask_" + stem + ".raw")
        p_gl = os.path.join(args.out, "global_" + stem + ".raw")
        sp_out.tofile(p_sp)
        mk_out.tofile(p_mk)
        gl.tofile(p_gl)
        lines.append("%s %s %s" % (os.path.abspath(p_mk),
                                   os.path.abspath(p_sp),
                                   os.path.abspath(p_gl)))

    dst = os.path.join(args.out, "input_list.txt")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("源 %d×%d -> 目标 %d×%d，offset %d，%d 组"
          % (SRC_BOARD, SRC_BOARD, args.board, args.board, off, len(lines)))
    print("写出 %s" % dst)
    print("  spatial: %d B (expect %d)"
          % (os.path.getsize(lines[0].split()[1]), 22 * args.board * args.board * 4))
    print("  mask:    %d B (expect %d)"
          % (os.path.getsize(lines[0].split()[0]), args.board * args.board * 4))


if __name__ == "__main__":
    main()