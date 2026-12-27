#!/usr/bin/env python3
"""make_gembed_calib.py -- 为 tap-split 校准集补 gembed 列。

tap-split 的图输入是 `ginputresult`（cTrunk 维），它是 `global @ ginputw` 的
结果。引擎在 CPU 上算（`computeGlobalEmbedding`），但**量化校准**需要同一批
向量当输入，所以这里离线算好落盘。

    gembed[c] = Σ_k W[c,k,0,0] * global[k]

W 取自 `dumponnx` 全图的 `model.linear_global.W`（shape [cTrunk, 19, 1, 1]，
无 bias —— `trunk/initbias` 的 bias 在图内）。

用法：
    python scripts/make_gembed_calib.py \
        --onnx b18_ns8.onnx --cal-dir calib/conv-19x19-60e \
        --out calib/tap-19x19

输出目录里会放：
    spatial_NNNN.raw  mask_NNNN.raw  gembed_NNNN.raw  input_list_c.txt
`input_list_c.txt` 的列序必须按 DLC 输入名排序（`--input_list` 是按位置喂的）：
    mask spatial gembed
对应 InputMask / InputSpatial / ginputresult。`--cal-dir` 与 `--out` 可以是同一个
目录（只补 gembed 列，不会自我覆盖）。
"""
import argparse
import glob
import os
import shutil

import numpy as np
import onnx
from onnx import numpy_helper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, help="dumponnx 全图（含 model.linear_global.W）")
    ap.add_argument("--cal-dir", required=True, help="已有校准集（含 spatial_/mask_/global_）")
    ap.add_argument("--out", required=True, help="输出目录")
    args = ap.parse_args()

    m = onnx.load(args.onnx, load_external_data=False)
    w = next((t for t in m.graph.initializer if t.name == "model.linear_global.W"), None)
    if w is None:
        raise SystemExit("图里找不到 model.linear_global.W（用 dumponnx 全图，不要用 trunk 图）")
    W = numpy_helper.to_array(w).astype(np.float32)   # [cTrunk, 19, 1, 1]
    c_trunk = W.shape[0]
    W = W.reshape(c_trunk, -1)                        # [cTrunk, nGlobal]
    print(f"cTrunk={c_trunk}  nGlobal={W.shape[1]}")

    os.makedirs(args.out, exist_ok=True)
    spatials = sorted(glob.glob(os.path.join(args.cal_dir, "spatial_*.raw")))
    if not spatials:
        raise SystemExit(f"{args.cal_dir} 里没有 spatial_*.raw")

    lines = []
    skipped = 0
    for sp in spatials:
        stem = os.path.basename(sp)[len("spatial_"):-len(".raw")]
        gp = os.path.join(args.cal_dir, f"global_{stem}.raw")
        mp = os.path.join(args.cal_dir, f"mask_{stem}.raw")
        if not (os.path.exists(gp) and os.path.exists(mp)):
            skipped += 1
            continue
        gl = np.fromfile(gp, dtype=np.float32)
        if gl.size != W.shape[1]:
            print(f"  {stem}: global 维度 {gl.size} != {W.shape[1]}，跳过")
            skipped += 1
            continue
        gem = W @ gl                                   # [cTrunk]
        gem.astype(np.float32).tofile(os.path.join(args.out, f"gembed_{stem}.raw"))
        # out 与 cal_dir 相同时不要 self-copy（shutil 会报 SameFileError）
        for src_path, name in ((sp, "spatial"), (mp, "mask")):
            dst_path = os.path.join(args.out, f"{name}_{stem}.raw")
            if os.path.abspath(src_path) != os.path.abspath(dst_path):
                shutil.copyfile(src_path, dst_path)
        lines.append(
            f"{args.out}/mask_{stem}.raw {args.out}/spatial_{stem}.raw {args.out}/gembed_{stem}.raw"
        )

    with open(os.path.join(args.out, "input_list_c.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")

    print(f"写出 {len(lines)} 组（跳过 {skipped}）-> {args.out}")
    print("input_list_c.txt 首行:", lines[0] if lines else "(空)")


if __name__ == "__main__":
    main()
