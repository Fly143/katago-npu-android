#!/usr/bin/env python3
"""
make_calibration.py -- build per-channel mean/std + .npy stacks for onnx2tf
quantization from KataGo position dumps (dumpfresh2 layout).

Input: a directory of spatial_*.raw / global_*.raw / mask_*.raw dumps
       (NHWC spatial [19,19,22], global [19], mask [1,19,19], float32).
Output: sp/gl/mk .npy stacks + per-channel mean/std .npy files, ready for
        onnx2tf -cind (mean/std are passed as inline python literals).

Usage:
    python make_calibration.py --dumps <dump_dir> --out <calib_dir> [--count200]
"""

import argparse
import glob
import os

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True, help="dir with spatial_*.raw etc")
    ap.add_argument("--out", required=True, help="output dir for npy files")
    ap.add_argument("--count", type=int, default=200, help="max dumps to use")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dumps, "spatial_*.raw")))[: args.count]
    if not files:
        raise SystemExit("no spatial_*.raw found in %s" % args.dumps)
    sp, gl, mk = [], [], []
    for f in files:
        sp.append(np.fromfile(f, dtype=np.float32).reshape(19, 19, 22))
        gl.append(np.fromfile(f.replace("spatial_", "global_"), dtype=np.float32).reshape(19, 1, 1))
        mk.append(np.fromfile(f.replace("spatial_", "mask_"), dtype=np.float32).reshape(1, 19, 19))
    # ONNX layout is NCHW for spatial, [N,19,1,1] for global
    sp = np.stack([np.transpose(x, (2, 0, 1)) for x in sp])
    gl = np.stack(gl)
    mk = np.stack(mk)

    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "sp.npy"), sp)
    np.save(os.path.join(args.out, "gl.npy"), gl)
    np.save(os.path.join(args.out, "mk.npy"), mk)

    stats = {
        "sp": (sp.mean(axis=(0, 2, 3)).reshape(1, 22, 1, 1),
               sp.std(axis=(0, 2, 3)).reshape(1, 22, 1, 1)),
        "gl": (gl.mean(axis=(0, 2, 3)).reshape(1, 19, 1, 1),
               gl.std(axis=(0, 2, 3)).reshape(1, 19, 1, 1)),
        "mk": (mk.mean().reshape(1, 1, 1, 1), mk.std().reshape(1, 1, 1, 1)),
    }
    for key, (mean, std) in stats.items():
        np.save(os.path.join(args.out, f"{key}_mean.npy"), mean)
        np.save(os.path.join(args.out, f"{key}_std.npy"), std + 1e-6)

    print("dumps used: %d" % len(files))
    print("wrote stacks + mean/std to %s" % args.out)
    print("onnx2tf -cind literals:")
    for key in ("sp", "gl", "mk"):
        m = np.load(os.path.join(args.out, f"{key}_mean.npy")).astype(float)
        s = np.load(os.path.join(args.out, f"{key}_std.npy")).astype(float)
        print(f"  {key.upper()}M={m.tolist()!r}")
        print(f"  {key.upper()}S={s.tolist()!r}")


if __name__ == "__main__":
    main()
