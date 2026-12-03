#!/usr/bin/env python3
"""
quantize_tflite_int8.py -- drive onnx2tf's INT8 post-training quantization with
calibration data that is fed to the model in *raw* feature space.

onnx2tf's -cind normalization is (x - mean) / std, so for models whose graph
consumes raw features (like KataGo nets: stones in {-1,0,1}, komi, masks in
{0,1}) the mean/std must be identity (0/1) -- otherwise the calibration ranges
get distorted (mask std is ~1e-6, which explodes the data) and the quantized
graph can even divide by a quantized-to-zero divisor.

Usage:
  python quantize_tflite_int8.py --onnx b20_g2.onnx --outdir exp_g5 \
      --sp-npy sp_t.npy --sp-mean sp_mean_t.npy --sp-std sp_std_t.npy \
      --gl-npy gl_t.npy --gl-mean ... --mk-npy ... [--qt per-tensor]
"""

import argparse
import json
import subprocess
import sys

import numpy as np

INPUTS = [
    # (onnx input name, npy key, mean array file, std array file)
    ("InputSpatial", "sp"),
    ("InputGlobal", "gl"),
    ("InputMask", "mk"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--qt", default="per-channel", choices=["per-channel", "per-tensor"])
    for key in ("sp", "gl", "mk"):
        ap.add_argument("--%s-npy" % key, required=True)
        ap.add_argument("--%s-mean" % key, required=True)
        ap.add_argument("--%s-std" % key, required=True)
    ap.add_argument("--cind-raw", action="store_true",
                    help="feed raw features (identity mean/std); default: read the given arrays")
    args = ap.parse_args()

    cmd = [sys.executable, "-m", "onnx2tf", "-i", args.onnx, "-o", args.outdir,
           "-oiqt", "-qt", args.qt]
    for name, key in INPUTS:
        npy = getattr(args, key + "_npy")
        if args.cind_raw:
            # identity normalization, broadcast scalars (a full-shaped literal
            # would blow past the Windows command-line length limit)
            mean_lit, std_lit = "0.0", "1.0"
        else:
            data = np.load(npy).astype(np.float32)
            del data
            mean = np.load(getattr(args, key + "_mean")).astype(np.float32)
            std = np.load(getattr(args, key + "_std")).astype(np.float32)
            mean_lit = json.dumps(np.asarray(mean, dtype=float).tolist())
            std_lit = json.dumps(np.asarray(std, dtype=float).tolist())
        cmd += ["-cind", name, npy, mean_lit, std_lit]

    print("running:", " ".join(cmd[:8]), "...")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-3000:])
    if proc.returncode != 0:
        print(proc.stderr[-3000:], file=sys.stderr)
        sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
