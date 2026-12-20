#!/usr/bin/env python3
"""validate_positions.py -- score a device-side policy sweep against ORT float.

This is the 60-position independent validation used throughout
docs/Quantization.md. It is deliberately separate from the calibration set:
the calibration positions come from SGF seed 11, this set from seed 99.

Inputs
  --dumps   directory with spatial_XXXX.raw / global_XXXX.raw / mask_XXXX.raw
            (index 0 is the engine's warmup position and is skipped)
  --sweep   the engine's `kata-raw-nn` output for those positions, in the
            "policy" + 19x19 text layout (see scripts/run_sweep.sh)
  --onnx    the float32 reference graph (dumponnx output, e.g. b18_full.onnx)

Outputs (three metrics, all three are reported together on purpose)
  meanCorr  mean Pearson correlation of the policy distribution vs ORT float
  top1      number of positions whose argmax matches the float argmax
  L1(TV)    mean total-variation distance 0.5*sum|p-q|

Usage:
  python scripts/validate_positions.py --dumps <KATAGO_TMP>/val_mid \
      --sweep <KATAGO_TMP>/val_mid_out.txt --onnx <KATAGO_TMP>/b18_full.onnx \
      [--limit 60]

Notes
  * The float graph's dynamic dims are pinned to 1 before ORT loads it.
  * Only channel 0 of the policy output is the board policy; the rest are
    auxiliary heads.
  * A 7-position sweep is NOT representative -- the `mid` variant scored
    0.9413 on 7 positions but 0.9547 on 60. Always use >= 60.
"""
import argparse
import os

import numpy as np
import onnx
import onnxruntime as ort


def parse_sweep(path):
    """Parse the engine's `kata-raw-nn` text output into policy vectors."""
    lines = open(path, "r", errors="replace").read().splitlines()
    res = []
    i = 0
    while i < len(lines):
        if lines[i].strip() == "policy":
            vals = []
            j = i + 1
            while j < len(lines) and len(vals) < 361:
                s = lines[j].strip()
                if not s:
                    j += 1
                    continue
                p = s.split()
                if len(p) != 19:
                    break
                vals.extend(p)
                j += 1
            if len(vals) >= 361:
                res.append(np.array(
                    [0.0 if v.upper() == "NAN" else float(v) for v in vals[:361]]))
                i = j
                continue
        i += 1
    return res


def corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dumps", required=True,
                    help="dir with spatial_XXXX.raw / global_XXXX.raw / mask_XXXX.raw")
    ap.add_argument("--sweep", required=True, help="engine kata-raw-nn output text")
    ap.add_argument("--onnx", required=True, help="float32 reference graph")
    ap.add_argument("--limit", type=int, default=60, help="max positions (default 60)")
    args = ap.parse_args()

    dev = parse_sweep(args.sweep)
    print("device positions:", len(dev))

    m = onnx.load(args.onnx, load_external_data=False)
    for i in m.graph.input:
        for d in i.type.tensor_type.shape.dim:
            if not d.HasField("dim_value"):
                d.dim_value = 1
    fixed = args.onnx.replace(".onnx", "_fix.onnx")
    onnx.save(m, fixed)
    sess = ort.InferenceSession(fixed, providers=["CPUExecutionProvider"])

    cs, l1 = [], []
    t1 = 0
    n = min(len(dev), args.limit)
    for k in range(n):
        idx = k + 1  # 0 is the warmup position
        sp = np.fromfile(os.path.join(args.dumps, f"spatial_{idx:04d}.raw"),
                         dtype=np.float32).reshape(19, 19, 22).transpose(2, 0, 1)
        gl = np.fromfile(os.path.join(args.dumps, f"global_{idx:04d}.raw"),
                         dtype=np.float32)
        mk = np.fromfile(os.path.join(args.dumps, f"mask_{idx:04d}.raw"),
                         dtype=np.float32)
        r = np.asarray(sess.run(["OutputPolicy"], {
            "InputSpatial": sp[None].astype(np.float32),
            "InputGlobal": gl.reshape(1, 19, 1, 1).astype(np.float32),
            "InputMask": mk.reshape(1, 1, 19, 19).astype(np.float32)})[0])
        f = r[0, 0].reshape(-1).astype(np.float64)
        f = np.exp(f - f.max())
        f /= f.sum()
        a = dev[k]
        cs.append(corr(a, f))
        l1.append(np.abs(a - f).sum() / 2)
        t1 += int(a.argmax() == f.argmax())

    cs = np.array(cs)
    l1 = np.array(l1)
    print(f"\n{n} validation positions:")
    print(f"  meanCorr {np.nanmean(cs):.4f}   median {np.nanmedian(cs):.4f}   "
          f"min {np.nanmin(cs):.4f}")
    print(f"  top1 {t1}/{n}")
    print(f"  L1(TV) {np.mean(l1):.4f}")
    print("  per-pos:", " ".join(f"{c:.3f}" for c in cs[:20]))


if __name__ == "__main__":
    main()
