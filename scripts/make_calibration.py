#!/usr/bin/env python3
"""Turn real engine input dumps into calibration data for both backends.

    # 1) collect real positions on device (run some games):
    #    KATAGO_DUMP_INPUTS=/data/local/tmp/cal adb shell ... katago gtp ...
    # 2) adb pull /data/local/tmp/cal ./cal
    # 3) this script:
    python scripts/make_calibration.py --dump ./cal --out ./calib

Outputs (both consumed directly by the quantizers):

    calib/input_list.txt          SNPE / snpe-dlc-quant   (one sample per line)
    calib/inputspatial.npy        TFLite rep-dataset      (NHWC, stacked)
    calib/inputglobal.npy
    calib/inputmask.npy
    calib/split.json              which sample indices went to calibration / test

Why real data matters: with synthetic uniform noise the int8 outputs drift far
more than necessary, because the value/score heads never see the activation
ranges they actually encounter. Measured on held-out real positions, switching
to real calibration cut policy KL from 0.45 to 0.047 (9.7x) and roughly halved
the score/value error.

--holdout keeps the last N samples out of the calibration set and reports them
in split.json, so accuracy can be measured on positions the quantizer never saw.
Never calibrate and test on the same samples: doing so once made the real
calibration look *worse* than synthetic, purely because the test inputs were
out of the calibration distribution.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

STEMS = ("spatial", "global", "mask")


def index_of(path):
    """spatial_0007.raw -> 7"""
    base = os.path.splitext(os.path.basename(path))[0]
    return int(base.rsplit("_", 1)[1])


def load_dump(dump_dir):
    """Return {sample_index: {stem: np.ndarray}} for every complete sample."""
    per_stem = {}
    for stem in STEMS:
        files = glob.glob(os.path.join(dump_dir, "%s_*.raw" % stem))
        per_stem[stem] = {index_of(f): f for f in files}
    common = set.intersection(*(set(v) for v in per_stem.values()))
    if not common:
        raise SystemExit("no complete samples (need spatial_*/global_*/mask_*) in %s" % dump_dir)
    samples = {}
    for i in sorted(common):
        samples[i] = {stem: np.fromfile(per_stem[stem][i], dtype=np.float32)
                      for stem in STEMS}
    return samples


def shapes_of(samples):
    first = samples[min(samples)]
    return {k: v.size for k, v in first.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dump", required=True, help="directory written by KATAGO_DUMP_INPUTS")
    ap.add_argument("--out", required=True, help="output calibration directory")
    ap.add_argument("--spatial", type=int, default=19, help="board size (spatial side)")
    ap.add_argument("--channels", type=int, default=22, help="spatial input channels")
    ap.add_argument("--global-channels", type=int, default=19,
                    help="global feature count (19 for every KataGo V7 net); NOT the board size")
    ap.add_argument("--order", default="spatial,global,mask",
                    help="input order the .dlc declares (qairt-dlc-info 'Input Name' table)")
    ap.add_argument("--holdout", type=int, default=0,
                    help="keep the last N samples for testing instead of calibrating on them")
    ap.add_argument("--limit", type=int, default=0, help="use at most N calibration samples")
    ap.add_argument("--global-fill", nargs="?", const=20.0, type=float, default=None,
                    metavar="KOMI",
                    help="append samples that widen the global-input range so this komi "
                         "magnitude survives int8 (default 20). Without it, a real-position "
                         "set that only saw ordinary komi calibrates the input to about "
                         "+-0.5 (= komi +-10) and larger komi saturates. Note the quantiser "
                         "must run WITHOUT --use_enhanced_quantizer, which optimises the "
                         "range and discards these outliers")
    args = ap.parse_args()

    samples = load_dump(args.dump)
    idx = sorted(samples)
    print("found %d complete samples in %s" % (len(idx), args.dump))

    sizes = shapes_of(samples)
    expect = {"spatial": args.channels * args.spatial * args.spatial,
              "global": args.global_channels, "mask": args.spatial * args.spatial}
    for stem, want in expect.items():
        if sizes[stem] != want:
            raise SystemExit("%s has %d floats, expected %d for %dx%d/%dch -- pass "
                             "--spatial/--channels" % (stem, sizes[stem], want,
                                                       args.spatial, args.spatial, args.channels))

    test_idx = idx[-args.holdout:] if args.holdout > 0 else []
    cal_idx = [i for i in idx if i not in test_idx]
    if args.limit > 0:
        cal_idx = cal_idx[:args.limit]
    if not cal_idx:
        raise SystemExit("no calibration samples after holdout/limit")

    order = [s.strip() for s in args.order.split(",")]
    if set(order) != set(STEMS):
        raise SystemExit("--order must be a permutation of %s" % (STEMS,))

    os.makedirs(args.out, exist_ok=True)

    # Optional: widen the global input to the full legal komi span. The engine
    # encodes komi as rowGlobal[5] = selfKomi/20 and clamps selfKomi to
    # +-(boardArea+1); ordinary games only ever produce about +-0.5, so an
    # int8 quantiser calibrated purely on those clamps any komi beyond +-10.
    # Adding two synthetic rows (real features, extreme komi) costs nothing in
    # accuracy -- the global vector is only 19 wide -- and removes the limit.
    extra = {}
    if args.global_fill is not None:
        komi_span = args.global_fill / 20.0    # engine encodes komi as selfKomi/20
        base = min(cal_idx)
        for tag, val in (("kmax", komi_span), ("kmin", -komi_span)):
            g = samples[base]["global"].copy()
            if g.size > 5:
                g[5] = val
            stem = "global_%s" % tag
            p = os.path.join(args.out, stem + ".raw")
            g.astype(np.float32).tofile(p)
            extra[stem] = {"global": p, "sample": base}
        print("global-fill: added rows with komi/20 = +-%.3f (covers komi +-%.1f)"
              % (komi_span, komi_span * 20))

    # --- SNPE / snpe-dlc-quant: one line per sample, in the dlc's input order
    lines = []
    for i in cal_idx:
        lines.append(" ".join(os.path.abspath(os.path.join(
            args.dump, "%s_%04d.raw" % (stem, i))) for stem in order))
    for stem, info in extra.items():
        base = info["sample"]
        parts = []
        for s in order:
            parts.append(os.path.abspath(info["global"]) if s == "global"
                         else os.path.abspath(os.path.join(args.dump, "%s_%04d.raw" % (s, base))))
        lines.append(" ".join(parts))
    list_path = os.path.join(args.out, "input_list.txt")
    with open(list_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    # --- TFLite rep-dataset: stacked .npy, spatial as NHWC (the tflite is NHWC)
    side, ch, gch = args.spatial, args.channels, args.global_channels
    spatial, glob_, mask = [], [], []
    for i in cal_idx:
        spatial.append(samples[i]["spatial"].reshape(ch, side, side).transpose(1, 2, 0))
        glob_.append(samples[i]["global"].reshape(1, 1, gch))
        mask.append(samples[i]["mask"].reshape(side, side, 1))
    for stem, info in extra.items():   # keep the global-fill rows in both formats
        base = info["sample"]
        spatial.append(samples[base]["spatial"].reshape(ch, side, side).transpose(1, 2, 0))
        glob_.append(np.fromfile(info["global"], dtype=np.float32).reshape(1, 1, gch))
        mask.append(samples[base]["mask"].reshape(side, side, 1))
    np.save(os.path.join(args.out, "inputspatial.npy"), np.stack(spatial).astype(np.float32))
    np.save(os.path.join(args.out, "inputglobal.npy"), np.stack(glob_).astype(np.float32))
    np.save(os.path.join(args.out, "inputmask.npy"), np.stack(mask).astype(np.float32))

    meta = {"calibration": cal_idx, "holdout": test_idx,
            "order": order, "spatial": side, "channels": ch}
    with open(os.path.join(args.out, "split.json"), "w") as f:
        json.dump(meta, f, indent=1)

    print("wrote %s (+ %d npy arrays)" % (list_path, 3))
    print("  calibration samples: %d" % len(cal_idx))
    if test_idx:
        print("  HELD OUT for testing: %s" % test_idx)
    print("  spatial npy: %s" % (np.stack(spatial).shape,))
    print()
    print("next:")
    print("  dlc   : snpe-dlc-quant --input_dlc float.dlc --output_dlc int8.dlc \\")
    print("             --input_list %s --use_enhanced_quantizer" % list_path)
    print("  tflite: python scripts/quantize_tflite.py float.tflite int8.tflite \\")
    print("             --rep-dir %s" % args.out)


if __name__ == "__main__":
    sys.exit(main())
