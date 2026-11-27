#!/usr/bin/env python3
"""
quantize_dlc.py -- turn a float .dlc into the int8 .dlc the engine runs on HTP.

Recipe (verified end to end on SM8550 / snpe_2_51_0 skel, see README):

  1. qairt-converter  float ONNX -> plain (unencrypted) float .dlc
       qairt-converter -i model.onnx -o model.dlc \
           -s InputSpatial 1,22,19,19 -s InputGlobal 1,19,1,1 \
           -s InputMask 1,1,19,19
     (all three inputs need a pinned batch dim or the converter refuses;
      the full model must have its output Identity nodes removed first --
      opset20 rejects Identity while ReduceSum needs >=13, so no single
      opset works for the whole graph)

  2. this script  float .dlc -> int8 .dlc (int8 I/O, all five outputs)
       snpe-dlc-quant --input_dlc model.dlc --output_dlc model_int8.dlc \
           --input_list input_list.txt --use_enhanced_quantizer
     input_list order must match the dlc's declared input order (read it
     from qairt-dlc-info's "Input Name" table): QAIRT2.51 declares
     InputSpatial, InputGlobal, InputMask; the older2.40 chain declared
     Mask, Spatial, Global. Wrong order fails with
     "populateInputTensorFromFiles failed for input tensor ... index N".

     option-66 status: every quantizer writes a GraphHtpSettings entry with
     id66 into the dlc. With a MATCHED toolchain/runtime pair (both2.51)
     the skel logs "unexpected GraphHtpSettings option 66" but execution
     proceeds normally -- it is non-fatal. With an older SDK's output on the
     app's runtime it WAS fatal for int8 I/O (remote_handle64_invoke failed,
     no moves), which is why the toolchain version must match the device
     runtime (or the whole SDK stack, libs + skel, must be swapped in as a
     pair).

     Known good numbers on SM8550 (b20c256, ten one-second searches):
       float dlc on DSP                     274 nnEval/s
       int8, QAIRT2.40 SDK stack            912 nnEval/s
       int8, QAIRT2.51 tools + app runtime  901 nnEval/s   <- this recipe
       QNN int8 (reference path)           1098 nnEval/s

Usage:
  python quantize_dlc.py --dlc model.dlc --out model_int8.dlc \
      [--samples 12] [--seed 42] [--workdir ./quant_work]

Environment: python3.10 for the QAIRT2.51 SDK (its Windows pyds are
Py310/Py312 only --3.8 has no module,3.12 lost distutils -- so3.10 is the
sweet spot) with numpy/pyyaml/onnx==1.16.2/tqdm/protobuf/packaging,
PYTHONPATH=<sdk>/lib/python and <sdk>/bin/x86_64-windows-msvc on PATH.
"""

import argparse
import os
import subprocess
import sys

import numpy as np

# Input order the quantizer expects: the dlc's declared input order. The
# QAIRT2.51 converter declares InputSpatial, InputGlobal, InputMask (the ONNX
# declaration order); the older2.40 chain produced Mask, Spatial, Global
# instead -- feeding the wrong order fails with
# "populateInputTensorFromFiles failed for input tensor ... and index N".
# qairt-dlc-info's "Input Name" table is the authority for a given dlc.
INPUTS = [
    ("spatial", 1 * 19 * 19 * 22),
    ("global", 1 * 19 * 1),
    ("mask", 1 * 19 * 19),
]


def make_calibration(workdir: str, samples: int, seed: int) -> str:
    """Write raw float32 calibration files plus input_list.txt.

    The data is synthetic but shaped like real KataGo features: the mask is a
    full board with scattered off-board holes, channel 0 of the spatial tensor
    mirrors the mask, a quarter of the other channels are 0/1 indicators and
    the rest are signed features in [-1, 1]; global features are
    N(0, 0.5). Accuracy-critical deployments should replace this with real
    dumps (KATAGO_INPUT_DUMP on the engine side).
    """
    os.makedirs(workdir, exist_ok=True)
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(samples):
        m = np.ones((19, 19), np.float32)
        if i % 3 != 0:
            for _ in range(int(rng.integers(5, 60))):
                m[int(rng.integers(0, 19)), int(rng.integers(0, 19))] = 0.0
        spatial = np.zeros((19, 19, 22), np.float32)
        spatial[:, :, 0] = m
        for c in range(1, 22):
            if c % 4 == 0:
                spatial[:, :, c] = (rng.random((19, 19)) > 0.7).astype(np.float32)
            else:
                spatial[:, :, c] = rng.uniform(-1, 1, size=(19, 19)).astype(np.float32)
        glob = rng.normal(0, 0.5, size=(19, 1)).astype(np.float32)
        paths = []
        for (stem, _), arr in zip(INPUTS, (m.reshape(19, 19), spatial, glob)):
            p = os.path.join(workdir, "%s_%02d.raw" % (stem, i))
            arr.astype(np.float32).tofile(p)
            paths.append(os.path.abspath(p))
        lines.append(" ".join(paths))
    list_path = os.path.join(workdir, "input_list.txt")
    with open(list_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return list_path


def find_quantizer(sdk: str) -> str:
    # snpe-dlc-quant is the recipe that produced every working on-device dlc
    # (int8 I/O, all five outputs, runs on the app's matched runtime);
    # qairt-quantizer is kept as a fallback for SDKs without the classic tool.
    for name in ("snpe-dlc-quant.exe", "snpe-dlc-quant",
                 "qairt-quantizer", "qairt-quantizer.exe"):
        p = os.path.join(sdk, "bin", "x86_64-windows-msvc", name)
        if os.path.exists(p):
            return p
        p = os.path.join(sdk, "bin", name)
        if os.path.exists(p):
            return p
    raise SystemExit("no quantizer (snpe-dlc-quant / qairt-quantizer) under %s" % sdk)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dlc", required=True, help="float .dlc from qairt-converter")
    ap.add_argument("--out", required=True, help="output int8 .dlc")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workdir", default=None, help="calibration scratch dir")
    ap.add_argument("--input-list", default=None,
                    help="use this calibration input_list instead of generating synthetic "
                         "data -- build it from real positions with scripts/make_calibration.py "
                         "(see the accuracy note in the docstring)")
    ap.add_argument("--sdk", default=os.environ.get("QAIRT_SDK", ""),
                    help="QAIRT SDK root (or set QAIRT_SDK)")
    ap.add_argument("--python", default=sys.executable,
                    help="python for the SDK tools (must be 3.8-3.10)")
    args = ap.parse_args()

    if not args.sdk:
        raise SystemExit("--sdk or QAIRT_SDK is required")
    workdir = args.workdir or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                           "quant_work")
    if args.input_list:
        input_list = os.path.abspath(args.input_list)
        if not os.path.exists(input_list):
            raise SystemExit("--input-list %s does not exist" % input_list)
        with open(input_list) as f:
            nlines = sum(1 for line in f if line.strip())
        print("calibration: %d real samples from %s" % (nlines, input_list))
    else:
        input_list = make_calibration(workdir, args.samples, args.seed)
        print("calibration: %d SYNTHETIC samples (see docstring -- real positions "
              "cut policy KL ~10x)" % args.samples)

    quantizer = find_quantizer(args.sdk)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(args.sdk, "lib", "python") + os.pathsep + \
        env.get("PYTHONPATH", "")
    env["PATH"] = os.path.join(args.sdk, "bin", "x86_64-windows-msvc") + \
        os.pathsep + env.get("PATH", "")

    if "snpe-dlc-quant" in os.path.basename(quantizer):
        # The proven recipe: int8 I/O dlc with all five outputs. Runs on the
        # app's own runtime when the SDK matches it (QAIRT/SNPE2.51); with a
        # mismatched (older) SDK the same output trips the skel's option-66
        # graph-setting rejection, which is fatal for int8 I/O.
        cmd = [quantizer,
               "--input_dlc", os.path.abspath(args.dlc),
               "--output_dlc", os.path.abspath(args.out),
               "--input_list", input_list,
               "--use_enhanced_quantizer"]
    else:
        # Fallback: qairt-quantizer keeps float I/O by default (see docstring).
        cmd = [args.python, quantizer,
               "-i", os.path.abspath(args.dlc),
               "-o", os.path.abspath(args.out),
               "-l", input_list,
               "--preserve_io_datatype"]
    print("+", " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit("quantizer failed with %d" % rc)
    print("wrote", args.out, "(%d bytes)" % os.path.getsize(args.out))
    print("next: push next to the engine's .bin.gz stub with the SAME stem,")
    print("      e.g. files/app/snpetest/<name>.dlc + <name>.bin.gz")


if __name__ == "__main__":
    main()
