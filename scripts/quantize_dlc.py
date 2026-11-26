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

  2. this script  float .dlc -> int8 .dlc with float I/O
       qairt-quantizer -i model.dlc -o model_int8.dlc \
           -l input_list.txt --preserve_io_datatype

     Why --preserve_io_datatype is mandatory:
       * plain snpe-dlc-quant / qairt-quantizer output carries a graph
         setting (id 66) that the app's snpe_2_51_0 skel does not know;
         with int8 I/O the graph then fails to execute ("unexpected
         GraphHtpSettings option 66" -> remote_handle64_invoke failed).
         With float I/O the same setting appears in the log but is no
         longer fatal, and the engine takes its proven float user-buffer
         path.
       * float I/O also means the calibration inputs are plain float32
         raw files, which is what this script generates.

     Known good numbers on SM8550 (b20c256,10 one-second searches):
       float dlc on DSP      274 nnEval/s
       int8 dlc on DSP       463 nnEval/s
       QNN int8 (reference) 1098 nnEval/s

Usage:
  python quantize_dlc.py --dlc model.dlc --out model_int8.dlc \
      [--samples 12] [--seed 42] [--workdir ./quant_work]

Environment: the QAIRT SDK's Python (SDK tools need python3.8-3.10 -- their
native modules link python310.dll/38 -- with numpy/pyyaml/onnx/tqdm/
protobuf installed, PYTHONPATH=<sdk>/lib/python and <sdk>/bin/.../ on PATH).
"""

import argparse
import os
import subprocess
import sys

import numpy as np

# SNPE input order as the engine's binding log reports it: Mask, Spatial,
# Global. The input_list format is one line per sample, space-separated raw
# files in that same order.
INPUTS = [
    ("mask", 1 * 19 * 19),
    ("spatial", 1 * 19 * 19 * 22),
    ("global", 1 * 19 * 1),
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
    for name in ("qairt-quantizer", "qairt-quantizer.exe"):
        p = os.path.join(sdk, "bin", "x86_64-windows-msvc", name)
        if os.path.exists(p):
            return p
        p = os.path.join(sdk, "bin", name)
        if os.path.exists(p):
            return p
    raise SystemExit("qairt-quantizer not found under %s" % sdk)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dlc", required=True, help="float .dlc from qairt-converter")
    ap.add_argument("--out", required=True, help="output int8 .dlc")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workdir", default=None, help="calibration scratch dir")
    ap.add_argument("--sdk", default=os.environ.get("QAIRT_SDK", ""),
                    help="QAIRT SDK root (or set QAIRT_SDK)")
    ap.add_argument("--python", default=sys.executable,
                    help="python for the SDK tools (must be 3.8-3.10)")
    args = ap.parse_args()

    if not args.sdk:
        raise SystemExit("--sdk or QAIRT_SDK is required")
    workdir = args.workdir or os.path.join(os.path.dirname(os.path.abspath(args.out)),
                                           "quant_work")
    input_list = make_calibration(workdir, args.samples, args.seed)

    quantizer = find_quantizer(args.sdk)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(args.sdk, "lib", "python") + os.pathsep + \
        env.get("PYTHONPATH", "")
    env["PATH"] = os.path.join(args.sdk, "bin", "x86_64-windows-msvc") + \
        os.pathsep + env.get("PATH", "")

    cmd = [
        args.python, quantizer,
        "-i", os.path.abspath(args.dlc),
        "-o", os.path.abspath(args.out),
        "-l", input_list,
        # Mandatory: see the docstring. int8 I/O hits the option-66 skel
        # incompatibility; float I/O runs, with int8 everywhere else.
        "--preserve_io_datatype",
    ]
    print("+", " ".join(cmd))
    rc = subprocess.call(cmd, env=env)
    if rc != 0:
        raise SystemExit("qairt-quantizer failed with %d" % rc)
    print("wrote", args.out, "(%d bytes)" % os.path.getsize(args.out))
    print("next: push next to the engine's .bin.gz stub with the SAME stem,")
    print("      e.g. files/app/snpetest/<name>.dlc + <name>.bin.gz")


if __name__ == "__main__":
    main()
