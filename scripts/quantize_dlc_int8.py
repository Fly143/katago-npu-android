#!/usr/bin/env python3
"""
quantize_dlc_int8.py -- end-to-end int8 (.dlc) pipeline for KataGo models.

Steps (each one is a trap that cost hours; the order matters):

  1. snpe-onnx-to-dlc                    -> float32 dlc   (the quantizer crashes
                                                             on an fp16 dlc)
  2. snpe-dlc-quant --input_dlc f32.dlc --input_list calib.txt --output_dlc i8.dlc
       calib.txt: one line per sample, paths in the DLC's INPUT-TENSOR ORDER.
       For our export that is  mask spatial global  (confirm with
       `snpe-dlc-info`; getting it wrong fails with populateInputTensorFromFiles).
       Calibration data must be real positions: replay SGFs through the engine
       with KATAGO_DUMP_INPUTS=<dir> (see make_calib_gtp.py). Synthetic or
       opening-only sets leave the value/score heads with tens of percent error
       (winrate 33% -> 89%+).
  3. snpe-dlc-graph-prepare --htp_socs <sm8550,sm8850> --vtcm_override 8
         --set_output_layers <5 output layers> --output_dlc i8_htp.dlc
       WITHOUT this the HTP cache validation fails at runtime
       ("error 1700 Backend interface function pointer is NULL",
       "VTCM size of record does not match the target device") and SNPE
       silently falls back to the CPU runtime -- measured 18 v/s CPU vs
       113 v/s HTP on SM8550 (fp16 = 33 v/s), i.e. ~3.4x.
       --vtcm_override must match the device (SM8550: 8 MB).
  4. make_dlc_stub.py --onnx <model.onnx> --name <model> -> the 9-field sidecar.

Usage:
  python quantize_dlc_int8.py --onnx b11.onnx --name kata1-... \
      --calib-list calib.txt --outdir ./out --htp-socs sm8550,sm8850 \
      [--vtcm 8] [--py-snpe D:/venv310/Scripts/python.exe] [--sdk D:/qairt]
"""

import argparse
import os
import subprocess
import sys


def run(cmd, label):
    print("[%s] %s" % (label, " ".join(cmd[:6]) + (" ..." if len(cmd) > 6 else "")))
    p = subprocess.run(cmd, capture_output=True, text=True)
    tail = (p.stdout or "")[-1200:] + (p.stderr or "")[-1200:]
    if p.returncode != 0 and "SUCCESS" not in tail.upper() and "Success" not in tail:
        # snpe-dlc-graph-prepare returns a crash code after writing the dlc on
        # some hosts; the caller verifies the output file instead
        print(tail[-1200:], file=sys.stderr)
    return p.returncode, tail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--calib-list", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--sdk", default=r"D:\DS\tools\qairt\qairt\2.51.0.260929")
    ap.add_argument("--py-snpe", default=r"D:\DS\venv310\Scripts\python.exe")
    ap.add_argument("--htp-socs", default="sm8550,sm8850")
    ap.add_argument("--vtcm", type=int, default=8)
    ap.add_argument("--output-layers",
                    default="model.policy_head.linear_pass2,model.policy_head.conv2p,"
                            "model.value_head.linear_valuehead,"
                            "model.value_head.linear_miscvaluehead,"
                            "model.value_head.conv_ownership")
    ap.add_argument("--skip-f32", action="store_true")
    ap.add_argument("--skip-quant", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    bin_dir = os.path.join(args.sdk, "bin", "x86_64-windows-msvc")
    f32 = os.path.join(args.outdir, args.name + "_f32.dlc")
    i8 = os.path.join(args.outdir, args.name + "_i8.dlc")
    i8h = os.path.join(args.outdir, args.name + "_i8_htp.dlc")
    conv = os.path.join(bin_dir, "snpe-onnx-to-dlc")
    quant = os.path.join(bin_dir, "snpe-dlc-quant.exe")
    prepare = os.path.join(bin_dir, "snpe-dlc-graph-prepare.exe")

    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(args.sdk, "lib", "python")
    env["PATH"] = bin_dir + ";" + os.path.join(args.sdk, "lib", "x86_64-windows-msvc") + ";" + env.get("PATH", "")

    if not args.skip_f32 and not os.path.exists(f32):
        rc, tail = run([args.py_snpe, conv, "-i", args.onnx, "-o", f32,
                        "-d", "InputSpatial", "1,22,19,19",
                        "-d", "InputGlobal", "1,19,1,1",
                        "-d", "InputMask", "1,1,19,19"] +
                       sum([["--out_node", n] for n in
                            ("OutputPolicyPass", "OutputPolicy", "OutputValue",
                             "OutputScoreValue", "OutputOwnership")], []),
                       "f32-dlc")
        if not os.path.exists(f32):
            sys.exit("float32 dlc conversion failed")

    if not args.skip_quant and not os.path.exists(i8):
        run([quant, "--input_dlc", f32, "--input_list", args.calib_list,
             "--output_dlc", i8], "quant")
        if not os.path.exists(i8):
            sys.exit("int8 quantization failed")

    if not os.path.exists(i8h):
        run([prepare, "--input_dlc", i8, "--output_dlc", i8h,
             "--htp_socs", args.htp_socs, "--vtcm_override", str(args.vtcm),
             "--set_output_layers", args.output_layers], "htp-prepare")
        # the tool can crash after writing the file; trust the file
        if not os.path.exists(i8h):
            sys.exit("HTP offline cache preparation failed")

    print("done: %s" % i8h)
    print("pair it with a metadata stub: scripts/make_dlc_stub.py --onnx ... --name %s" % args.name)


if __name__ == "__main__":
    main()
