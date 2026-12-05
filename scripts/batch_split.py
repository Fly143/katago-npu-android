"""Batch-export split (trunk-only) tflite int8 models for the tflite family.

For each model:
  1. locate the pre-norm trunk tensor in the full ONNX (the input of
     trunk/norm/scale) -- NOT the maskless export, whose activations differ
  2. cut there with export_trunk_onnx.py
  3. flatten InputGlobal if needed
  4. int8-quantize with the mixed calibration set
  5. build the head-weight sidecar with make_stub.py from the official .bin.gz
  6. drop <name>_split.tflite + <name>_split.bin.gz into folder3
"""
import glob
import io
import os
import subprocess
import sys

import onnx

REPO = r"D:\DS\katago-npu-android"
SCRIPTS = os.path.join(REPO, "scripts")
QNN = r"D:\DS\_tmp\qnn"
CAL = r"D:\DS\_tmp\cal_mix"
F3 = r"D:\DS\go\newfolder\3"
PY = r"D:\DS\venv-quant\Scripts\python.exe"
PY310 = r"D:\DS\venv310\Scripts\python.exe"

JOBS = [
    # (name, full onnx, official weights)
    ("kata1-b10c128-s1141046784-d204142634",
     r"D:\DS\_tmp\bt\kata1-b10c128-s1141046784-d204142634_g2.onnx",
     r"D:\DS\go\newfolder\1\kata1-b10c128-s1141046784-d204142634.txt.gz"),
    ("kata1-b15c192-s1672170752-d466197061",
     r"D:\DS\_tmp\bt\kata1-b15c192-s1672170752-d466197061_g2.onnx",
     r"D:\DS\go\newfolder\1\kata1-b15c192-s1672170752-d466197061.txt.gz"),
    ("kata1-b40c256-s12860905472-d3197353276",
     r"D:\DS\_tmp\bt\kata1-b40c256-s12860905472-d3197353276_g2.onnx",
     r"D:\DS\go\newfolder\1\kata1-b40c256-s12860905472-d3197353276.bin.gz"),
    ("kata1-b60c320-s8974867712-d3726032357",
     r"D:\DS\_tmp\bt\kata1-b60c320-s8974867712-d3726032357_g2.onnx",
     r"D:\DS\go\newfolder\1\kata1-b60c320-s8974867712-d3726032357.bin.gz"),
]


def run(cmd, label):
    print("[%s] %s" % (label, " ".join(str(c) for c in cmd[:5])), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    tail = ((p.stdout or "") + (p.stderr or ""))
    print("    rc=%d %s" % (p.returncode, tail[-350:].replace("\n", " | ")), flush=True)
    return p.returncode


def find_prenorm_tensor(onnx_path):
    """Return the tensor feeding trunk/norm/scale (i.e. the pre-norm trunk)."""
    m = onnx.load(onnx_path, load_external_data=False)
    g = m.graph
    for n in g.node:
        if n.name.rstrip() == "trunk/norm/scale" or n.name.endswith("/norm/scale"):
            if n.input:
                print("    pre-norm tensor = %s (via node %s)" % (n.input[0], n.name),
                      flush=True)
                return n.input[0]
    # fallback: p1/g1/v1 common input, then walk back one more hop through
    # trunk/tip/mask -> trunk/actv -> trunk/norm/bias -> trunk/norm/scale
    heads = set()
    for n in g.node:
        if n.name in ("p1/intermediate_conv/w", "g1/w", "v1/w") and n.input:
            heads.add(n.input[0])
    if len(heads) != 1:
        raise RuntimeError("cannot identify trunk output: %r" % heads)
    tip = heads.pop()
    print("    head input (post-mask) = %s" % tip, flush=True)
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    # tip = trunk/tip/mask -> producer Mul, input[0] = trunk/actv
    cur = tip
    for _ in range(6):
        n = producer.get(cur)
        if n is None:
            break
        print("      %s %s -> %s" % (n.op_type, n.name, n.output[0]), flush=True)
        if n.name.startswith("trunk/norm/scale") and n.input:
            return n.input[0]
        cur = n.input[0] if n.input else None
        if cur is None:
            break
    raise RuntimeError("walk-back failed from %s" % tip)


def flatten(onnx_in, onnx_out):
    if os.path.exists(onnx_out):
        return onnx_out
    rc = run([PY310, os.path.join(SCRIPTS, "flatten_global_input.py"),
              "--in", onnx_in, "--out", onnx_out], "flatten")
    if os.path.exists(onnx_out):
        return onnx_out
    # InputGlobal already rank 2 -> script exits without writing
    import shutil
    shutil.copyfile(onnx_in, onnx_out)
    print("    copied (global already flat)", flush=True)
    return onnx_out


def main():
    os.makedirs(F3, exist_ok=True)
    for name, src, official in JOBS:
        print("=====", name, flush=True)
        if not os.path.exists(src):
            print("    MISSING onnx", src, flush=True)
            continue
        if not os.path.exists(official):
            print("    MISSING weights", official, flush=True)
            continue
        try:
            cut = find_prenorm_tensor(src)
        except Exception as e:
            print("    locate FAILED:", e, flush=True)
            continue
        slug = name.split("-")[1] if len(name.split("-")) > 1 else name
        trunk_onnx = os.path.join(QNN, slug + "_prenorm.onnx")
        rc = run([PY310, os.path.join(SCRIPTS, "export_trunk_onnx.py"),
                  "--onnx", src, "--trunk-output", cut, "--out", trunk_onnx], "cut")
        if not os.path.exists(trunk_onnx):
            print("    cut FAILED", flush=True)
            continue
        flat = flatten(trunk_onnx, trunk_onnx.replace(".onnx", "_g2.onnx"))
        exp = os.path.join(QNN, "exp_split_" + slug)
        run([PY, os.path.join(SCRIPTS, "quantize_tflite_int8.py"),
             "--onnx", flat, "--outdir", exp, "--cind-raw", "--qt", "per-channel",
             "--sp-npy", os.path.join(CAL, "sp_t.npy"),
             "--sp-mean", os.path.join(CAL, "sp_mean_t.npy"),
             "--sp-std", os.path.join(CAL, "sp_std_t.npy"),
             "--gl-npy", os.path.join(CAL, "gl_t.npy"),
             "--gl-mean", os.path.join(CAL, "gl_mean_t.npy"),
             "--gl-std", os.path.join(CAL, "gl_std_t.npy"),
             "--mk-npy", os.path.join(CAL, "mk_t.npy"),
             "--mk-mean", os.path.join(CAL, "mk_mean_t.npy"),
             "--mk-std", os.path.join(CAL, "mk_std_t.npy")], "quant")
        cands = [f for f in glob.glob(os.path.join(exp, "*_integer_quant.tflite"))
                 if "full" not in os.path.basename(f) and "int16" not in os.path.basename(f)]
        if not cands:
            print("    NO integer_quant output", flush=True)
            continue
        dst_t = os.path.join(F3, name + "_split.tflite")
        run([PY, os.path.join(SCRIPTS, "reorder_tflite_outputs.py"),
             "--in", cands[0], "--out", dst_t], "reorder")
        dst_s = os.path.join(F3, name + "_split.bin.gz")
        run([PY310, os.path.join(SCRIPTS, "make_stub.py"), official, dst_s], "stub")
        if os.path.exists(dst_t) and os.path.exists(dst_s):
            print("    DONE %s  tflite=%.1fMB stub=%dKB" %
                  (name, os.path.getsize(dst_t) / 1e6, os.path.getsize(dst_s) // 1024),
                  flush=True)
        else:
            print("    INCOMPLETE", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
