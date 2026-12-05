import os, subprocess, sys, shutil, glob

PY = r"D:\DS\venv-quant\Scripts\python.exe"
PY310 = r"D:\DS\venv310\Scripts\python.exe"
REPO = r"D:\DS\katago-npu-android"
SDK_SCRIPTS = os.path.join(REPO, "scripts")
CAL = r"D:\DS\_tmp\cal_mix"
F3 = r"D:\DS\go\newfolder\3"
QT = os.path.join(PY, )  # unused

def run(cmd, label):
    print("[%s] %s" % (label, " ".join(str(c) for c in cmd[:6])), flush=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + (p.stderr or ""))
    print("   rc=%d %s" % (p.returncode, tail[-400:].replace("\n", " | ")), flush=True)
    return p.returncode

def flatten(onnx_in, onnx_out):
    """flatten_global_input exits without writing when InputGlobal is already rank 2."""
    if os.path.exists(onnx_out):
        return True
    rc = run([PY310, os.path.join(SDK_SCRIPTS, "flatten_global_input.py"),
              "--in", onnx_in, "--out", onnx_out], "flatten")
    if os.path.exists(onnx_out):
        return True
    # already rank 2 -> just copy
    if rc != 0:
        shutil.copyfile(onnx_in, onnx_out)
        print("   copied (already flat)", flush=True)
        return True
    return False

def quantize(name, onnx, tag):
    exp = os.path.join(r"D:\DS\_tmp\qnn", "exp_%s_%s" % (tag, name))
    cmd = [PY, os.path.join(SDK_SCRIPTS, "quantize_tflite_int8.py"),
           "--onnx", onnx, "--outdir", exp, "--cind-raw", "--qt", "per-channel",
           "--sp-npy", os.path.join(CAL, "sp_t.npy"),
           "--sp-mean", os.path.join(CAL, "sp_mean_t.npy"),
           "--sp-std", os.path.join(CAL, "sp_std_t.npy"),
           "--gl-npy", os.path.join(CAL, "gl_t.npy"),
           "--gl-mean", os.path.join(CAL, "gl_mean_t.npy"),
           "--gl-std", os.path.join(CAL, "gl_std_t.npy"),
           "--mk-npy", os.path.join(CAL, "mk_t.npy"),
           "--mk-mean", os.path.join(CAL, "mk_mean_t.npy"),
           "--mk-std", os.path.join(CAL, "mk_std_t.npy")]
    run(cmd, "quant " + name)
    cands = [f for f in glob.glob(os.path.join(exp, "*_integer_quant.tflite"))
             if "full" not in os.path.basename(f) and "int16" not in os.path.basename(f)]
    if not cands:
        print("   NO INTEGER_QUANT for", name, flush=True)
        return None
    return cands[0]

def reorder(src, dst):
    run([PY, os.path.join(SDK_SCRIPTS, "reorder_tflite_outputs.py"), "--in", src, "--out", dst],
        "reorder " + os.path.basename(dst))
    return os.path.exists(dst)

def stub(name, dst):
    run([PY310, os.path.join(SDK_SCRIPTS, "make_snpe_stub.py"), "--name", name, "--out", dst],
        "stub " + name)

JOBS = [
    # (display name, onnx source, needs flatten?)
    ("kata1-b18c384nbt-s9996604416-d4316597426",
     r"D:\DS\_tmp\batch\kata1-b18c384nbt-s9996604416-d4316597426.onnx", True),
    ("kata1-b28c512nbt-s13255194368-d5935380940",
     r"D:\DS\_tmp\batch\kata1-b28c512nbt-s13255194368-d5935380940.onnx", True),
    ("kata1-b10c128-s1141046784-d204142634",
     r"D:\DS\_tmp\bt\kata1-b10c128-s1141046784-d204142634_g2.onnx", False),
    ("kata1-b15c192-s1672170752-d466197061",
     r"D:\DS\_tmp\bt\kata1-b15c192-s1672170752-d466197061_g2.onnx", False),
    ("kata1-b40c256-s12860905472-d3197353276",
     r"D:\DS\_tmp\bt\kata1-b40c256-s12860905472-d3197353276_g2.onnx", False),
    ("kata1-b60c320-s8974867712-d3726032357",
     r"D:\DS\_tmp\bt\kata1-b60c320-s8974867712-d3726032357_g2.onnx", False),
]

os.makedirs(F3, exist_ok=True)
for name, src, needs_flat in JOBS:
    print("=====", name, flush=True)
    if not os.path.exists(src):
        print("   MISSING ONNX:", src, flush=True)
        continue
    onnx = src
    if needs_flat:
        flat = os.path.join(r"D:\DS\_tmp\qnn", name.split("-")[0] + "_g2.onnx")
        if flatten(src, flat):
            onnx = flat
    q = quantize(name, onnx, "mix")
    if not q:
        continue
    dst = os.path.join(F3, name + "_i8m.tflite")
    if reorder(q, dst):
        stub(name, os.path.join(F3, name + "_i8m.bin.gz"))
        print("   DONE", name, os.path.getsize(dst) // (1024 * 1024), "MB", flush=True)
print("ALL DONE", flush=True)
