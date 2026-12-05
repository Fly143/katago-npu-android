"""Batch: KataGo weights -> float32 dlc -> own-calibration int8 dlc.

Per model:
  1. dumponnx (build-onnx katago.exe, ONNX backend build)
  2. qairt-converter -> float32 dlc (input shapes declared explicitly: the ONNX
     exports keep a symbolic batch dim)
  3. push to device and play a short self-play game with KATAGO_DUMP_INPUTS, so
     the calibration data comes from THAT model and nothing else
  4. snpe-dlc-quant with plain min-max calibration. Measured on b18 against a
     float32 reference on an empty board: min-max KL 0.337, entropy 0.581,
     percentile 0.562, enhanced 2.068 -- enhanced drifts the opening policy to
     tengen, and a 27-sample set collapses a layer to a constant, so the sample
     count is enforced with a floor.
  5. float32 + int8 dlc land in OutDir.

usage:
  python batch_dlc.py --src "..\\2" --out "..\\3" [--only name1 name2] [--moves 4]
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time

REPO = r"D:\DS\katago-npu-android"
KATAGO = os.path.join(REPO, "build-onnx", "katago.exe")
SDK = r"D:\DS\tools\qairt\qairt\2.51.0.260929"
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")
PY = r"D:\DS\venv310\Scripts\python.exe"
ADB = r"D:\DS\tools\platform-tools\adb.exe"
QT = os.path.join(BIN, "snpe-dlc-quant.exe")
CONV = os.path.join(BIN, "qairt-converter")
INFO = os.path.join(BIN, "qairt-dlc-info")

ENV = dict(os.environ)
ENV["PYTHONPATH"] = os.path.join(SDK, "lib", "python")
ENV["QNN_SDK_ROOT"] = SDK
ENV["PYTHONIOENCODING"] = "utf-8"
ENV["PATH"] = r"D:\DS\tools\platform-tools;" + ENV.get("PATH", "")

OUTPUTS = ["OutputPolicyPass", "OutputPolicy", "OutputValue", "OutputScoreValue", "OutputOwnership"]
MIN_DUMPS = 40


def say(log_path, msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=ENV, **kw)


def board_of(name):
    return 9 if "9x9" in name else 19


def adb(args):
    return run([ADB] + args).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=r"D:\DS\_tmp\batch")
    ap.add_argument("--moves", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()

    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    log = os.path.join(a.work, "batch.log")

    models = sorted(f for f in glob.glob(os.path.join(a.src, "*"))
                    if re.search(r"\.(bin|txt)\.gz$", f))
    if a.only:
        models = [m for m in models if any(o in os.path.basename(m) for o in a.only)]
    say(log, "batch start: %d model(s)" % len(models))

    for path in models:
        name = os.path.basename(path)
        base = re.sub(r"\.(bin|txt)\.gz$", "", name)
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", base)
        board = board_of(base)
        say(log, "==== %s (board %d) ====" % (base, board))

        onnx = os.path.join(a.work, safe + ".onnx")
        f32 = os.path.join(a.work, safe + "_f32.dlc")
        i8 = os.path.join(a.out, safe + "_int8.dlc")

        # 1. weights -> onnx
        if not os.path.exists(onnx):
            say(log, " dumponnx")
            r = run([KATAGO, "dumponnx", "-model", path, "-out", onnx,
                     "-nn-x-len", str(board), "-nn-y-len", str(board), "-skip-scale8"])
            tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-1:]
            say(log, "  " + (tail[0] if tail else "(no output)"))
        if not os.path.exists(onnx):
            say(log, "  FAILED dumponnx")
            continue

        # 2. onnx -> float32 dlc
        if not os.path.exists(f32):
            say(log, " qairt-converter")
            r = run([PY, CONV, "-i", onnx, "-o", f32,
                     "--source_model_input_shape", "InputSpatial", "1,22,%d,%d" % (board, board),
                     "--source_model_input_shape", "InputGlobal", "1,19,1,1",
                     "--source_model_input_shape", "InputMask", "1,1,%d,%d" % (board, board)])
            hit = [l for l in (r.stdout + r.stderr).splitlines()
                   if "CONVERSION_SUCCESS" in l or "ERROR" in l]
            say(log, "  " + (hit[0].strip() if hit else "(no status line)"))
        if not os.path.exists(f32):
            say(log, "  FAILED convert")
            continue

        # 3. stub with this dlc's own output node names
        r = run([PY, INFO, "--input_dlc", f32])
        info_txt = r.stdout + r.stderr
        nodes = []
        for t in OUTPUTS:
            for line in info_txt.splitlines():
                if re.match(r"^\|\s*\d+\s*\|", line) and t in line:
                    cols = line.split("|")
                    if len(cols) >= 7:
                        nodes.append(cols[2].strip())
                    break
        if len(nodes) < 5:
            say(log, "  FAILED output nodes: got %d" % len(nodes))
            continue
        stub = os.path.join(a.work, safe + ".bin.gz")
        run([PY, os.path.join(REPO, "scripts", "make_snpe_stub.py"),
             "--name", base, "--version", "40017", "--in-channels", "22",
             "--spatial", str(board), "--value-channels", "3", "--score-channels", "6",
             "--policy-channels", "2", "--ownership-channels", "1",
             "--output-layers", ",".join(nodes), "--out", stub])
        say(log, "  nodes: " + ",".join(nodes))

        # 4. own-model calibration dumps
        tar = os.path.join(r"D:\DS\_tmp", "cal_%s.tar" % safe)
        if not os.path.exists(tar):
            say(log, " push + self-play dump")
            adb(["push", f32, "/data/local/tmp/%s_f32.dlc" % safe])
            adb(["push", stub, "/data/local/tmp/%s_stub.bin.gz" % safe])
            adb(["push", r"D:\DS\_tmp\cal_dump.sh", "/data/local/tmp/cal_dump.sh"])
            r = run([ADB, "shell", "su", "-c",
                     "sh /data/local/tmp/cal_dump.sh %s /data/local/tmp/%s_f32.dlc "
                     "/data/local/tmp/%s_stub.bin.gz %d %d" % (safe, safe, safe, a.moves, board)])
            say(log, "  " + (r.stdout + r.stderr).strip().replace("\n", " | ")[:200])
            adb(["pull", "/data/local/tmp/cal_%s.tar" % safe, tar])
        if not os.path.exists(tar):
            say(log, "  FAILED dump")
            continue

        caldir = os.path.join(a.work, "cal_" + safe)
        dumpdir = os.path.join(caldir, "dump")
        # always re-extract: the tar may have been regenerated with more moves,
        # and a stale dump dir silently poisons the sample count
        if os.path.isdir(caldir):
            shutil.rmtree(caldir)
        os.makedirs(caldir, exist_ok=True)
        with tarfile.open(tar) as tf:
            tf.extractall(caldir)
        ndump = len(glob.glob(os.path.join(dumpdir, "spatial_*.raw")))
        say(log, "  dumps: %d" % ndump)
        if ndump < MIN_DUMPS:
            say(log, "  TOO FEW dumps (<%d): calibration would collapse a layer; skipping" % MIN_DUMPS)
            continue

        calout = os.path.join(a.work, "calout_" + safe)
        r = run([PY, os.path.join(REPO, "scripts", "make_calibration.py"),
                 "--dump", dumpdir, "--out", calout, "--holdout", "20",
                 "--order", "spatial,global,mask"])
        for l in (r.stdout + r.stderr).splitlines():
            if "calibration samples" in l:
                say(log, "  " + l.strip())

        # 5. quantise (plain min-max)
        say(log, " quantise (min-max)")
        run([QT, "--input_dlc=" + f32, "--output_dlc=" + i8,
             "--input_list=" + os.path.join(calout, "input_list.txt")])
        if not os.path.exists(i8):
            say(log, "  FAILED quantise")
            continue
        say(log, "  -> %.1f MB" % (os.path.getsize(i8) / 1e6))
        shutil.copy2(f32, os.path.join(a.out, safe + "_f32.dlc"))
        say(log, " done " + base)

    say(log, "batch finished")


if __name__ == "__main__":
    sys.exit(main())
