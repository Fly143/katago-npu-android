"""Batch DLC pipeline v2: fp16 + int8(+fill362) per model, with stubs.

Per model:
 1. dumponnx (NHWC trunk, fused-QKV path) at board 19 (or 9)
 2. snpe-onnx-to-dlc  -> f32 base (needed by the quantizer)
 3. snpe-onnx-to-dlc  -> fp16 deliverable (float_bitwidth16 + ir_optimizer_disable)
 4. dlc-info -> input order + output node names
 5. make stub (.bin.gz) carrying the model name + the 5 output NODES
 6. device self-play dump with THIS model (KATAGO_DUMP_INPUTS)
 7. make_calibration --global-fill 362 (each model uses only its own dumps)
 8. snpe-dlc-quant -> int8
 9. verify tensor types, then copy <name>_f16.dlc/_int8.dlc + matching stubs to OutDir
"""
import argparse
import gzip
import json
import os
import re
import shutil
import subprocess
import sys

ADB = r"D:\DS\tools\platform-tools\adb.exe"
PY = r"D:\DS\venv310\Scripts\python.exe"
PYQ = r"D:\DS\venv38\Scripts\python.exe"          # 3.8 for QAIRT2.39 tools (unused here)
REPO = r"D:\DS\katago-npu-android"
DUMPONNX = os.path.join(REPO, "build-onnx-big", "katago.exe")
SDK = r"D:\DS\tools\qairt\qairt\2.51.0.260929"
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")
ONNX2DLC = os.path.join(BIN, "snpe-onnx-to-dlc")
QUANT = os.path.join(BIN, "snpe-dlc-quant.exe")
INFO = os.path.join(BIN, "qairt-dlc-info")

OUT5 = ["OutputPolicyPass", "OutputPolicy", "OutputValue", "OutputScoreValue", "OutputOwnership"]


def run(cmd, cwd=None, timeout=7200):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.join(SDK, "lib", "python")
    env["PATH"] = BIN + ";" + env.get("PATH", "")
    env["QNN_SDK_ROOT"] = SDK
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", cwd=cwd, env=env, timeout=timeout)


def adb(args, timeout=3600):
    return subprocess.run([ADB] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def say(log, msg):
    print(msg, flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def parse_info(path):
    """Return (input_order, output_nodes, types, input_encodings)."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    inputs, out_nodes, enc = [], {}, {}
    # input table
    m = re.search(r"Input Name[\s\S]{0,4000}", txt)
    if m:
        for line in m.group(0).split("\n"):
            if line.strip().startswith("|"):
                c = [x.strip() for x in line.split("|")]
                if len(c) > 3 and c[1] and "Dimensions" not in c[1] and "Output" not in c[1]:
                    inputs.append(c[1])
                    em = re.search(r"min (-?[\d.]+), max (-?[\d.]+), scale ([\d.]+)", c[3])
                    if em:
                        enc[c[1]] = tuple(float(x) for x in em.groups())
    # layer table: find the node whose operand column names each output tensor
    for line in txt.split("\n"):
        if not re.match(r"\|\s*\d+\s*\|", line):
            continue
        c = [x.strip() for x in line.split("|")]
        if len(c) < 6:
            continue
        node = c[2]
        for col in c[3:7]:
            t = col.split(" (")[0].strip()
            if t in OUT5 and t not in out_nodes:
                out_nodes[t] = node
    types = dict((k, v) for k, v in re.findall(r"data type:\s*([A-Za-z_0-9]+)", txt) for _ in [0]) if False else {}
    import collections
    types = collections.Counter(re.findall(r"data type:\s*([A-Za-z_0-9]+)", txt))
    return inputs, out_nodes, types, enc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", required=True)
    ap.add_argument("--src", default=r"D:\DS\go\新建文件夹\2")
    ap.add_argument("--out", default=r"D:\DS\go\新建文件夹\3")
    ap.add_argument("--work", default=r"D:\DS\_tmp\batch2")
    ap.add_argument("--moves", type=int, default=60)
    ap.add_argument("--board", type=int, default=19)
    ap.add_argument("--limit", type=int, default=96, help="max calibration samples (min-max optimal ~88-96)")
    ap.add_argument("--skip-dump", action="store_true")
    a = ap.parse_args()
    log = os.path.join(a.work, "batch2.log")
    os.makedirs(a.work, exist_ok=True)
    os.makedirs(a.out, exist_ok=True)
    say(log, "=== batch2 start ===")

    for base in a.models:
        src = os.path.join(a.src, base)
        if not os.path.exists(src):
            say(log, "[%s] MISSING %s" % (base, src))
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", base)
        stem = base[:-7] if base.endswith(".bin.gz") else base
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)
        wd = os.path.join(a.work, safe)
        os.makedirs(wd, exist_ok=True)
        say(log, "\n[%s] ---- start ----" % base)
        onnx = os.path.join(wd, safe + ".onnx")
        f32 = os.path.join(wd, safe + "_f32.dlc")
        f16 = os.path.join(wd, safe + "_f16.dlc")
        i8 = os.path.join(wd, safe + "_int8.dlc")
        stub = os.path.join(wd, stem + ".bin.gz")

        # 1. onnx
        if not os.path.exists(onnx):
            r = run([DUMPONNX, "dumponnx", "-model", src, "-out", onnx,
                     "-nn-x-len", str(a.board), "-nn-y-len", str(a.board), "-skip-scale8"])
            tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-2:]
            say(log, "[%s] onnx: %s" % (base, "ok" if os.path.exists(onnx) else "FAIL " + " | ".join(tail)))
        if not os.path.exists(onnx):
            continue
        ch = 22
        gdim = 19
        maskspatial = a.board
        try:
            import onnx as onnxlib
            m = onnxlib.load(onnx, load_external_data=False)
            for i in m.graph.input:
                d = [x.dim_value for x in i.type.tensor_type.shape.dim]
                if i.name == "InputSpatial" and len(d) == 4:
                    # NHWC -> channels last; NCHW -> channels is d[1]
                    ch = d[3] if d[3] != a.board else d[1]
                elif i.name == "InputGlobal":
                    gdim = max(d) if d else 19
                elif i.name == "InputMask" and len(d) == 4:
                    cand = [x for x in d if x not in (1,) and x != 0]
                    if cand:
                        maskspatial = max(cand)
            names = [i.name for i in m.graph.input]
            say(log, "[%s] onnx inputs=%s channels=%d global=%d mask=%d" % (
                base, names, ch, gdim, maskspatial))
        except Exception as e:
            say(log, "[%s] onnx introspect failed: %s" % (base, e))

        # 2/3. conversions
        dim_args = ["-d", "InputSpatial", "1,%d,%d,%d" % (ch, a.board, a.board),
                    "-d", "InputGlobal", "1,%d,1,1" % gdim,
                    "-d", "InputMask", "1,1,%d,%d" % (maskspatial, maskspatial)]
        out_args = []
        for o in OUT5:
            out_args += ["--out_node", o]
        if not os.path.exists(f32):
            r = run([PY, ONNX2DLC, "--input_network", onnx, "-o", f32] + dim_args + out_args)
            say(log, "[%s] f32: %s" % (base, "ok" if os.path.exists(f32) else "FAIL"))
        if not os.path.exists(f16):
            r = run([PY, ONNX2DLC, "--input_network", onnx, "-o", f16] + dim_args + out_args +
                    ["--float_bitwidth", "16", "--optimization_pass_mode", "ir_optimizer_disable"])
            say(log, "[%s] f16: %s" % (base, "ok" if os.path.exists(f16) else "FAIL " +
                                       " ".join((r.stdout + r.stderr).splitlines()[-3:])))
        if not os.path.exists(f32):
            continue

        # 4. info
        ipath = os.path.join(wd, "info_f32.txt")
        r = run([PY, INFO, "--input_dlc", f32])
        open(ipath, "w", encoding="utf-8").write(r.stdout + r.stderr)
        inputs, out_nodes, types, enc = parse_info(ipath)
        say(log, "[%s] inputs=%s" % (base, inputs))
        say(log, "[%s] output nodes=%d %s" % (base, len(out_nodes), sorted(out_nodes.items())[:2]))
        if len(out_nodes) != 5:
            say(log, "[%s] WARN: only %d of 5 output nodes found" % (base, len(out_nodes)))
        TOKENS = {"InputMask": "mask", "InputSpatial": "spatial", "InputGlobal": "global"}
        order = ",".join([TOKENS.get(x, x) for x in inputs]) if inputs else "mask,spatial,global"

        # 5. stub
        nodes = [out_nodes[o] for o in OUT5 if o in out_nodes]
        r = run([PY, os.path.join(REPO, "scripts", "make_snpe_stub.py"),
                 "--name", stem, "--version", "40017", "--in-channels", str(ch),
                 "--spatial", str(a.board), "--output-layers", ",".join(nodes),
                 "--out", stub])
        say(log, "[%s] stub: %s" % (base, "ok" if os.path.exists(stub) else "FAIL " + r.stderr[-200:]))
        if not os.path.exists(stub):
            continue

        # 6. device dump
        caldir = os.path.join(wd, "cal")
        need_dump = not (a.skip_dump or os.path.isdir(os.path.join(wd, "dump", "dump")))
        if need_dump:
            lbl = safe[:18]
            adb(["push", f32, "/data/local/tmp/%s.dlc" % safe])
            adb(["push", stub, "/data/local/tmp/%s.bin.gz" % safe])
            d = abx = adb(["shell", "su", "-c",
                           "sh /data/local/tmp/cal_dump.sh %s /data/local/tmp/%s.dlc /data/local/tmp/%s.bin.gz %d %d"
                           % (lbl, safe, safe, a.moves, a.board)])
            say(log, "[%s] dump: %s" % (base, " | ".join((d.stdout or "").strip().splitlines()[-2:])))
            tarp = os.path.join(wd, "cal.tar")
            adb(["pull", "/data/local/tmp/cal_%s.tar" % lbl, tarp])
            if os.path.exists(tarp):
                dd = os.path.join(wd, "dump")
                shutil.rmtree(dd, ignore_errors=True)
                os.makedirs(dd, exist_ok=True)
                subprocess.run(["tar", "-xf", tarp, "-C", dd], capture_output=True)
        dumpdir = None
        for root, dirs, files in os.walk(os.path.join(wd, "dump")):
            if any(f.startswith("spatial_") for f in files):
                dumpdir = root
                break
        if dumpdir is None:
            say(log, "[%s] NO DUMPS found, skipping quantization" % base)
            continue

        # 7. calibration
        shutil.rmtree(caldir, ignore_errors=True)
        r = run([PY, os.path.join(REPO, "scripts", "make_calibration.py"),
                 "--dump", dumpdir, "--out", caldir, "--order", order, "--spatial", str(a.board),
                 "--limit", str(a.limit), "--global-fill", "362"])
        say(log, "[%s] calib: %s" % (base, " | ".join(
            [l.strip() for l in (r.stdout + r.stderr).splitlines() if "samples" in l or "input_list" in l][:2])))
        if r.returncode != 0:
            say(log, "[%s] calib FAILED: %s" % (base, (r.stderr or r.stdout)[-300:]))

        # 8. quantize
        il = os.path.join(caldir, "input_list.txt")
        r = run([QUANT, "--input_dlc=" + f32, "--output_dlc=" + i8, "--input_list=" + il])
        ok = os.path.exists(i8)
        say(log, "[%s] int8: %s (%.1f MB)" % (base, "ok" if ok else "FAIL",
                                              os.path.getsize(i8) / 1e6 if ok else 0))
        if not ok:
            say(log, "[%s] quant err: %s" % (base, (r.stderr or r.stdout)[-400:]))
            continue

        # 9. verify types + copy
        for tag, path in (("f16", f16), ("int8", i8)):
            ip = os.path.join(wd, "info_%s.txt" % tag)
            rr = run([PY, INFO, "--input_dlc", path])
            open(ip, "w", encoding="utf-8").write(rr.stdout + rr.stderr)
            _, _, tt, ee = parse_info(ip)
            g = ee.get("InputGlobal")
            say(log, "[%s] %s types=%s" % (base, tag, dict(tt)))
            if g:
                say(log, "[%s] %s InputGlobal min=%.4f max=%.4f -> komi +-%.0f (res %.3f 目)" % (
                    base, tag, g[0], g[1], max(abs(g[0]), abs(g[1])) * 20, g[2] * 20))
            for suf in (tag,):
                shutil.copy2(path, os.path.join(a.out, stem + "_" + suf + ".dlc"))
                shutil.copy2(stub, os.path.join(a.out, stem + "_" + suf + ".bin.gz"))
        say(log, "[%s] ---- done ----" % base)

    say(log, "=== batch2 finished ===")


if __name__ == "__main__":
    sys.exit(main())
