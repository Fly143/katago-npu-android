#!/usr/bin/env python3
"""Quantize a float32 KataGo .tflite to int8, producing a device-readable file.

    python scripts/quantize_tflite.py in_f32.tflite out_int8.tflite [--rep-dir DIR]

Steps, each of which exists because skipping it produced a specific failure:

  1. SignatureDef    calibrate() locates the subgraph by signature key. Models
                     converted with onnx2tf -osd often have none (that flag is
                     inert in this version), so one is written here if missing.
  2. Recipe          the default policy matches exact config combinations and
                     rejects ours; skip_checks=True is the documented escape.
  3. XNNPack off     the calibrators hardcode use_xnnpack=True, and XNNPack
                     cannot prepare a graph with a dynamic batch dimension.
  4. Inline buffers  aeq stores large weights OUTSIDE the flatbuffer
                     (Buffer field1=offset, field2=size), but the device's
                     TFLite 2.16.1 has the older schema and only reads
                     field0=data -- it finds nothing and every conv fails with
                     "Input tensor N lacks data". The bytes are moved back
                     inline and the vtable is re-parsed to prove it.

Without step 4 the model runs fine on a PC (newer ai_edge_litert reads both
layouts) and fails only on the phone, which is why it is easy to miss.
"""
import argparse
import os
import pathlib
import struct
import sys

import numpy as np


# ---------------------------------------------------------------- step 1: signature

def ensure_signature(path, out_path):
    """Write a SignatureDef if the model has none; returns (path, key, inputs)."""
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    from ai_edge_litert.schema_py_generated import SignatureDefT, TensorMapT

    model = tfl_flatbuffer_utils.read_model(path)
    if model.signatureDefs:
        sl = _sig_list(path)
        key = next(iter(sl))
        print("signature: present (%s -> %s)" % (key, sl[key]["inputs"]))
        return path, key, sl[key]["inputs"]

    sg = model.subgraphs[0]
    ts = sg.tensors

    def tname(i):
        n = ts[i].name
        return n.decode() if isinstance(n, bytes) else n

    inputs = [TensorMapT(name=tname(i), tensorIndex=int(i)) for i in sg.inputs]
    outputs = [TensorMapT(name=tname(i), tensorIndex=int(i)) for i in sg.outputs]
    print("signature: absent, writing one for %d input(s), %d output(s)"
          % (len(inputs), len(outputs)))
    model.signatureDefs = [SignatureDefT(
        signatureKey="serving_default", subgraphIndex=0,
        inputs=inputs, outputs=outputs)]
    tfl_flatbuffer_utils.write_model(model, out_path)
    sl = _sig_list(out_path)
    key = next(iter(sl))
    return out_path, key, sl[key]["inputs"]


def _sig_list(path):
    from ai_edge_litert.interpreter import Interpreter
    return Interpreter(model_path=path).get_signature_list()


# ---------------------------------------------------------------- step 2: recipe

def build_recipe(quantizer):
    from ai_edge_quantizer.algorithm_manager import AlgorithmName
    from ai_edge_quantizer.qtyping import (
        ComputePrecision, OpQuantizationConfig, QuantGranularity, TensorDataType,
    )
    mgr = quantizer._recipe_manager
    op_config = OpQuantizationConfig.from_dict({
        "compute_precision": ComputePrecision.INTEGER,
        "weight_tensor_config": {
            "num_bits": 8, "granularity": QuantGranularity.CHANNELWISE,
            "dtype": TensorDataType.INT, "symmetric": True,
            "algorithm_key": AlgorithmName.MIN_MAX_UNIFORM_QUANT.value},
        "activation_tensor_config": {
            "num_bits": 8, "granularity": QuantGranularity.CHANNELWISE,
            "dtype": TensorDataType.INT,
            # ASYMMETRIC activations (zeroPoint != 0). The default symmetric
            # choice gives every conv input/output zp=0, which for ReLU'd
            # (non-negative) data wastes half the int8 range -- coarser scale
            # (accuracy) and a different HTP kernel path than the reference
            # model, whose conv inputs all sit at zp=-128. Weights stay
            # symmetric, which is the TFLite convention for both.
            "symmetric": False,
            "algorithm_key": AlgorithmName.MIN_MAX_UNIFORM_QUANT.value},
        # The default policy only allows an exact list of config combinations;
        # ours matches none of them. Without this the very first
        # add_quantization_config raises "was not found in the policy".
        "skip_checks": True,
    })
    # Cover every op the graph uses, not just the convs. Quantising CONV_2D
    # alone leaves ADD/MUL/CONCAT in float32 with a Q/DQ pair at every
    # boundary (~95 extra nodes on the 20b trunk) and only bought 16%
    # (2.64ms -> 2.23ms); the reference model is int8 end to end.
    # skip_checks lets ops outside the default policy list through.
    #
    # SQRT/DIV/SUM/MEAN stay float on purpose: TFLite's SQRT kernel has no
    # int8 path ("Node number 2 (SQRT) failed to prepare"), and these are the
    # few scalar reductions the reference model computes outside the graph
    # anyway. Leaving them float costs a handful of Q/DQ pairs, not 200.
    for op in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED",
               "ADD", "MUL", "SUB", "RELU", "CONCATENATION", "RESHAPE",
               "TRANSPOSE", "PAD", "AVERAGE_POOL_2D", "MAX_POOL_2D",
               "INPUT", "OUTPUT"):
        try:
            mgr.add_quantization_config(
                regex=".*", operation_name=op, op_config=op_config,
                algorithm_key=AlgorithmName.MIN_MAX_UNIFORM_QUANT.value)
        except Exception as e:
            # Not every op is quantisable by aeq; skipping one is fine as long
            # as the heavy hitters (ADD/MUL/CONCAT) go through.
            print("  skip %-20s %s" % (op, str(e).splitlines()[-1][:90]))


# ---------------------------------------------------------------- step 3: calibration data

def representative_dataset(rep_dir, arg_names, n_samples):
    """Yield one dict of {input_name: array} per calibration sample.

    If rep_dir is given, .npy files named after the inputs are used verbatim
    (best: real positions, with KataGo's channel 0 being the board mask).
    Otherwise bounded synthetic data in [-1, 1] is generated -- fine for
    min/max range collection, which is all static-range quantisation needs.
    """
    if rep_dir:
        arrays = {}
        for n in arg_names:
            # allow loose matching: signature names may be tensor names
            cand = [f for f in os.listdir(rep_dir)
                    if f.endswith(".npy") and os.path.splitext(f)[0].lower() in n.lower()]
            if not cand:
                raise SystemExit("no .npy matching input %r in %s" % (n, rep_dir))
            arrays[n] = np.load(os.path.join(rep_dir, cand[0]))
        n = min(len(v) for v in arrays.values())
        for i in range(n):
            yield {k: v[i:i + 1] for k, v in arrays.items()}
        return

    rng = np.random.default_rng(20261124)
    for _ in range(n_samples):
        # KataGo-consistent sample. Pure uniform noise is NOT equivalent: the
        # trunk normalises by the mask sum, so an inconsistent mask yields
        # activation ranges that make TFLite's requantisation multiplier
        # overflow at Prepare time ("no_integer_overflow_from_quantization").
        mask = np.ones((BOARD, BOARD), dtype=np.float32)
        for _ in range(int(rng.integers(0, 10))):
            mask[int(rng.integers(0, BOARD)), int(rng.integers(0, BOARD))] = 0.0
        cnt = float(mask.sum())
        sample = {}
        for n in arg_names:
            shape = INPUT_SHAPES.get(n)
            if shape is None:
                raise SystemExit("no shape collected for input %r" % n)
            ln = n.lower()
            if "sqrt" in ln:
                v = np.sqrt(cnt)
            elif "inv" in ln:
                v = 1.0 / cnt
            elif "mask" in ln and len(shape) >= 3:
                a = np.zeros(shape, dtype=np.float32)
                a[..., 0] = mask
                sample[n] = a[None, ...]
                continue
            elif "spatial" in ln or "reshape" in ln:
                a = np.zeros(shape, dtype=np.float32)
                a[..., 0] = mask          # channel 0 IS the board mask
                for c in range(1, a.shape[-1]):
                    a[..., c] = rng.uniform(-1.0, 1.0, size=mask.shape)
                sample[n] = a[None, ...]
                continue
            else:
                # global / gEmbed: bounded, similar magnitude to ginputw output
                v = None
            if v is None:
                sample[n] = rng.uniform(-1.0, 1.0, size=(1,) + shape).astype(np.float32)
            else:
                sample[n] = np.array([[v]], dtype=np.float32).reshape((1,) + shape)
        yield sample


INPUT_SHAPES = {}
BOARD = 19  # KataGo boards are 19x19; used to synthesise a consistent mask


def collect_shapes(path, arg_names):
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    model = tfl_flatbuffer_utils.read_model(path)
    sg = model.subgraphs[0]
    ts = sg.tensors
    for i in sg.inputs:
        t = ts[i]
        n = t.name.decode() if isinstance(t.name, bytes) else t.name
        for a in arg_names:
            if a == n or a in n:
                INPUT_SHAPES[a] = tuple(int(d) for d in (t.shape or [1]))[1:]  # drop batch


# ---------------------------------------------------------------- step 5: inline buffers

def inline_external_buffers(path, out_path):
    """Move Buffer.offset/size data back into Buffer.data (field 0).

    aeq's schema is field0=data, field1=offset(u64), field2=size(u64) and it
    stores big weights out of line. The device's TFLite 2.16.1 schema is
    field0=data, field1=size(u32) -- it never looks at offset/size, so the
    weights appear absent.
    """
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    # Must close before os.replace below: an unclosed read handle keeps the
    # destination locked on Windows (WinError 5).
    with open(path, "rb") as f:
        raw = f.read()
    model = tfl_flatbuffer_utils.read_model(path)
    moved = 0
    for b in model.buffers:
        has = b.data is not None and len(b.data) > 0
        off = int(getattr(b, "offset", 0) or 0)
        sz = int(getattr(b, "size", 0) or 0)
        if not has and off and sz:
            if off + sz > len(raw):
                raise SystemExit("buffer out of range: off=%d size=%d file=%d"
                                 % (off, sz, len(raw)))
            b.data = raw[off:off + sz]
            moved += 1
        b.offset = 0
        b.size = 0
    # write_model cannot overwrite the file it is given (mmap on the existing
    # length fails with EINVAL on Windows), so stage through a temp path.
    tmp = out_path + ".tmp"
    tfl_flatbuffer_utils.write_model(model, tmp)
    os.replace(tmp, out_path)
    print("inline buffers: moved %d, wrote %s (%d bytes)"
          % (moved, out_path, os.path.getsize(out_path)))
    return moved


def verify_inline(path, n_show=3):
    """Raw-parse buffer vtables; data must sit at field 0 or the device fails."""
    with open(path, "rb") as f:
        data = f.read()

    def vt(pos):
        o = struct.unpack_from("<i", data, pos)[0]
        vp = pos - o
        n = (struct.unpack_from("<H", data, vp)[0] - 4) // 2
        return [struct.unpack_from("<H", data, vp + 4 + 2 * k)[0] for k in range(n)]

    def uoff(pos):
        return pos + struct.unpack_from("<I", data, pos)[0]

    root = struct.unpack_from("<I", data, 0)[0]
    ms = vt(root)
    arr = uoff(root + ms[4])              # Model.buffers is field 4
    cnt = struct.unpack_from("<I", data, arr)[0]
    bad = shown = 0
    for i in range(1, cnt):
        tgt = uoff(arr + 4 + i * 4)
        s = vt(tgt)
        if s and s[0]:
            vec = uoff(tgt + s[0])
            n = struct.unpack_from("<I", data, vec)[0]
            if n > 100000 and shown < n_show:
                print("  verify buffer[%d]: field0 data_len=%d  slots=%s" % (i, n, s))
                shown += 1
        else:
            bad += 1
            print("  verify buffer[%d]: data ABSENT slots=%s  <-- device will fail"
                  % (i, s))
    if bad:
        raise SystemExit("%d buffer(s) still store data outside the flatbuffer" % bad)
    print("verify: all %d buffers carry data at field 0" % (cnt - 1))


# ---------------------------------------------------------------- step 6: strip no-ops

def strip_identity_quantize(path, out_path):
    """Remove int8->int8 QUANTIZE ops whose scale and zero_point match.

    aeq leaves 93 of these on the 20b trunk. They convert int8 to int8 with
    identical parameters, i.e. they compute nothing, but every one of them is a
    real node the delegate has to schedule: 274 nodes against the reference
    model's 191, which is the whole remaining invoke gap (1.41ms vs 0.88ms at
    ~5us per node). Verified: all 93 have identical in/out scale and zp.
    """
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils
    model = tfl_flatbuffer_utils.read_model(path)
    sg = model.subgraphs[0]
    ts = sg.tensors

    def code_of(oc):
        return max(int(oc.deprecatedBuiltinCode), int(oc.builtinCode))

    rewire = {}
    doomed = []
    for i, op in enumerate(sg.operators):
        if code_of(model.operatorCodes[op.opcodeIndex]) != 114:
            continue
        if len(op.inputs) != 1 or len(op.outputs) != 1:
            continue
        ti, to = ts[op.inputs[0]], ts[op.outputs[0]]
        if ti.type != 9 or to.type != 9:
            continue
        if op.outputs[0] in sg.outputs:
            continue  # would change the graph's output tensor
        qi, qo = ti.quantization, to.quantization
        if (qi is None or qo is None or not len(qi.scale) or not len(qo.scale)):
            continue
        if float(qi.scale[0]) == float(qo.scale[0]) and \
           int(qi.zeroPoint[0]) == int(qo.zeroPoint[0]):
            rewire[op.outputs[0]] = op.inputs[0]
            doomed.append(i)

    if not doomed:
        print("strip: no identity QUANTIZE found")
        return 0

    # Resolve chains (A->B->C) before rewiring.
    changed = True
    while changed:
        changed = False
        for k, v in list(rewire.items()):
            if v in rewire and rewire[v] != v:
                rewire[k] = rewire[v]
                changed = True

    for op in sg.operators:
        for j, x in enumerate(op.inputs):
            if x in rewire:
                op.inputs[j] = rewire[x]

    keep = [op for i, op in enumerate(sg.operators) if i not in set(doomed)]
    removed = len(sg.operators) - len(keep)
    del sg.operators[:]
    sg.operators.extend(keep)

    # The stripped ops leave their output tensors behind (93 on the 20b trunk:
    # 404 tensors of which only 311 are referenced, against the reference
    # model's 307 with zero dead). Reindex and drop them.
    used = set(sg.inputs) | set(sg.outputs)
    for op in sg.operators:
        used.update(t for t in op.inputs if t >= 0)
        used.update(t for t in op.outputs if t >= 0)
        used.update(getattr(op, "intermediates", None) or [])
    kept_t = sorted(used)
    remap = {old: new for new, old in enumerate(kept_t)}
    n_dead = len(ts) - len(kept_t)
    rf = lambda x: remap[x] if x >= 0 else x
    sg.inputs = [rf(i) for i in sg.inputs]
    sg.outputs = [rf(i) for i in sg.outputs]
    for op in sg.operators:
        op.inputs = [rf(i) for i in op.inputs]
        op.outputs = [rf(i) for i in op.outputs]
        if getattr(op, "intermediates", None):
            op.intermediates = [rf(i) for i in op.intermediates]
    sg.tensors = [ts[i] for i in kept_t]
    if model.signatureDefs:
        for sd in model.signatureDefs:
            for mm in (sd.inputs or []):
                mm.tensorIndex = rf(mm.tensorIndex)
            for mm in (sd.outputs or []):
                mm.tensorIndex = rf(mm.tensorIndex)

    tfl_flatbuffer_utils.write_model(model, out_path)
    print("strip: removed %d identity QUANTIZE + %d dead tensors "
          "(%d -> %d ops, %d -> %d tensors)"
          % (removed, n_dead, removed + len(keep), len(keep),
             len(kept_t) + n_dead, len(kept_t)))
    return removed


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="float32 .tflite")
    ap.add_argument("output", help="int8 .tflite to write")
    ap.add_argument("--rep-dir", help="dir of .npy inputs for calibration "
                                      "(default: synthetic data in [-1,1])")
    ap.add_argument("--samples", type=int, default=24, help="calibration samples")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()

    tmp_sig = a.output + ".withsig.tflite"
    sig_path, key, arg_names = ensure_signature(a.input, tmp_sig)
    print("calibration inputs:", arg_names)

    collect_shapes(sig_path, arg_names)

    # XNNPack cannot prepare this graph's dynamic batch dim; the calibrators
    # hardcode use_xnnpack=True, so patch the factory.
    import ai_edge_quantizer.utils.tfl_interpreter_utils as _tilu
    _orig = _tilu.create_tfl_interpreter

    def _no_xnn(f, use_xnnpack=True, num_threads=1, preserve_all_tensors=False, **kw):
        return _orig(f, use_xnnpack=False, num_threads=num_threads,
                     preserve_all_tensors=preserve_all_tensors, **kw)
    _tilu.create_tfl_interpreter = _no_xnn

    from ai_edge_quantizer import Quantizer
    q = Quantizer(float_model=pathlib.Path(sig_path))
    build_recipe(q)
    print("need_calibration:", q.need_calibration)

    def gen():
        for s in representative_dataset(a.rep_dir, arg_names, a.samples):
            yield s

    # calibrate() wants {signature_key: [sample, sample, ...]}
    samples = list(gen())
    calib = q.calibrate({key: samples}, num_threads=a.threads)
    print("calibration done (%d samples)" % len(samples))

    # Write the bytes ourselves instead of serialize_to_path: Quantizer keeps
    # that file open, which would then block the inliner. Stage to a separate
    # path because read_model() mmaps its input -- reading and replacing the
    # same file deadlocks on Windows (WinError 5).
    stage = a.output + ".stage"
    stripped = a.output + ".stripped"
    res = q.quantize(calibration_result=calib, enable_progress_report=False)
    blob = bytes(res.quantized_model)
    with open(stage, "wb") as f:
        f.write(blob)
    print("quantized: %d bytes" % len(blob))

    strip_identity_quantize(stage, stripped)
    inline_external_buffers(stripped, a.output)
    verify_inline(a.output)
    for stale in (stage, stripped, tmp_sig):
        try:
            os.remove(stale)
        except OSError:
            pass  # still mmapped above; harmless, cleared on the next run
    print("OK ->", a.output)


if __name__ == "__main__":
    main()
