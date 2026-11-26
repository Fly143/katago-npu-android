#!/usr/bin/env python3
"""Compare an int8 .tflite against its float32 source on identical inputs.

    python scripts/verify_int8.py m_f32.tflite m_int8.tflite [--seed 7]

Feeds the same synthetic position (19x19 board, a few off-board points, random
features) to both interpreters, quantizing the inputs for the int8 side with
that model's own input qparams, then dequantizing the outputs and reporting
per-output max_abs / mean_abs / corr. This is how the accuracy numbers in
README's quantization table are produced:

    corr 0.99088  full-op recipe, symmetric activations (the default aeq gave)
    corr 0.99391  + asymmetric activations (symmetric: False)

The int8 run also proves the file is loadable, which matters because aeq's
external-buffer layout bug (see quantize_tflite.py step 4) passes on PC and
fails only on the phone.

Input tensors are matched by substring: signature inputs are short names
(InputGlobal) while tensor names are qualified (serving_default_InputGlobal:0).
"""
import argparse

import numpy as np

BOARD = 19
NUM_SPATIAL = 22
NUM_GLOBAL = 19


def make_inputs(seed):
    rng = np.random.default_rng(seed)
    m = np.ones((BOARD, BOARD), dtype=np.float32)
    for _ in range(6):
        m[int(rng.integers(0, BOARD)), int(rng.integers(0, BOARD))] = 0.0
    spatial = np.zeros((1, BOARD, BOARD, NUM_SPATIAL), dtype=np.float32)
    spatial[0, :, :, 0] = m
    for c in range(1, NUM_SPATIAL):
        spatial[0, :, :, c] = rng.uniform(-1, 1, size=(BOARD, BOARD))
    return {
        "InputSpatial": spatial,
        "InputGlobal": rng.normal(0, 0.5, size=(1, 1, 1, NUM_GLOBAL)).astype(np.float32),
        "InputMask": m.reshape(1, BOARD, BOARD, 1).copy(),
    }


def run_f32(path, feed):
    from ai_edge_quantizer.utils import tfl_interpreter_utils
    it = tfl_interpreter_utils.create_tfl_interpreter(path, use_xnnpack=False, num_threads=4)
    sig = it.get_signature_list()
    key = next(iter(sig))
    return it.get_signature_runner(key)(**{n: feed[n] for n in sig[key]["inputs"]})


def run_int8(path, feed):
    from ai_edge_quantizer.utils import tfl_flatbuffer_utils, tfl_interpreter_utils
    model = tfl_flatbuffer_utils.read_model(path)
    sg = model.subgraphs[0]
    ts = sg.tensors
    qmap = {}
    for idx in sg.inputs:
        t = ts[idx]
        n = t.name.decode() if isinstance(t.name, bytes) else t.name
        q = t.quantization
        if t.type == 9 and q is not None and q.scale is not None and len(q.scale):
            qmap[n] = (float(q.scale[0]), int(q.zeroPoint[0]))
    print("int8 input tensors:", list(qmap))

    def find_q(name):
        for k, v in qmap.items():
            if name in k or k.split(":")[0].endswith(name):
                return v
        return None

    it = tfl_interpreter_utils.create_tfl_interpreter(path, use_xnnpack=False, num_threads=4)
    sig = it.get_signature_list()
    key = next(iter(sig))
    feed8 = {}
    for n in sig[key]["inputs"]:
        a = feed[n]
        qq = find_q(n)
        if qq is not None:
            s, z = qq
            a = np.clip(np.round(a / s + z), -128, 127).astype(np.int8)
        feed8[n] = a
    out = it.get_signature_runner(key)(**feed8)
    # dequantize outputs using the subgraph output tensors, in signature order
    outs = sig[key]["outputs"]
    deq = {}
    for j, name in enumerate(outs):
        b = np.asarray(out[name])
        idx = sg.outputs[j] if j < len(sg.outputs) else None
        q = ts[idx].quantization if idx is not None else None
        if b.dtype == np.int8 and q is not None and q.scale is not None and len(q.scale):
            s, z = float(q.scale[0]), int(q.zeroPoint[0])
            b = (b.astype(np.float32) - z) * s
        deq[name] = b
    return deq


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("f32", help="float32 reference .tflite")
    ap.add_argument("int8", help="quantized .tflite to check")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    feed = make_inputs(a.seed)
    out32 = run_f32(a.f32, feed)
    print("comparing:", a.int8)
    out8 = run_int8(a.int8, feed)
    print("int8 RUN OK")

    for k in sorted(out32.keys()):
        x = np.asarray(out32[k], dtype=np.float32)
        y = np.asarray(out8[k], dtype=np.float32)
        diff = np.abs(x - y)
        corr = np.corrcoef(x.ravel(), y.ravel())[0, 1] if x.size > 1 else 1.0
        print("  %s: f32_range=[%.3f,%.3f] max_abs=%.4f mean_abs=%.4f corr=%.6f"
              % (k, x.min(), x.max(), diff.max(), diff.mean(), corr))


if __name__ == "__main__":
    main()