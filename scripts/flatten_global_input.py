#!/usr/bin/env python3
"""
flatten_global_input.py -- rewrite the ONNX so InputGlobal is rank-2 [batch,19]
and the ginputw projection is a plain MatMul + Reshape.

Why: TFLite's post-training quantizer builds an internal model where the
[batch,19,1,1] InputGlobal + Conv1x1 pattern is mis-read as NHWC (C=1), which
makes the CONV_2D prepare kernel reject the graph
("input_channel % filter_input_channel != 0 (1 != 0)").

Outputs (writes --out):
  * graph input / value_info for InputGlobal -> [batch, 19]
  * Conv ginputw  ->  MatMul([batch,19], W[19,256]) + Reshape([batch,256,1,1])
    (kept as MatMul so it converts to FULLY_CONNECTED, never a conv)

Usage:  python flatten_global_input.py --in b20.onnx --out b20_g2.onnx [--check]
"""

import argparse
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def find_input(model, name):
    for vi in model.graph.input:
        if vi.name == name:
            return vi
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gemm", action="store_true",
                    help="用 Gemm 而不是 MatMul 表达 ginputw 投影。"
                         "b20 的 go/newfolder/3/ 产物用的是 Gemm"
                         "（Gemm 会多出一个 RESHAPE，MatMul 不会），"
                         "要逐字节复现就必须用 Gemm。")
    args = ap.parse_args()

    model = onnx.load(args.inp, load_external_data=True)
    g = model.graph
    inits = {i.name: i for i in g.initializer}

    # 1) graph input -> [batch, 19]
    vi = find_input(model, "InputGlobal")
    if vi is None:
        sys.exit("InputGlobal not found")
    old_rank = len(vi.type.tensor_type.shape.dim)
    if old_rank != 4:
        sys.exit("InputGlobal already rank %d, nothing to do" % old_rank)
    dims = vi.type.tensor_type.shape.dim
    # [batch, 19, 1, 1] -> [batch, 19]
    keep = [dims[0], dims[1]]
    del vi.type.tensor_type.shape.dim[:]
    for d in keep:
        vi.type.tensor_type.shape.dim.append(d)
    # also fix value_info entries for the input name (usually none)

    # 2) Conv ginputw -> MatMul + Reshape
    target = None
    for n in g.node:
        if n.op_type == "Conv" and n.name == "ginputw":
            target = n
            break
    if target is None:
        sys.exit("Conv ginputw not found")

    w_name = target.input[1]
    W = numpy_helper.to_array(inits[w_name])
    cout, cin = W.shape[0], W.shape[1]
    W2 = W.reshape(cout, cin).T.astype(np.float32)  # [cin, cout]

    base = "ginputw"
    w2 = numpy_helper.from_array(W2, base + ".W2")
    s2 = numpy_helper.from_array(np.array([-1, cout, 1, 1], dtype=np.int64), base + ".s2")
    # ONNX shape initializer constants live as initializers (int64 tensor) - fine
    g.initializer.extend([w2, s2])

    mm_out = base + "/mm"
    final = target.output[0]
    if args.gemm:
        # Gemm(InputGlobal[1,19], W[19,C]) -> [1,C]，onnx2tf 会转成
        # FULLY_CONNECTED + 一个额外的 RESHAPE。
        new_nodes = [
            helper.make_node("Gemm", ["InputGlobal", w2.name], [mm_out],
                             name=base + "/gemm"),
            helper.make_node("Reshape", [mm_out, s2.name], [final],
                             name=base + "/reshape"),
        ]
    else:
        new_nodes = [
            helper.make_node("MatMul", ["InputGlobal", w2.name], [mm_out],
                             name=base + "/matmul"),
            helper.make_node("Reshape", [mm_out, s2.name], [final],
                             name=base + "/reshape"),
        ]
    pos = list(g.node).index(target)
    g.node.remove(target)
    for k, nn in enumerate(new_nodes):
        g.node.insert(pos + k, nn)

    onnx.checker.check_model(model)
    onnx.save(model, args.outp)
    print("rewrote InputGlobal -> [batch,19] + %s (Cin=%d Cout=%d)"
          % ("Gemm" if args.gemm else "MatMul", cin, cout))
    print("saved", args.outp)

    if args.check:
        import onnxruntime as ort

        s1 = ort.InferenceSession(args.inp, providers=["CPUExecutionProvider"])
        s2s = ort.InferenceSession(args.outp, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        feed = {}
        for i in s1.get_inputs():
            feed[i.name] = rng.standard_normal([d if isinstance(d, int) else 1 for d in i.shape]).astype(np.float32)
        # s1 = original: InputGlobal is [1,19,1,1]; s2 = flattened: [1,19]
        feed_old = dict(feed)
        feed_new = dict(feed)
        feed_new["InputGlobal"] = feed["InputGlobal"].reshape(1, 19)
        a = s1.run(None, feed_old)
        b = s2s.run(None, feed_new)
        worst = 0.0
        for x, y in zip(a, b):
            den = np.maximum(np.abs(x) + np.abs(y), 1e-3)
            worst = max(worst, float((np.abs(x - y) / den).max()))
        print("max relative diff: %g" % worst)
        if worst > 1e-4:
            sys.exit("CHECK FAILED")


if __name__ == "__main__":
    main()
