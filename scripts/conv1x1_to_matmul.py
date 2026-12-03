#!/usr/bin/env python3
"""
conv1x1_to_matmul.py -- rewrite ONNX Conv nodes whose input is spatially
1x1 (vector projections: ginputw / head matmuls / value heads) as
Reshape->MatMul[+Add bias]->Reshape.

Why: TFLite's post-training quantizer (calibrate_prepare) rejects those
convolutions after onnx2tf's NHWC conversion ("input_channel %
filter_input_channel != 0"), because a [N,C,1,1] NCHW input reads as C=1
in the calibrator's intermediate graph. A1x1 conv over a1x1 spatial is
exactly a matrix multiply, so the rewrite is mathematically identity and
sidesteps the broken transpose bookkeeping.

Usage:
  python conv1x1_to_matmul.py --in model.onnx --out model_fixed.onnx
  (optionally --check to run onnxruntime before/after on random inputs)
"""

import argparse
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def get_shapes(model):
    shapes = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        t = vi.type.tensor_type
        dims = []
        ok = True
        for d in t.shape.dim:
            if d.HasField("dim_value"):
                dims.append(d.dim_value)
            else:
                dims.append(None)  # symbolic (batch)
        shapes[vi.name] = dims
    for init in model.graph.initializer:
        shapes[init.name] = list(init.dims)
    return shapes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--check", action="store_true", help="verify outputs with onnxruntime")
    args = ap.parse_args()

    model = onnx.load(args.inp, load_external_data=True)
    shapes = get_shapes(model)
    g = model.graph

    inits = {i.name: i for i in g.initializer}
    new_inits = []
    nodes = list(g.node)
    replaced = []
    out_map = {}  # old output name -> new output name (after reshape back: same name)

    for idx, n in enumerate(nodes):
        if n.op_type != "Conv" or len(n.input) < 2:
            continue
        w_name = n.input[1]
        w_shape = shapes.get(w_name)
        x_shape = shapes.get(n.input[0])
        if not w_shape or len(w_shape) != 4 or w_shape[2] != 1 or w_shape[3] != 1:
            continue
        if len(x_shape) != 4 or x_shape[2] != 1 or x_shape[3] != 1:
            continue
        if len(n.input) > 2:
            # bias present: keep Add after MatMul
            pass
        group = 1
        for a in n.attribute:
            if a.name == "group":
                group = a.i
        if group != 1:
            continue

        cout, cin = w_shape[0], w_shape[1]
        base = n.name or n.output[0]
        W = numpy_helper.to_array(inits[w_name])
        # Conv weight is [Cout, Cin, 1, 1]; MatMul needs x[N, Cin] @ W2[Cin, Cout]
        W2 = W.reshape(cout, cin).T  # transpose, NOT a bare reshape
        w2_name = w_name + "__matmul"
        new_inits.append(numpy_helper.from_array(W2.astype(W.dtype), w2_name))

        x = n.input[0]
        r1 = base + "/r1"
        m1 = base + "/mm"
        add = base + "/add"
        final = n.output[0]  # write straight to the original output name: consumers untouched
        bias_name = n.input[2] if len(n.input) > 2 else None

        shape1 = helper.make_tensor(base + "/s1", TensorProto.INT64, [2], [-1, cin])
        new_inits.append(shape1)
        # back to [N, Cout, 1, 1]: downstream consumers broadcast against that rank
        shape2 = helper.make_tensor(base + "/s2", TensorProto.INT64, [4], [-1, cout, 1, 1])
        new_inits.append(shape2)

        new_nodes = [
            helper.make_node("Reshape", [x, base + "/s1"], [r1], name=r1),
            helper.make_node("MatMul", [r1, w2_name], [m1], name=m1),
        ]
        last = m1
        if bias_name:
            new_nodes.append(helper.make_node("Add", [m1, bias_name], [add], name=add))
            last = add
        new_nodes.append(helper.make_node("Reshape", [last, base + "/s2"], [final], name=final))
        replaced.append((idx, new_nodes))

    # splice: replace each Conv in place with its MatMul chain
    for idx, new_nodes in sorted(replaced, key=lambda t: -t[0]):
        orig = nodes[idx]
        pos = list(g.node).index(orig)
        g.node.remove(orig)
        for k, nn in enumerate(new_nodes):
            g.node.insert(pos + k, nn)

    g.initializer.extend(new_inits)

    # clean value_info that no longer matches
    onnx.checker.check_model(model)
    onnx.save(model, args.outp)
    print("rewrote %d Conv(1x1) -> MatMul nodes" % len(replaced))
    print("saved %s" % args.outp)

    if args.check:
        import onnxruntime as ort
        s1 = ort.InferenceSession(args.inp, providers=["CPUExecutionProvider"])
        s2 = ort.InferenceSession(args.outp, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        feed = {}
        for i in s1.get_inputs():
            dims = [d if isinstance(d, int) else 1 for d in i.shape]
            feed[i.name] = rng.standard_normal(dims).astype(np.float32)
        outs1 = s1.run(None, feed)
        outs2 = s2.run(None, feed)
        # relative error: these nets amplify inputs aggressively, so absolute
        # thresholds misfire (values can reach1e20 while staying fp32-equivalent)
        worst = 0.0
        for a, b in zip(outs1, outs2):
            if a.size == 0:
                continue
            denom = np.maximum(np.abs(a) + np.abs(b), 1e-3)
            rel = float((np.abs(a - b) / denom).max())
            worst = max(worst, rel)
        print("max relative diff vs original: %g" % worst)
        if worst > 1e-4:
            sys.exit("CHECK FAILED: outputs diverged")


if __name__ == "__main__":
    main()
