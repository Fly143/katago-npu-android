#!/usr/bin/env python3
"""
export_trunk_onnx.py -- cut the KataGo ONNX at the trunk output so the graph ends
at the shared trunk tensor (the input of p1/g1/v1).

The engine's split mode (litertbackend hasHead) runs the trunk on the NPU and
computes policy/value/score/ownership in C++ from the head weights stored in the
.bin.gz sidecar -- the original app's design. Quantizing only the trunk keeps the
value head in float32, which is what makes the winrate stay correct.

Usage:
  python export_trunk_onnx.py --onnx b20_g2.onnx --trunk-output trunk/tip/mask/285 --out b20_trunk.onnx
"""
import argparse
import onnx
from onnx import helper


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--trunk-output", required=True,
                    help="the graph tensor that feeds p1/g1/v1 (e.g. trunk/tip/mask/285)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m = onnx.load(args.onnx)
    try:
        m = onnx.shape_inference.infer_shapes(m)
    except Exception:
        pass
    g = m.graph
    names = {t.name for t in g.initializer}
    names |= {i.name for i in g.input}

    # BFS back from the trunk output over node inputs
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    keep = []
    stack = [args.trunk_output]
    seen = set()
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        n = producer.get(t)
        if n is None:
            continue
        keep.append(n)
        for i in n.input:
            if i not in names:
                stack.append(i)
    keep_ids = {id(n) for n in keep}
    dead = [n for n in g.node if id(n) not in keep_ids]
    for n in dead:
        g.node.remove(n)
    # unused initializers
    used = set()
    for n in g.node:
        used.update(n.input)
    for init in list(g.initializer):
        if init.name not in used:
            g.initializer.remove(init)

    # find the value info of the trunk tensor
    vi = None
    for t in list(g.value_info) + list(g.input) + list(g.output):
        if t.name == args.trunk_output:
            vi = t
            break
    if vi is None:
        raise SystemExit("trunk tensor not found: %s" % args.trunk_output)
    out_vi = helper.make_tensor_value_info(args.trunk_output, vi.type.tensor_type.elem_type,
                                           [d.dim_value for d in vi.type.tensor_type.shape.dim])
    del g.output[:]
    g.output.append(out_vi)
    onnx.checker.check_model(m)
    onnx.save(m, args.out)
    print("trunk onnx: %s  nodes=%d  output=%s" % (args.out, len(g.node), args.trunk_output))


if __name__ == "__main__":
    main()
