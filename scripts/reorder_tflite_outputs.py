#!/usr/bin/env python3
"""
reorder_tflite_outputs.py -- rewrite the graph-output order of a .tflite file.

The int8 conversion path (onnx2tf -oiqt / TFLiteConverter) may reorder the
subgraph outputs relative to the float conversion (PartitionedCall:* order is
not stable). KataGo's descriptor-driven loaders read outputs positionally, so
the file must expose them in the export's canonical order:

    [policyPass, policy, value, scoreValue, ownership]

Usage:
  python reorder_tflite_outputs.py --in m.tflite --out m_fixed.tflite \
      --order "3,1,4,2,0"

--order lists, for each NEW output position, which OLD output position it
takes. Default probes the shapes and fixes the common KataGo layout:
scalar,19x19,three,four,19x19  ->  scalar,19x19,three,four,19x19 (no-op unless
the current order differs).
"""

import argparse
import sys

import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema_fb


def describe(it):
    desc = []
    for d in it.get_output_details():
        shp = [int(x) for x in d.get("shape_signature", d["shape"])]
        elems = int(np.prod([x for x in shp if x > 0])) if shp else 0
        desc.append((d["name"], shp, elems))
    return desc


def expected_order(desc):
    """Return old->new position mapping for the canonical KataGo order.

    canonical: scalar(1), hxw(19x19), 3-vector, 4-vector, hxw(19x19)
    """
    by_kind = {"scalar": [], "hw": [], "three": [], "four": []}
    for i, (name, shp, elems) in enumerate(desc):
        if elems == 1:
            by_kind["scalar"].append(i)
        elif elems == 3:
            by_kind["three"].append(i)
        elif elems == 4:
            by_kind["four"].append(i)
        elif elems in (361, 362):
            by_kind["hw"].append(i)
        else:
            return None
    if not (len(by_kind["scalar"]) == 1 and len(by_kind["hw"]) >= 1
            and len(by_kind["three"]) == 1 and len(by_kind["four"]) == 1):
        return None
    # hw[0] = policy (comes before ownership in canonical order)
    return [by_kind["scalar"][0], by_kind["hw"][0],
            by_kind["three"][0], by_kind["four"][0], by_kind["hw"][1]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--order", default=None,
                    help="comma list: new_pos -> old_pos (e.g. 3,1,4,2,0)")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    it = tf.lite.Interpreter(model_path=args.inp)
    desc = describe(it)
    print("current outputs:", desc)

    if args.order:
        order = [int(x) for x in args.order.split(",")]
    else:
        order = expected_order(desc)
        if order is None:
            sys.exit("cannot infer order; pass --order explicitly")
    print("new order (old positions):", order)

    with open(args.inp, "rb") as f:
        buf = f.read()
    model = schema_fb.Model.GetRootAsModel(buf, 0)
    model_obj = schema_fb.ModelT.InitFromObj(model)
    sg = model_obj.subgraphs[0]
    old_outputs = list(sg.outputs)
    sg.outputs = [old_outputs[i] for i in order]

    builder = __import__("flatbuffers").Builder(1 << 20)
    offset = model_obj.Pack(builder)
    builder.Finish(offset, file_identifier=b"TFL3")
    out = builder.Output()
    # strip unaligned tail (Pack returns bytearray padded; FinishedBytes is exact)
    with open(args.outp, "wb") as f:
        f.write(out)
    print("wrote", args.outp)

    if args.verify:
        it2 = tf.lite.Interpreter(model_path=args.outp)
        it2.allocate_tensors()
        print("new outputs:", describe(it2))
        # feed same data as before? just check shapes+invoke crash-free with zeros
        ins = {d["name"]: d for d in it2.get_input_details()}
        for d in it2.get_input_details():
            it2.set_tensor(d["index"], np.zeros(d["shape"], dtype=np.float32))
        it2.invoke()
        print("invoke ok")


if __name__ == "__main__":
    main()
