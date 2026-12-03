#!/usr/bin/env python3
"""
make_dlc_stub.py -- write the SNPE (.dlc) sidecar stub from the model's ONNX.

The .dlc path needs a sibling <stem>.bin.gz whose content is a v40017 sidecar
descriptor:

    name
    40017
    numInputChannels          (22)
    numInputGlobalChannels    (19)
    numValueChannels
    numScoreValueChannels
    numPolicyChannels
    numOwnershipChannels
    <comma-separated OUTPUT LAYER names, in order:
       policyPass, policy, value, scoreValue, ownership>

The output-layer line is NOT optional: without it SNPE exposes a single output,
the engine reads garbage and every move shows 50.0/0.0.

Usage:
  python make_dlc_stub.py --onnx b11.onnx --name kata1-tf3-b11c768-s12382M-d6533M \
      --out kata1-tf3-b11c768-s12382M-d6533M_f16.bin.gz [--in-channels 22 --spatial 19]
"""

import argparse
import gzip
import re

import onnx

OUTPUT_ORDER = [
    "OutputPolicyPass",
    "OutputPolicy",
    "OutputValue",
    "OutputScoreValue",
    "OutputOwnership",
]

# snpe-onnx-to-dlc fuses the Add-bias into the convolution that feeds it, so the
# layer the dlc actually exposes is named after the CONV, not the bias node our
# ONNX walk finds. Without this mapping SNPE rejects the build with
# "Output Op [model.value_head.bias_valuehead] doesn't exist" and the engine
# falls back to Eigen (then crashes for want of an Eigen model).
FUSED_LAYER_NAMES = {
    "model.value_head.bias_valuehead": "model.value_head.linear_valuehead",
    "model.value_head.bias_miscvaluehead": "model.value_head.linear_miscvaluehead",
}


def producer_of(graph, tensor_name, depth=0):
    """Node that produces tensor_name; Identity chains are followed."""
    if depth > 16:
        return None
    for n in graph.node:
        if tensor_name in n.output:
            if n.op_type == "Identity" and n.input:
                inner = producer_of(graph, n.input[0], depth + 1)
                return inner if inner is not None else n
            return n
    return None


def shape_of(graph, tensor_name):
    for vi in list(graph.value_info) + list(graph.output) + list(graph.input):
        if vi.name == tensor_name:
            return [d.dim_value if d.HasField("dim_value") else None
                    for d in vi.type.tensor_type.shape.dim]
    for init in graph.initializer:
        if init.name == tensor_name:
            return list(init.dims)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", type=int, default=40017)
    ap.add_argument("--in-channels", type=int, default=22)
    ap.add_argument("--spatial", type=int, default=19)
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise SystemExit("model name may contain only alphanumerics, underscores and hyphens")

    model = onnx.load(args.onnx, load_external_data=False)
    g = model.graph
    outs = {o.name: o for o in g.output}
    layers = []
    chans = []
    for out_name in OUTPUT_ORDER:
        if out_name not in outs:
            # tolerate suffix variations like OutputValue/out
            key = next((k for k in outs if k.startswith(out_name)), None)
            if key is None:
                raise SystemExit("output %s not found in graph" % out_name)
            out_name = key
        node = producer_of(g, out_name)
        if node is None:
            raise SystemExit("no producer for %s" % out_name)
        layers.append(FUSED_LAYER_NAMES.get(node.name or node.output[0], node.name or node.output[0]))
        shp = shape_of(g, out_name)
        if not shp:
            raise SystemExit("no shape for %s" % out_name)
        chans.append(shp[1] if len(shp) > 1 and shp[1] else 1)

    # chans in OUTPUT_ORDER = [pass, policy, value, score, ownership]
    pass_ch, policy_ch, value_ch, score_ch, own_ch = chans
    # the sidecar only records value/score/policy/ownership; pass is implicit
    fields = [
        args.name,
        str(args.version),
        str(args.in_channels),
        str(args.spatial),
        str(value_ch),
        str(score_ch),
        str(policy_ch),
        str(own_ch),
        ",".join(layers),
    ]
    data = ("\n".join(fields) + "\n").encode("utf-8")
    with open(args.out, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(data)
    print("wrote", args.out)
    print("stub fields:", " | ".join(fields[:8]))
    print("output layers:", ",".join(layers))


if __name__ == "__main__":
    main()
