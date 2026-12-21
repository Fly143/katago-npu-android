"""Freeze the onnx2tf tap-split model into a self-contained .pb.

Why not go through tf.saved_model: loading a SavedModel gives back a
_WrapperFunction, and convert_variables_to_constants_v2 on that leaves 1900+
PartitionedCall nodes in the graph.  The SNPE converter's grappler then reports
"Graph does not contain terminal node .../Softplus" because those Softplus ops
live inside a function body.  Taking a real ConcreteFunction from a tf.function
and converting that inlines everything.

  python scripts/tf_freeze_taps.py <onnx2tf_saved_model_dir> <out.pb>
"""
import sys

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)

# onnx2tf output index -> DLC output name.  The engine claims the taps by
# substring, so these must stay free of "/" (the converter treats it as a scope
# separator) but must contain conv1p / biasg / value_head.
MAPPING = [
    ("output_0", "conv1p"),
    ("output_1", "biasg"),
    ("output_2", "value_head"),
]

SPECS = [
    tf.TensorSpec([1, 22, 19, 19], tf.float32, name="InputSpatial"),
    tf.TensorSpec([1, 1, 19, 19], tf.float32, name="InputMask"),
    tf.TensorSpec([1, 384, 1, 1], tf.float32, name="ginputresult"),
]


def build(inner):
    @tf.function(input_signature=SPECS)
    def call(InputSpatial, InputMask, ginputresult):
        # onnx2tf transposes outputs to NHWC; the ONNX graph actually emits NCHW
        # (ORT warns MergeShapeInfo and returns [1,48,19,19]).
        out = inner(InputSpatial=InputSpatial, InputMask=InputMask,
                    ginputresult=ginputresult)
        return {dst: tf.transpose(out[src], [0, 3, 1, 2]) for src, dst in MAPPING}

    return call


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]

    inner = tf.saved_model.load(src).signatures["serving_default"]
    call = build(inner)
    cf = call.get_concrete_function(*SPECS)
    frozen = convert_variables_to_constants_v2(cf, lower_control_flow=False)
    gd = frozen.graph.as_graph_def()

    rename = {"inputspatial": "InputSpatial", "inputmask": "InputMask",
              "inputglobal": "InputGlobal"}
    for key, tensor in zip(cf.structured_outputs.keys(), frozen.graph.structured_outputs):
        rename[tensor.op.name] = key

    def fix(name):
        base, sep, idx = name.partition(":")
        return rename.get(base, base) + (sep + idx if sep else "")

    for node in gd.node:
        if node.name in rename:
            node.name = rename[node.name]
        for i, inp in enumerate(node.input):
            node.input[i] = fix(inp)

    with open(dst, "wb") as f:
        f.write(gd.SerializeToString())

    leftovers = sum(1 for n in gd.node if "PartitionedCall" in n.name)
    print("wrote", dst, "nodes", len(gd.node), "partitioned-call leftovers", leftovers)


if __name__ == "__main__":
    main()
