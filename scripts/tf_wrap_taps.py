"""Wrap the onnx2tf tap-split SavedModel back to the ONNX I/O contract.

onnx2tf transposes the graph to NHWC and renames outputs to output_0..2.  The
ONNX graph *declares* its taps as [1,19,19,48] but ORT actually produces
[1,48,19,19] NCHW (MergeShapeInfo warns and falls back to lenient merge).  The
engine and the CPU head expect NCHW, so we transpose back.

Inputs already arrive NCHW because onnx2tf was run with -k.

  python scripts/tf_wrap_taps.py <saved_model_in> <saved_model_out>
"""
import sys

import tensorflow as tf

# onnx2tf output index -> canonical tap (determined by matching min/max against
# ORT: output_0 policy-p, output_1 policy-g/biasg, output_2 value)
MAPPING = [
    ("output_0", "TapP"),
    ("output_1", "TapG"),
    ("output_2", "TapV"),
]


class Wrapper(tf.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @tf.function(
        input_signature=[
            tf.TensorSpec([1, 22, 19, 19], tf.float32, name="InputSpatial"),
            tf.TensorSpec([1, 1, 19, 19], tf.float32, name="InputMask"),
            tf.TensorSpec([1, 384, 1, 1], tf.float32, name="ginputresult"),
        ]
    )
    def __call__(self, InputSpatial, InputMask, ginputresult):
        out = self.inner(InputSpatial=InputSpatial, InputMask=InputMask,
                         ginputresult=ginputresult)
        return {dst: tf.transpose(out[src], [0, 3, 1, 2]) for src, dst in MAPPING}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]

    inner = tf.saved_model.load(src).signatures["serving_default"]
    w = Wrapper(inner)
    tf.saved_model.save(w, dst, signatures={"serving_default": w.__call__})
    print("saved", dst)

    m = tf.saved_model.load(dst).signatures["serving_default"]
    print("inputs :", {k: tuple(v.shape) for k, v in m.structured_input_signature[1].items()})
    print("outputs:", {k: tuple(v.shape) for k, v in m.structured_outputs.items()})


if __name__ == "__main__":
    main()
