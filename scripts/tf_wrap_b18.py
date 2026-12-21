"""Wrap the onnx2tf SavedModel so its I/O contract matches the ONNX graph exactly.

onnx2tf transposes the whole graph to NHWC and renames graph outputs to
output_0..output_4.  The KataGo engine and the ONNX pipeline both use NCHW with
the names OutputPolicy / OutputValue / OutputScoreValue / OutputOwnership /
OutputPolicyPass.  This wrapper restores that contract so the only variable in
the A/B test is the converter itself.

  python scripts/tf_wrap_b18.py <saved_model_in> <saved_model_out>
"""
import os
import sys

import tensorflow as tf

# onnx2tf output_N -> (canonical name, rank)
#  output_1 (1,19,19,2)  -> OutputPolicy       [1,2,19,19]
#  output_2 (1,1,1,3)    -> OutputValue        [1,3,1,1]
#  output_3 (1,1,1,6)    -> OutputScoreValue   [1,6,1,1]
#  output_4 (1,19,19,1)  -> OutputOwnership    [1,1,19,19]
#  output_0 (1,1,1,2)    -> OutputPolicyPass   [1,2,1,1]
MAPPING = [
    ("output_1", "OutputPolicy"),
    ("output_2", "OutputValue"),
    ("output_3", "OutputScoreValue"),
    ("output_4", "OutputOwnership"),
    ("output_0", "OutputPolicyPass"),
]


class Wrapper(tf.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    @tf.function(
        input_signature=[
            tf.TensorSpec([1, 22, 19, 19], tf.float32, name="InputSpatial"),
            tf.TensorSpec([1, 1, 19, 19], tf.float32, name="InputMask"),
            tf.TensorSpec([1, 19, 1, 1], tf.float32, name="InputGlobal"),
        ]
    )
    def __call__(self, InputSpatial, InputMask, InputGlobal):
        # inputs stay NCHW (onnx2tf -k already kept them); only outputs come back NHWC
        out = self.inner(InputSpatial=InputSpatial, InputMask=InputMask,
                         InputGlobal=InputGlobal)
        # NHWC -> NCHW, restore canonical names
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
