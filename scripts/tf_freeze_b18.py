"""Freeze the wrapper SavedModel into a .pb with clean I/O names.

Why this exists: onnx2tf + tf.saved_model.save end up with
  placeholders  inputspatial / inputmask / inputglobal   (lowercase, no prefix)
  outputs       Identity..Identity_4                     (renamed by the converter)

The SNPE converter accepts a frozen .pb directly, and the KataGo engine routes
its inputs by *case-sensitive* name substring (Spatial / Global / Mask).  So we
rename the placeholders to InputSpatial / InputMask / InputGlobal and the five
output ops to the canonical head names, then hand the .pb to the converter.

  python scripts/tf_freeze_b18.py <saved_model_dir> <out.pb>
"""
import sys

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)
from tensorflow.python.saved_model.load import load as savedmodel_load

IN_RENAME = {
    "inputspatial": "InputSpatial",
    "inputmask": "InputMask",
    "inputglobal": "InputGlobal",
}

OUT_RENAME = {
    "OutputPolicy": "OutputPolicy",
    "OutputValue": "OutputValue",
    "OutputScoreValue": "OutputScoreValue",
    "OutputOwnership": "OutputOwnership",
    "OutputPolicyPass": "OutputPolicyPass",
    # tap-split wrapper keys -> DLC output node names.  The engine claims the
    # three taps by substring (conv1p / biasg / value_head).  Keep these free of
    # "/" -- the TF converter treats slashes as scope separators and then fails
    # to resolve the terminal node.
    "TapP": "conv1p",
    "TapG": "biasg",
    "TapV": "value_head",
}


def rename_map_for(key: str) -> str:
    """Signature key -> on-graph node name.

    The full-graph wrapper uses plain head names; the tap-split wrapper uses the
    original ONNX tensor names (they carry conv1p / biasg / value_head, which the
    engine matches on).  Anything not in the explicit table is kept verbatim.
    """
    return OUT_RENAME.get(key, key)


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]

    m = savedmodel_load(src, tags=["serve"])
    sig = m.signatures["serving_default"]
    frozen = convert_variables_to_constants_v2(sig, lower_control_flow=False)
    gd = frozen.graph.as_graph_def()

    # output tensor -> op name, then op name -> canonical name.
    # frozen.graph.structured_outputs may be a flat list (TF 2.16), so zip it
    # against the signature's own (ordered) output dict instead of guessing.
    orig_keys = list(sig.structured_outputs.keys())
    so = frozen.graph.structured_outputs
    pairs = so.items() if isinstance(so, dict) else zip(orig_keys, so)
    out_ops = {}
    for key, tensor in pairs:
        if key not in OUT_RENAME and "/" not in key:
            raise SystemExit(f"unexpected signature output {key}")
        out_ops[tensor.op.name] = rename_map_for(key)

    rename = dict(IN_RENAME)
    rename.update(out_ops)

    def fix(name: str) -> str:
        # strip an optional :N suffix, rename, put it back
        base, sep, idx = name.partition(":")
        if base in rename:
            return rename[base] + (sep + idx if sep else "")
        return name

    for node in gd.node:
        if node.name in rename:
            node.name = rename[node.name]
        for i, inp in enumerate(node.input):
            node.input[i] = fix(inp)

    # drop the saver/teaching leftovers the converter does not need
    keep = [n for n in gd.node if not n.name.startswith("saver_filename")]
    del gd.node[:]
    gd.node.extend(keep)

    with open(dst, "wb") as f:
        f.write(gd.SerializeToString())

    print("wrote", dst, "nodes", len(gd.node))
    print("inputs :", {k: v for k, v in IN_RENAME.items()})
    print("outputs:", {k: v for k, v in out_ops.items()})


if __name__ == "__main__":
    main()
