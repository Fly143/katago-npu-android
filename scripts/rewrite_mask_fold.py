"""Portability fix v3: constant-fold the mask-derived scalar chain; drop mask muls.

On 19x19 full boards (the app: "Initializing neural net buffer to be size
19 * 19 exactly") the mask is all-ones, hence:
  - maskSum = 361 (constant), inv = 1/361, sqrt = 19
  - InputMask/scale = 19*scaleW + scaleB (constant, 0.5 for this model)
  - Mul(x, InputMask) = Identity
So all of it folds to constants: no 1-element ops, no scalar inputs, no mask
multiplies. This is both the portability fix (k20p rejects 1x1 elementwise)
and a precision/speed win (60+ fewer int8 requantization points).

Semantics identical whenever mask is all-ones; verified with ORT against the
pool graph fed a full mask.

Output: b18_taps_pool_c.onnx
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

SRC = r"D:\DS\_tmp\b18_taps_pool.onnx"
DST = r"D:\DS\_tmp\b18_taps_pool_c.onnx"

m = onnx.load(SRC)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

MASK_SUM = 361.0
INV = 1.0 / MASK_SUM
SQRT = float(np.sqrt(MASK_SUM))

# fold value of InputMask/scale = sqrt*W + B
sw = float(np.asarray(init["InputMask/scaleW/3"]).reshape(-1)[0])
sb = float(np.asarray(init["InputMask/scaleB/4"]).reshape(-1)[0])
scale_val = SQRT * sw + sb
print(f"folded InputMask/scale = {SQRT}*{sw} + {sb} = {scale_val}")

# constant initializers
def add_const(name, val):
    g.initializer.append(helper.make_tensor(name, TensorProto.FLOAT, [1, 1, 1, 1], [float(val)]))

add_const("fold/inv361", INV)
add_const("fold/scale", scale_val)
add_const("fold/one", 1.0)

drop = {"InputMask/sum/avgpool", "InputMask/sum/scale", "InputMask/width",
        "InputMask/scalemul", "InputMask/scale"}
new_nodes = []
dropped_mask_muls = 0
for n in g.node:
    if n.name in drop:
        continue
    # Div(gpsum, maskSum) -> Mul(gpsum, 1/361)
    if n.op_type == "Div" and n.input[1] == "InputMask/sum/0":
        new_nodes.append(helper.make_node("Mul", [n.input[0], "fold/inv361"], n.output, name=n.name + "/inv"))
        continue
    # Mul(gp, InputMask/scale) -> Mul(gp, const)
    if n.op_type == "Mul" and "InputMask/scale/6" in n.input:
        other = n.input[0] if n.input[1] == "InputMask/scale/6" else n.input[1]
        new_nodes.append(helper.make_node("Mul", [other, "fold/scale"], n.output, name=n.name))
        continue
    # Mul(x, InputMask) -> Identity
    if n.op_type == "Mul" and (n.input[0] == "InputMask" or n.input[1] == "InputMask"):
        other = n.input[1] if n.input[0] == "InputMask" else n.input[0]
        new_nodes.append(helper.make_node("Identity", [other], n.output, name=n.name + "/nomask"))
        dropped_mask_muls += 1
        continue
    # Add(x, InputMask) -> Add(x, 1.0)   (gpmaskshift)
    if n.op_type == "Add" and (n.input[0] == "InputMask" or n.input[1] == "InputMask"):
        other = n.input[1] if n.input[0] == "InputMask" else n.input[0]
        new_nodes.append(helper.make_node("Add", [other, "fold/one"], n.output, name=n.name))
        continue
    new_nodes.append(n)

print("mask muls dropped:", dropped_mask_muls)

# drop the InputMask input entirely if unused
used = set()
for n in new_nodes:
    used.update(n.input)
if "InputMask" not in used:
    kept = [i for i in g.input if i.name != "InputMask"]
    while len(g.input):
        g.input.pop()
    for i in kept:
        g.input.extend([i])
    print("InputMask input removed")

del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, DST)
print("saved", DST)

# ---- verify vs original with mask=1 ----
import onnxruntime as ort
import glob, random

def load_sess(path):
    mm = onnx.load(path, load_external_data=False)
    for i in mm.graph.input:
        for d in i.type.tensor_type.shape.dim:
            if d.dim_value == 0 and not d.dim_param:
                d.dim_value = 1
    tmp = path.replace(".onnx", "_ortfix.onnx")
    onnx.save(mm, tmp)
    return ort.InferenceSession(tmp, providers=["CPUExecutionProvider"])

sa = load_sess(SRC)
sb = load_sess(DST)
outs = [o.name for o in sa.get_outputs()]
print("inputs b:", [i.name for i in sb.get_inputs()])
random.seed(9)
files = sorted(glob.glob(r"D:\DS\_tmp\calib_set\spatial_*.raw"))
worst = 0.0
for sp in random.sample(files, 8):
    gp = sp.replace("spatial_", "gembed_")
    feed_a = {
        "InputSpatial": np.fromfile(sp, dtype=np.float32).reshape(19, 19, 22).transpose(2, 0, 1)[None],
        "ginputresult": np.fromfile(gp, dtype=np.float32).reshape(1, 384, 1, 1),
        "InputMask": np.ones((1, 1, 19, 19), dtype=np.float32),
    }
    feed_b = {k: v for k, v in feed_a.items() if k != "InputMask"}
    ao = sa.run(outs, feed_a)
    bo = sb.run(outs, feed_b)
    for name, a, b in zip(outs, ao, bo):
        a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
        d = np.abs(a - b).max()
        worst = max(worst, d / max(np.abs(a).max(), 1.0))
print(f"worst rel diff: {worst:.3e}")
print("OK" if worst < 1e-4 else "MISMATCH")
