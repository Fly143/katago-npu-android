"""Rewrite Softplus as Neg(Log(Sigmoid(Neg(x)))) -- the decomposition the
reference dlc uses (Sigmoid/Log/Tanh Neuron+Unary ops instead of Softplus).

Algebraically exact: softplus(x) = log(1+exp(x)) = -log(sigmoid(-x)).
HTP computes Sigmoid via LUT while Softplus needs exp+log internally, so the
reference graph runs its activations measurably cheaper.

Input:  b18_taps_pool.onnx (Reduce->Pool already applied)
Output: b18_taps_pool_sp.onnx
Then verify float equivalence with ORT.
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

SRC = r"D:\DS\_tmp\b18_taps_pool.onnx"
DST = r"D:\DS\_tmp\b18_taps_pool_sp.onnx"

m = onnx.load(SRC)
g = m.graph

# one shared scalar -1 initializer
neg_name = "rewrite_sp/negone"
if not any(i.name == neg_name for i in g.initializer):
    g.initializer.append(helper.make_tensor(neg_name, TensorProto.FLOAT, [], [-1.0]))

new_nodes = []
replaced = 0
for n in g.node:
    if n.op_type != "Softplus":
        new_nodes.append(n)
        continue
    x = n.input[0]
    y = n.output[0]
    base = n.name + "/sp"
    negx = y + "/nx"
    sig = y + "/sg"
    lg = y + "/lg"
    new_nodes.append(helper.make_node("Mul", [x, neg_name], [negx], name=base + "/negx"))
    new_nodes.append(helper.make_node("Sigmoid", [negx], [sig], name=base + "/sig"))
    new_nodes.append(helper.make_node("Log", [sig], [lg], name=base + "/log"))
    new_nodes.append(helper.make_node("Mul", [lg, neg_name], [y], name=base + "/negy"))
    replaced += 1

del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, DST)
print(f"replaced {replaced} Softplus nodes -> {DST}")

# ---- verify with ORT ----
import onnxruntime as ort
import glob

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
assert [o.name for o in sb.get_outputs()] == outs

import random
random.seed(7)
files = sorted(glob.glob(r"D:\DS\_tmp\calib_set\spatial_*.raw"))
picks = random.sample(files, 10) + files[:3]
worst = 0.0
for sp in picks:
    gp = sp.replace("spatial_", "gembed_")
    mp = sp.replace("spatial_", "mask_")
    feed = {
        "InputSpatial": np.fromfile(sp, dtype=np.float32).reshape(19, 19, 22).transpose(2, 0, 1)[None],
        "ginputresult": np.fromfile(gp, dtype=np.float32).reshape(1, 384, 1, 1),
        "InputMask": np.fromfile(mp, dtype=np.float32).reshape(1, 1, 19, 19),
    }
    ao = sa.run(outs, feed)
    bo = sb.run(outs, feed)
    for name, a, b in zip(outs, ao, bo):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = np.abs(a - b).max()
        scale = max(np.abs(a).max(), 1.0)
        worst = max(worst, d / scale)
        if d / scale > 1e-5:
            print(f"  DIFF {name}: rel={d/scale:.3e}")
print(f"worst rel diff over {len(picks)} samples: {worst:.3e}")
print("OK" if worst < 1e-5 else "MISMATCH")
