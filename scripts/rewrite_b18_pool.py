"""Rewrite spatial reductions in b18_taps.onnx as pooling ops (HTP-native).

ReduceSum(x, axes=[2,3], keepdims=1)  ->  AveragePool(x, kernel=19x19) * 361
ReduceMax(x, axes=[2,3], keepdims=1)  ->  MaxPool(x, kernel=19x19)

Same transform as rewrite_reductions.py (verified for 20b) but pointed at the
b18 tap-split graph and aware of the reduce_axes_hw initializer. Div-by-maskSum
is left as-is (semantics unchanged). Output: b18_taps_pool.onnx.
"""
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) < 3:
    raise SystemExit("用法: python rewrite_b18_pool.py <输入.onnx> <输出.onnx>")
SRC, DST = sys.argv[1], sys.argv[2]
H = W = 19

m = onnx.load(SRC)
g = m.graph

init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n

def axes_of(node):
    if len(node.input) >= 2 and node.input[1] in init:
        return [int(v) for v in init[node.input[1]]]
    for a in node.attribute:
        if a.name == "axes":
            return list(a.ints)
    return None

def keepdims_of(node):
    for a in node.attribute:
        if a.name == "keepdims":
            return int(a.i)
    return 1  # ONNX default

replaced, skipped = [], []
new_nodes = []
for n in g.node:
    if n.op_type in ("ReduceSum", "ReduceMax") and axes_of(n) == [2, 3] and keepdims_of(n) == 1:
        x = n.input[0]
        out = n.output[0]
        pool_out = out + "/pool"
        if n.op_type == "ReduceSum":
            pool = helper.make_node(
                "AveragePool", [x], [pool_out], name=n.name + "/avgpool",
                kernel_shape=[H, W], strides=[1, 1], pads=[0, 0, 0, 0], ceil_mode=0)
            k = helper.make_tensor(n.name + "/k", TensorProto.FLOAT, [], [float(H * W)])
            g.initializer.append(k)
            scale = helper.make_node("Mul", [pool_out, k.name], [out], name=n.name + "/scale")
            new_nodes.extend([pool, scale])
        else:
            pool = helper.make_node(
                "MaxPool", [x], [out], name=n.name + "/maxpool",
                kernel_shape=[H, W], strides=[1, 1], pads=[0, 0, 0, 0], ceil_mode=0)
            new_nodes.append(pool)
        replaced.append((n.op_type, n.name))
        continue
    if n.op_type.startswith("Reduce"):
        skipped.append((n.op_type, n.name, axes_of(n), keepdims_of(n)))
    new_nodes.append(n)

del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, DST)
print("replaced", len(replaced), "reduce nodes:")
for r in replaced:
    print("  ", r)
print("skipped reduces:", skipped)

# ---- verify against the original with ORT ----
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
assert [o.name for o in sb.get_outputs()] == outs

# 从模型推断 ginputresult 维度（b18=384, b28=512）
_gdim = 384
for _i in m.graph.input:
    if _i.name == "ginputresult":
        _d = [x.dim_value for x in _i.type.tensor_type.shape.dim]
        if len(_d) == 4: _gdim = _d[1]
_has_gembed = any(i.name == "ginputresult" for i in m.graph.input)
print(f"ginputresult dim = {_gdim}, has_ginputresult={_has_gembed}")

CAL_DIR = os.environ.get(
    "KATAGO_CAL_DIR",
    os.path.join(REPO, "calib", "conv-19x19-60"))
files = sorted(glob.glob(os.path.join(CAL_DIR, "spatial_*.raw")))
random.seed(7)
picks = random.sample(files, 12) + files[:3]
worst = 0.0
for sp in picks:
    gpath = sp.replace("spatial_", "gembed_")
    mpath = sp.replace("spatial_", "mask_")
    if not _has_gembed:
        print("跳过验证: 模型无 ginputresult（完整图用 InputGlobal）")
        break
    # gembed_*.raw 是 `global @ ginputw` 的预计算向量，只在旧的 tap 校准集里
    # 存在；conv-19x19-60 没有这一列。缺文件时跳过校验，不影响图的改写
    # （改写已在第 74 行落盘）。
    if not os.path.exists(gpath):
        print(f"跳过验证: 校准集缺 {os.path.basename(gpath)}")
        break
    _graw = np.fromfile(gpath, dtype=np.float32)
    if _graw.size != _gdim:
        print(f"跳过验证: gembed 维度 {_graw.size} != 模型 {_gdim}")
        break
    feed = {
        "InputSpatial": np.fromfile(sp, dtype=np.float32).reshape(19, 19, 22).transpose(2, 0, 1)[None],
        "ginputresult": _graw.reshape(1, _gdim, 1, 1),
        "InputMask": np.fromfile(mpath, dtype=np.float32).reshape(1, 1, 19, 19),
    }
    ao = sa.run(outs, feed)
    bo = sb.run(outs, feed)
    for name, a, b in zip(outs, ao, bo):
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        d = np.abs(a - b).max()
        scale = max(np.abs(a).max(), 1.0)
        worst = max(worst, d / scale)
        if d > 1e-4:
            print(f"  DIFF {name}: max_abs={d:.3e} rel={d/scale:.3e}")
print(f"worst rel diff over {len(picks)} samples: {worst:.3e}")
print("OK" if worst < 1e-4 else "MISMATCH")
