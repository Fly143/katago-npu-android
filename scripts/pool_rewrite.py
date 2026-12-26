"""Rewrite ReduceMean/ReduceMax over [2,3] as AveragePool/MaxPool (HTP-native).

ReduceMean(x, axes=[2,3], keepdims=1) -> AveragePool(x, kernel=19x19)
ReduceMax (x, axes=[2,3], keepdims=1) -> MaxPool   (x, kernel=19x19)
ReduceSum (x, axes=[2,3], keepdims=1) -> AveragePool * boardArea
"""
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

SRC, DST = sys.argv[1], sys.argv[2]
# 棋盘尺寸可由第 3 个参数覆盖（50 路模型必须传 50，否则 kernel 仍是 19x19）
BOARD = int(sys.argv[3]) if len(sys.argv) > 3 else 19
H = W = BOARD
AREA = BOARD * BOARD
m = onnx.load(SRC, load_external_data=False)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

def axes_of(n):
    if len(n.input) >= 2 and n.input[1] in init:
        return [int(v) for v in init[n.input[1]]]
    for a in n.attribute:
        if a.name == "axes":
            return list(a.ints)
    return None

def keepdims_of(n):
    for a in n.attribute:
        if a.name == "keepdims":
            return int(a.i)
    return 1

new_nodes = []
done = 0
for n in g.node:
    if n.op_type in ("ReduceMean", "ReduceMax", "ReduceSum") and axes_of(n) == [2, 3] and keepdims_of(n) == 1:
        x, out = n.input[0], n.output[0]
        if n.op_type == "ReduceMean":
            new_nodes.append(helper.make_node("AveragePool", [x], [out], name=n.name + "/ap",
                                              kernel_shape=[H, W], strides=[1, 1]))
            done += 1
            continue
        if n.op_type == "ReduceMax":
            new_nodes.append(helper.make_node("MaxPool", [x], [out], name=n.name + "/mp",
                                              kernel_shape=[H, W], strides=[1, 1]))
            done += 1
            continue
        # ReduceSum -> AveragePool * 361
        tmp = out + "/ap"
        new_nodes.append(helper.make_node("AveragePool", [x], [tmp], name=n.name + "/ap",
                                          kernel_shape=[H, W], strides=[1, 1]))
        c = n.name + "/k361"
        g.initializer.append(helper.make_tensor(c, TensorProto.FLOAT, [1, 1, 1, 1], [float(AREA)]))
        new_nodes.append(helper.make_node("Mul", [tmp, c], [out], name=n.name + "/mul"))
        done += 1
        continue
    new_nodes.append(n)

del g.node[:]
g.node.extend(new_nodes)
onnx.save(m, DST)
print(f"rewrote {done} reductions -> {DST}")
