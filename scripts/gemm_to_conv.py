"""Replace Gemm(InputGlobal[1,19], W[19,C]) with Conv(1x1) so QNN takes it.

QNN's TFLite delegate does not cover FULLY_CONNECTED; the reference model has
no FC op at all. A 1x1 conv over a 1x1 spatial map is numerically identical.
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

SRC, DST = sys.argv[1], sys.argv[2]
m = onnx.load(SRC, load_external_data=False)
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n

changed = 0
for n in list(g.node):
    if n.op_type != "Gemm":
        continue
    a, b = n.input[0], n.input[1]
    if b not in init:
        continue
    W = init[b]                       # [19, C]
    if W.ndim != 2:
        continue
    cin, cout = W.shape
    # NCHW view: [1, cin, 1, 1] -> conv 1x1 -> [1, cout, 1, 1]
    rs_in = n.name + "/rs_in"
    g.initializer.append(helper.make_tensor(rs_in, TensorProto.INT64, [4],
                                            np.array([1, cin, 1, 1], dtype=np.int64)))
    r1 = helper.make_node("Reshape", [a, rs_in], [n.name + "/x4"], name=n.name + "/r1")
    Wc = W.reshape(cout, cin, 1, 1).astype(np.float32)
    wname = b + ".conv"
    g.initializer.append(numpy_helper.from_array(Wc, wname))
    conv = helper.make_node("Conv", [n.name + "/x4", wname], [n.name + "/y4"],
                            name=n.name + "/conv", kernel_shape=[1, 1],
                            strides=[1, 1], pads=[0, 0, 0, 0])
    rs_out = n.name + "/rs_out"
    g.initializer.append(helper.make_tensor(rs_out, TensorProto.INT64, [2],
                                            np.array([1, cout], dtype=np.int64)))
    r2 = helper.make_node("Reshape", [n.name + "/y4", rs_out], [n.output[0]],
                          name=n.name + "/r2")
    idx = list(g.node).index(n)
    g.node.remove(n)
    for k, nn in enumerate([r1, conv, r2]):
        g.node.insert(idx + k, nn)
    changed += 1

onnx.checker.check_model(m)
onnx.save(m, DST)
print(f"converted {changed} Gemm -> Conv")
