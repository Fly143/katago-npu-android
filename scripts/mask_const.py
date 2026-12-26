"""Fold mask_sum sqrt/div to constants (19x19 full board => mask_sum == 361).

Same trick as the b18 v6 rewrite: the mask is all-ones on a full board, so
  sqrt(mask_sum) = 19,  1/mask_sum = 1/361
are compile-time constants. Feeding them as inputs instead made the quantiser
give them one shared range (19 vs 0.0028 -- 7000x apart), which destroyed
accuracy.
"""
import sys
import numpy as np
import onnx
from onnx import numpy_helper, helper, TensorProto

SRC, DST = sys.argv[1], sys.argv[2]
BOARD = int(sys.argv[3]) if len(sys.argv) > 3 else 19
AREA = float(BOARD * BOARD)
m = onnx.load(SRC, load_external_data=False)
g = m.graph
SUM = "InputMask/sum/0"
SQRT_V = float(BOARD)
INV_V = 1.0 / AREA

sqrt_node = next((n for n in g.node if n.op_type == "Sqrt" and n.input[0] == SUM), None)
if sqrt_node is None:
    raise SystemExit("no Sqrt(mask_sum)")
sqrt_out = sqrt_node.output[0]
div_nodes = [n for n in g.node if n.op_type == "Div" and SUM in n.input]
if not div_nodes:
    raise SystemExit("no Div by mask_sum")

g.initializer.append(helper.make_tensor("mask_sqrt_c", TensorProto.FLOAT, [1], [SQRT_V]))
g.initializer.append(helper.make_tensor("mask_inv_c", TensorProto.FLOAT, [1], [INV_V]))

new_nodes = []
for n in g.node:
    if n is sqrt_node:
        continue
    if n.op_type == "Div" and SUM in n.input:
        k = 0 if n.input[0] == SUM else 1
        other = n.input[1 - k]
        new_nodes.append(helper.make_node("Mul", [other, "mask_inv_c"], n.output,
                                          name=n.name + "/mul"))
        continue
    new_nodes.append(n)

for n in new_nodes:
    for j, x in enumerate(n.input):
        if x == sqrt_out:
            n.input[j] = "mask_sqrt_c"
for oi, o in enumerate(g.output):
    if o.name == sqrt_out:
        g.output[oi].name = "mask_sqrt_c"

del g.node[:]
g.node.extend(new_nodes)
onnx.checker.check_model(m)
onnx.save(m, DST)
print(f"folded sqrt/div to constants; {len(div_nodes)} Div -> Mul")
