"""Fold conv -> Mul(scale) -> Add(bias) into a single biased conv.

KataGo's block norm is applied as a separate elementwise pair after the conv:

    y = conv(x; W)              # W: [out, in, kh, kw], no bias
    t = y * scale               # scale: [1, out, 1, 1]
    z = t + bias                # bias:  [1, out, 1, 1]

Because conv is linear in W and scale is per-output-channel:

    conv(x; W * scale) + bias  ==  y * scale + bias

so the Mul and Add disappear entirely and the conv gains a bias. On the 20b
trunk that is 20 pairs = 40 elementwise nodes removed; our graph carries 108
ADD+MUL against the reference model's 87, and per-op cost is the only part of
the invoke gap left after everything else was measured and ruled out.

Guards (a fold that is only *mostly* true silently corrupts the net):
  * Conv output feeds the Mul and nothing else
  * Mul output feeds the Add and nothing else
  * scale and bias are constant initializers with matching channel counts
  * the Add's other input is also constant
Anything that fails is reported and left untouched.
"""
import onnx
from onnx import numpy_helper, helper, TensorProto
import numpy as np

import sys
SRC = sys.argv[1]
DST = sys.argv[2]
m = onnx.load(SRC)
g = m.graph

init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
prod = {}
for n in g.node:
    for o in n.output:
        prod[o] = n
cons = {}
for n in g.node:
    for i, x in enumerate(n.input):
        cons.setdefault(x, []).append((n, i))


def only_consumer(out_name, node):
    """True if `node` is the sole consumer of out_name."""
    users = cons.get(out_name, [])
    return len(users) == 1 and users[0][0] is node


folded = []
skipped = []

for mul in list(g.node):
    if mul.op_type != "Mul" or len(mul.input) < 2:
        continue
    src, scl = mul.input[0], mul.input[1]
    if scl not in init:
        continue
    conv = prod.get(src)
    if conv is None or conv.op_type != "Conv":
        continue
    if not only_consumer(conv.output[0], mul):
        skipped.append((mul.name, "conv output has other consumers"))
        continue
    if len(conv.input) != 2:
        skipped.append((mul.name, "conv already has bias"))
        continue

    # the Add that consumes this Mul
    adds = [u for u, _ in cons.get(mul.output[0], []) if u.op_type == "Add" and len(u.input) >= 2]
    if len(adds) != 1:
        skipped.append((mul.name, "Mul feeds %d Adds" % len(adds)))
        continue
    add = adds[0]
    if not only_consumer(mul.output[0], add):
        skipped.append((mul.name, "Mul output has other consumers"))
        continue

    k = 0 if add.input[1] == mul.output[0] else 1
    bias_name = add.input[k]
    if bias_name not in init:
        skipped.append((mul.name, "Add bias is not constant"))
        continue

    W = init[conv.input[1]]
    S = init[scl]
    B = init[bias_name]
    if W.ndim != 4 or S.size != W.shape[0] or B.size != W.shape[0]:
        skipped.append((mul.name, "shape mismatch W%s S%s B%s"
                        % (W.shape, S.shape, B.shape)))
        continue

    out_ch = W.shape[0]
    new_W = W * S.reshape(out_ch, 1, 1, 1)
    new_B = B.reshape(out_ch).astype(np.float32)

    w_name = conv.input[1] + ".folded"
    b_name = conv.input[1] + ".foldbias"
    while any(i.name == w_name for i in g.initializer):
        w_name += "_"
    while any(i.name == b_name for i in g.initializer):
        b_name += "_"
    g.initializer.append(numpy_helper.from_array(new_W.astype(np.float32), w_name))
    g.initializer.append(numpy_helper.from_array(new_B, b_name))

    # rewire: everyone who used the Add's output now uses the Conv's output
    old_out = add.output[0]
    new_out = conv.output[0]
    for n2 in g.node:
        for j, x in enumerate(n2.input):
            if x == old_out:
                n2.input[j] = new_out
    for oi, o in enumerate(g.output):
        if o.name == old_out:
            g.output[oi].name = new_out

    conv.input[1] = w_name
    conv.input.append(b_name)
    folded.append((conv.name, out_ch))

# drop the now-dead Mul/Add nodes. A node whose output is the graph output has
# no consumers either, so graph outputs must be excluded explicitly -- otherwise
# the final trunk tensor gets deleted and the checker reports
# "Graph output ... is not an output of any node".
graph_out = {o.name for o in g.output}
all_inputs = {i for n2 in g.node for i in n2.input}
dead_names = set()
for n in g.node:
    if n.op_type in ("Mul", "Add"):
        if any(o in graph_out for o in n.output):
            continue
        if not any(x in all_inputs for x in n.output):
            dead_names.add(n.name)

final = [n for n in g.node if n.name not in dead_names]
removed = len(g.node) - len(final)
del g.node[:]
g.node.extend(final)

print("folded %d norm(s):" % len(folded))
for f in folded:
    print("   %-24s out_ch=%d" % f)
if skipped:
    print("skipped %d:" % len(skipped))
    for s in skipped:
        print("   %-24s %s" % s)
print("removed %d dead Mul/Add nodes; graph now %d nodes" % (removed, len(final)))

onnx.checker.check_model(m)
onnx.save(m, DST)
print("wrote", DST)
