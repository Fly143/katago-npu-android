#!/usr/bin/env python3
"""trunk_gembed.py -- 把 ONNX 全图改接成 tap-split 需要的 trunk 图。

tap-split 的图边界不在 `InputGlobal`，而在 `model.linear_global` 的**输出**：
`ginputw`（19 x cTrunk 的投影矩阵）在量化图之外、由引擎在 CPU 上用 float 算，
结果作为 `ginputresult` 喂进图。这样 komi 等全局特征不会经过 8-bit 输入窗口
（`snpebackend.cpp` 的 ginputresult 分支）。

图上就是一步替换：

    InputGlobal [1,19,1,1]
        └─> model.linear_global (Conv 1x1) ──> model.linear_global/NN  [1,cTrunk,1,1]
                                                      ↓
                                    trunk/initbias (Add) ← model.conv_spatial/NN

改成：

    ginputresult [1,cTrunk,1,1] ──> trunk/initbias (Add) ← model.conv_spatial/NN

同时删掉 `InputGlobal` 与 `model.linear_global.W`（图里不再需要）。

用法：
    python scripts/trunk_gembed.py --full b18_ns8.onnx --out b18_gembed.onnx

注意：本步只改接，不切 tap。之后还要 `cut_taps.py --base <本输出> --full <全图>`。
"""
import argparse

import onnx
from onnx import TensorProto, helper


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", required=True, help="dumponnx 导出的全图（skip-scale8）")
    ap.add_argument("--out", required=True, help="输出 trunk 图")
    args = ap.parse_args()

    m = onnx.load(args.full)
    g = m.graph

    # 1. 找到 linear_global：唯一消费 InputGlobal 的 Conv
    node = next((n for n in g.node if n.op_type == "Conv" and "InputGlobal" in n.input), None)
    if node is None:
        raise SystemExit("找不到消费 InputGlobal 的 Conv（model.linear_global）")
    tap = node.output[0]
    print(f"linear_global: {node.name}  output={tap}")

    # 2. 输出通道数从权重取：[oc, ic, 1, 1]
    w = next((t for t in g.initializer if t.name == node.input[1]), None)
    if w is None:
        raise SystemExit(f"找不到权重 {node.input[1]}")
    c_trunk = int(w.dims[0])
    print(f"cTrunk={c_trunk}")

    # 3. 删节点
    g.node.remove(node)

    # 4. 删 InputGlobal 输入
    for i in list(g.input):
        if i.name == "InputGlobal":
            g.input.remove(i)

    # 5. 加 ginputresult 输入（[1, cTrunk, 1, 1]，与 trunk/initbias 的另一路同形）
    #    统一命名为 `ginputresult`（后续 rewrite_* / build_t8pc 都按这个名字识别），
    #    并同步改写下游所有引用，否则会报 "Node input ... is not a graph input"。
    g.input.append(
        helper.make_tensor_value_info("ginputresult", TensorProto.FLOAT, [1, c_trunk, 1, 1])
    )
    renamed = 0
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == tap:
                n.input[i] = "ginputresult"
                renamed += 1
    print(f"renamed refs: {renamed}")

    # 6. 删掉不再使用的权重
    for t in list(g.initializer):
        if t.name == node.input[1]:
            g.initializer.remove(t)

    onnx.save(m, args.out)
    print("saved", args.out)
    print("inputs :", [i.name for i in g.input])
    print("outputs:", [o.name for o in g.output])


if __name__ == "__main__":
    main()
