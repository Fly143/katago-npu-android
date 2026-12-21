#!/usr/bin/env python3
"""rewire_global_input.py -- 把 ONNX 的 InputGlobal 改接成 ginputresult。

tap-split 方案里，全局嵌入（ginputw 的输出）由引擎在 CPU 上算好，通过
`ginputresult[384]` 喂进图。所以图里要：

  1. 删掉 `model.linear_global` 这个 Conv（它就是 ginputw 的投影）
  2. 把它的输出张量 `model.linear_global/15` 替换成图输入 `ginputresult`
  3. 从图输入里删掉 `InputGlobal`

这样图就变成「InputSpatial + InputMask + ginputresult」三输入，
`cut_taps.py` 才能在此基础上嫁接头部节点。

用法：
  python scripts/rewire_global_input.py --in b18_full.onnx --out b18_gembed.onnx

注意：本脚本假设 `model.linear_global` 的输出维度是 [1,384,1,1]（b18）。
b28 是 [1,512,1,1]，脚本会按实际输出形状设置 ginputresult 的维度。
"""
import argparse

import onnx
from onnx import helper, TensorProto

# 全局投影节点：b18/b28 叫 model.linear_global，b10/b15/b20 叫 ginputw
GLOBAL_CONV_CANDIDATES = ("model.linear_global", "ginputw")
NEW_INPUT = "ginputresult"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True, help="dumponnx 导出的全图")
    ap.add_argument("--out", dest="dst", required=True, help="输出（trunk + ginputresult）")
    args = ap.parse_args()

    m = onnx.load(args.src, load_external_data=False)
    g = m.graph

    # 1. 找全局投影 Conv（名字因架构而异），拿到它的输出名
    conv = next((n for n in g.node if n.name in GLOBAL_CONV_CANDIDATES), None)
    if conv is None:
        # 回退：找消费 InputGlobal 的 Conv
        conv = next((n for n in g.node
                     if n.op_type == "Conv" and "InputGlobal" in n.input), None)
    if conv is None:
        raise SystemExit(f"找不到全局投影节点（试过 {GLOBAL_CONV_CANDIDATES}）")
    conv_name = conv.name
    print(f"  全局投影节点: {conv_name}")
    out_tensor = conv.output[0]

    # 输出形状（决定 ginputresult 的维度）
    shape = None
    for vi in list(g.value_info) + list(g.output):
        if vi.name == out_tensor:
            shape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            break
    if shape is None:
        # 从 Conv 的权重推：W 是 [outC, inC, 1, 1]
        w = next((t for t in g.initializer if t.name == conv.input[1]), None)
        if w is None:
            raise SystemExit("无法确定 ginputresult 的维度")
        shape = [1, w.dims[0], 1, 1]

    # 2. 删掉这个 Conv
    keep = [n for n in g.node if n.name != conv_name]
    del g.node[:]
    g.node.extend(keep)

    # 3. 把所有引用 out_tensor 的地方改成 NEW_INPUT
    n_rewired = 0
    for n in g.node:
        for i, name in enumerate(n.input):
            if name == out_tensor:
                n.input[i] = NEW_INPUT
                n_rewired += 1

    # 4. 图输入：删掉 InputGlobal，加 ginputresult
    new_inputs = []
    for i in g.input:
        if i.name == "InputGlobal":
            continue
        new_inputs.append(i)
    new_inputs.append(helper.make_tensor_value_info(
        NEW_INPUT, TensorProto.FLOAT, shape))
    del g.input[:]
    g.input.extend(new_inputs)

    # 5. 删掉 ginputw 的权重（不再需要）
    w_name = conv.input[1]
    keep_init = [t for t in g.initializer if t.name != w_name]
    del g.initializer[:]
    g.initializer.extend(keep_init)

    onnx.checker.check_model(m)
    onnx.save(m, args.dst)
    print(f"saved {args.dst}")
    print(f"  rewired {n_rewired} references to {NEW_INPUT}")
    print(f"  ginputresult shape: {shape}")
    print(f"  inputs : {[i.name for i in g.input]}")
    print(f"  outputs: {[o.name for o in g.output]}")


if __name__ == "__main__":
    main()
