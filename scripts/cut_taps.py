# -*- coding: utf-8 -*-
"""cut_taps.py -- 按原版（zhizi b28）方案切图：把 norm_trunkfinal / act_trunkfinal
以及头部第一层卷积（conv1p、conv1g+biasg、value conv1）留在图内，输出三个 tap。

原版 dlc 的三个输出量程（int8 编码）：
    OutputOp   [1,19,19,64]   min -21.4  max 11.5     <- policy conv1p
    OutputOp_1 [1,19,19,64]   min -0.30  max 19.1     <- policy conv1g 后 biasg
    OutputOp_2 [1,19,19,128]  min -0.21  max 53.3     <- value conv1
对比我们在 trunk 原始输出处切图时的量程 [-1243.2, 763.2]（int8 步长 7.87），
差的正是这个边界——原版能跑纯 int8，靠的是切点，不是位宽。

用法： python cut_taps.py
输入： b18_gembed.onnx（已改接 ginputresult 的 trunk 图）
      b18_full.onnx （全图，用来取头部第一层卷积节点）
输出： b18_taps.onnx
"""
import argparse

import onnx
from onnx import helper

BASE = r"D:/DS/_tmp/b18_gembed.onnx"          # 已含 ginputresult 改接，输出 911
FULL = r"D:/DS/_tmp/b18_full.onnx"            # 全图，取头部节点
OUT = r"D:/DS/_tmp/b18_taps.onnx"

TRUNK = "model.blocks.17/911"
TAPS = [
    "model.policy_head.conv1p/918",           # policy 局部支路（pre gpbias）
    "model.policy_head.biasg/bias/921",       # policy 全局支路（conv1g 后 norm，pre MISH）
    "model.value_head.conv1/944",             # value 支路（pre bias1 norm）
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=BASE, help="trunk 图（已改接 ginputresult）")
    ap.add_argument("--full", default=FULL, help="dumponnx 导出的全图")
    ap.add_argument("--out", default=OUT, help="输出 tap 图")
    args = ap.parse_args()

    base = onnx.load(args.base)
    full = onnx.load(args.full)
    gb, gf = base.graph, full.graph

    have = {n.name for n in gb.node}
    inits = {t.name: t for t in gb.initializer}

    # 从 TRUNK 出发，前向 BFS 到三个 tap，收集需要嫁接的节点
    consumer = {}
    for n in gf.node:
        for i in n.input:
            consumer.setdefault(i, []).append(n)

    want = []
    seen_t, seen_n = set(), set()
    stack = [TRUNK]
    tapset = set(TAPS)
    while stack:
        t = stack.pop()
        if t in seen_t:
            continue
        seen_t.add(t)
        for n in consumer.get(t, []):
            if n.name in seen_n:
                continue
            # 只走通往 tap 的分支：节点任一输出若在 tap 之外被别的头部消费，则仍需要它
            seen_n.add(n.name)
            for o in n.output:
                if o in tapset:
                    continue
                stack.append(o)
            want.append(n)

    added_nodes, added_inits = [], 0
    for n in want:
        if n.name in have:                      # base 里已有（trunk 段）就跳过
            continue
        added_nodes.append(n)
        for i in n.input:
            if i in inits:
                continue
            t = next((t for t in gf.initializer if t.name == i), None)
            if t is not None:
                inits[i] = t
                gb.initializer.append(t)
                added_inits += 1

    # DFS 收集顺序是任意的，但转换器按节点顺序构建 IR，要求生产者先于消费者。
    # 全图本身是拓扑序，按其原始下标排序即可。
    order = {n.name: i for i, n in enumerate(gf.node)}
    added_nodes.sort(key=lambda n: order.get(n.name, 1 << 30))
    for n in added_nodes:
        gb.node.append(n)

    # 清空原输出，设为三个 tap（形状必须写死：留 None 会让转换器的 layout 变换
    # 把通道维推成错的 48，见 b18_taps_f32.dlc 第一次的输出表）
    del gb.output[:]
    shapes = {
        "model.policy_head.conv1p/918": [1, 19, 19, 48],
        "model.policy_head.biasg/bias/921": [1, 19, 19, 48],
        "model.value_head.conv1/944": [1, 19, 19, 48],
    }
    for name in TAPS:
        gb.output.append(helper.make_tensor_value_info(
            name, onnx.TensorProto.FLOAT, shapes[name]))

    onnx.save(base, args.out)
    print("saved", args.out)
    print("grafted nodes=%d  inits=%d  total nodes=%d" % (len(added_nodes), added_inits, len(gb.node)))
    print("inputs :", [i.name for i in gb.input])
    print("outputs:", [o.name for o in gb.output])


if __name__ == "__main__":
    main()
