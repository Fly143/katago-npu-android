# -*- coding: utf-8 -*-
"""cut_taps.py -- 按原版（zhizi b28）方案切图：把 norm_trunkfinal / act_trunkfinal
以及头部第一层卷积（conv1p、conv1g+biasg、value conv1）留在图内，输出三个 tap。

原版 dlc 的三个输出量程（int8 编码）：
    OutputOp   [1,19,19,64]   min -21.4  max 11.5     <- policy conv1p
    OutputOp_1 [1,19,19,64]   min -0.30  max 19.1     <- policy conv1g 后 biasg
    OutputOp_2 [1,19,19,128]  min -0.21  max 53.3     <- value conv1
对比我们在 trunk 原始输出处切图时的量程 [-1243.2, 763.2]（int8 步长 7.87），
差的正是这个边界——原版能跑纯 int8，靠的是切点，不是位宽。

用法： python scripts/cut_taps.py --base <trunk图> --full <全图> --out <输出>
输入： --base 已改接 ginputresult 的 trunk 图
      --full  dumponnx 导出的全图（用来取头部第一层卷积节点）
输出： --out  tap 图
"""
import argparse

import onnx
from onnx import helper

# 节点名带 ONNX 节点 id，b18 与 b28 不同（blocks 数与 id 都变），用参数覆盖。
# 默认值是 b18；b28 传 --trunk / --taps，见仓库文档 §2.3。
DEFAULT_TRUNK = "model.blocks.17/911"
DEFAULT_TAPS = "model.policy_head.conv1p/918,model.policy_head.biasg/bias/921,model.value_head.conv1/944"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="trunk 图（已改接 ginputresult）")
    ap.add_argument("--full", required=True, help="dumponnx 导出的全图")
    ap.add_argument("--out", required=True, help="输出 tap 图")
    ap.add_argument("--trunk", default=DEFAULT_TRUNK,
                    help=f"trunk 末端张量名（默认 {DEFAULT_TRUNK}）")
    ap.add_argument("--taps", default=DEFAULT_TAPS,
                    help="逗号分隔的三个 tap 张量名（默认 b18）")
    args = ap.parse_args()

    TRUNK = args.trunk
    TAPS = [t.strip() for t in args.taps.split(",") if t.strip()]
    if len(TAPS) != 3:
        raise SystemExit(f"--taps 需要恰好 3 个，收到 {len(TAPS)}")
    print(f"trunk={TRUNK}")
    print(f"taps={TAPS}")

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
    # 通道数从图里推断，不写死：b18 是 48/48/48，b28 是 64/64/128。
    # 不用 shape inference —— 291 MB 的 b28 图上它跑不出中间张量的形状。
    # 直接看生产者：Conv 取权重的 oc；Add（biasg）取 bias initializer 的长度。
    prod = {o: n for n in gf.node for o in n.output}
    inits = {i.name: i for i in gf.initializer}
    shapes = {}
    for t in TAPS:
        n = prod.get(t)
        if n is None:
            raise SystemExit(f"{t} 在全图里没有生产者")
        # 沿第一个输入往上游追，直到遇到带权重的 Conv，取它的 oc。
        # biasg 是 Add（bias 可能是 Constant 而不是 initializer），所以不能只看
        # 生产者本身；conv1p / value conv1 则一步就命中。
        oc = None
        cur, depth = n, 0
        while cur is not None and depth < 6:
            if cur.op_type == "Conv" and len(cur.input) > 1:
                w = inits.get(cur.input[1])
                if w is not None and len(w.dims) == 4:
                    oc = int(w.dims[0])
                    break
            nxt = None
            for inp in cur.input:
                p2 = prod.get(inp)
                if p2 is not None and p2.op_type not in ("Shape", "Constant"):
                    nxt = p2
                    break
            cur, depth = nxt, depth + 1
        if oc is None:
            raise SystemExit(f"无法推断 {t} 的通道数（生产者 {n.op_type} {n.name}）")
        shapes[t] = [1, 19, 19, oc]
        print(f"  tap {t}: {oc} 通道（生产者 {n.op_type}）")
    print("tap shapes:", shapes)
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
