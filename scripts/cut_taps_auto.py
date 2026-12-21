#!/usr/bin/env python3
"""cut_taps_auto.py -- 自动检测 tap 切点，通吃 b18 / b28 等不同头部结构。

b18 与 b28 的头部结构不同：

| 支路 | b18 | b28 |
| --- | --- | --- |
| policy 局部 | `model.policy_head.conv1p` | `model.policy_head.conv2p` |
| policy 全局 | `model.policy_head.biasg/bias` | `model.policy_head.linear_g` |
| value | `model.value_head.conv1` | `model.value_head.conv1` |

本脚本不硬编码名字，而是：
  1. 从 5 个输出节点反向 BFS，找公共祖先（= trunk 输出）
  2. 从 trunk 输出前向 BFS 到 3 个 tap 的第一层
  3. 把头部第一层嫁接进图，输出设为 3 个 tap

用法：
  python scripts/cut_taps_auto.py --base <trunk图> --full <全图> --out <输出>

其中 --base 是「trunk 图 + ginputresult 输入」（用 rewire_global_input.py +
export_trunk_onnx.py 生成），--full 是完整图。

输出：3 个 tap（policy 局部 / policy 全局 / value），形状按实际推断。
"""
import argparse

import onnx
from onnx import helper

# 5 个输出里，policy 局部 / policy 全局 / value 分别对应哪个输出
# （按名字特征匹配，不硬编码节点名）
# 三个 tap 的第一层节点（按名字特征匹配）
#   b18/b28（Mish 头部）: conv1p / conv1g / conv1
#   b10/b15/b20（旧架构）: p2/w / matmulpass / v3/b
TAP_NODE_FEATURES = {
    "p": ("policy_head.conv1p", "p2/w"),
    "g": ("policy_head.conv1g", "matmulpass"),
    "v": ("value_head.conv1", "v3/b"),
    # score 头：b18/b28 是 trunk 后的 linear，b10 是 sv3/b
    "s": ("model.score_head", "sv3/b"),
}


def build_index(g):
    producer = {}
    for n in g.node:
        for o in n.output:
            producer[o] = n
    return producer


def find_common_ancestor(g, names, depth=12):
    """从若干节点反向 BFS，返回第一个公共祖先（trunk 输出）。"""
    producer = build_index(g)

    # 每个输出反向 BFS，收集所有祖先（按层）
    def ancestors(x, d):
        levels = []
        cur = {x}
        for _ in range(d):
            nxt = set()
            for t in cur:
                n = producer.get(t)
                if n is None:
                    continue
                nxt.add(n.name)
                for i in n.input:
                    nxt.add(i)
            if not nxt:
                break
            levels.append(nxt)
            cur = nxt
        return levels

    chains = [ancestors(x, depth) for x in names]
    # 找第一个所有链都有的节点（从浅到深）
    for i in range(min(len(c) for c in chains)):
        common = set.intersection(*[c[i] for c in chains])
        # 只保留节点名（不是张量名）
        node_names = {x for x in common if x in {n.name for n in g.node}}
        if node_names:
            return sorted(node_names)[0]
    return None


def find_tap_nodes(g):
    """找 3 个 tap 的第一层节点（按名字特征）。"""
    taps = {}
    for key, feats in TAP_NODE_FEATURES.items():
        for n in g.node:
            if any(f == n.name or f in n.name for f in feats):
                taps[key] = n
                break
    return taps


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="trunk 图（已改接 ginputresult）")
    ap.add_argument("--full", required=True, help="完整图")
    ap.add_argument("--out", required=True, help="输出 tap 图")
    ap.add_argument("--trunk", default="", help="trunk 输出张量名（可选，默认自动检测）")
    args = ap.parse_args()

    base = onnx.load(args.base, load_external_data=False)
    full = onnx.load(args.full, load_external_data=False)
    try:
        full = onnx.shape_inference.infer_shapes(full)
    except Exception:
        pass
    gb, gf = base.graph, full.graph

    # 1. 找 trunk 输出：优先用 --trunk 参数
    trunk = None
    trunk_out = None
    if args.trunk:
        trunk_out = args.trunk
        for n in gf.node:
            if trunk_out in n.output:
                trunk = n.name
                break
        if trunk is None:
            raise SystemExit(f"--trunk {args.trunk} 不在图里")
    for n in (gf.node if trunk is None else []):
        nm = n.name
        if nm.startswith("trunk/tip/mask") or nm.startswith("model.act_trunkfinal"):
            # 取最深的那个（编号最大）
            if trunk is None:
                trunk = nm
                trunk_out = n.output[0]
            else:
                import re
                a = re.search(r"(\d+)$", nm)
                b = re.search(r"(\d+)$", trunk)
                if a and b and int(a.group(1)) > int(b.group(1)):
                    trunk = nm
                    trunk_out = n.output[0]
    if trunk is None:
        # 回退：用公共祖先
        out_names = [o.name for o in gf.output]
        trunk = find_common_ancestor(gf, out_names)
    if trunk is None:
        raise SystemExit("找不到 trunk 输出")
    print(f"trunk 输出: {trunk} -> {trunk_out}")

    # 2. 找 3 个 tap 的第一层
    taps = find_tap_nodes(gf)
    if len(taps) < 3:
        raise SystemExit(f"只找到 {len(taps)} 个 tap: {list(taps)}")
    print("tap 节点:")
    for k, n in taps.items():
        print(f"  {k}: {n.name} ({n.op_type})")

    # 3. 从 trunk 输出前向 BFS 到 3 个 tap，收集需要嫁接的节点
    consumer = {}
    for n in gf.node:
        for i in n.input:
            consumer.setdefault(i, []).append(n)

    tapset = {n.output[0] for n in taps.values()}
    want = []
    seen_t, seen_n = set(), set()
    stack = [trunk_out]
    while stack:
        t = stack.pop()
        if t in seen_t:
            continue
        seen_t.add(t)
        for n in consumer.get(t, []):
            if n.name in seen_n:
                continue
            seen_n.add(n.name)
            for o in n.output:
                if o in tapset:
                    continue
                stack.append(o)
            want.append(n)

    # 补充：所有 InputMask* 节点（mask 变换链：scalemul/centershift/scale/
    # centersquare/quadmul/quad）以及直接消费 InputMask 的节点。
    # 它们不在 trunk->tap 的主链上，但被 tap 支路引用。
    for n in gf.node:
        if (n.name.startswith("InputMask") or "InputMask" in n.input) and n.name not in seen_n:
            seen_n.add(n.name)
            want.append(n)
            # 递归收集它们的输入链
            stack2 = [x for x in n.input if x != "InputMask"]
            while stack2:
                t = stack2.pop()
                p2 = producer.get(t) if 'producer' in dir() else None
                if p2 is None:
                    for m in gf.node:
                        if t in m.output:
                            p2 = m
                            break
                if p2 is not None and p2.name not in seen_n:
                    seen_n.add(p2.name)
                    want.append(p2)
                    stack2.extend([x for x in p2.input if x != "InputMask"])

    have = {n.name for n in gb.node}
    inits = {t.name: t for t in gb.initializer}
    added, added_inits = [], 0
    for n in want:
        if n.name in have:
            continue
        added.append(n)
        for x in n.input:
            if x in inits:
                continue
            t = next((t for t in gf.initializer if t.name == x), None)
            if t is not None:
                inits[x] = t
                gb.initializer.append(t)
                added_inits += 1

    order = {n.name: i for i, n in enumerate(gf.node)}
    added.sort(key=lambda n: order.get(n.name, 1 << 30))
    for n in added:
        gb.node.append(n)
    # 关键：合并后按全图原始下标重排，保证生产者先于消费者
    gb.node.sort(key=lambda n: order.get(n.name, 1 << 30))

    # 4. 输出设为 3 个 tap（形状按实际推断）
    del gb.output[:]
    for k, n in taps.items():
        o = n.output[0]
        vi = next((v for v in gf.value_info if v.name == o), None)
        if vi is not None:
            shape = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        else:
            shape = None
        if shape is None:
            raise SystemExit(f"无法推断 {o} 的形状")
        gb.output.append(helper.make_tensor_value_info(o, onnx.TensorProto.FLOAT, shape))

    onnx.save(base, args.out)
    print(f"saved {args.out}")
    print(f"  grafted={len(added)} inits={added_inits} total={len(gb.node)}")
    print(f"  inputs : {[i.name for i in gb.input]}")
    print(f"  outputs: {[o.name for o in gb.output]}")


if __name__ == "__main__":
    main()
