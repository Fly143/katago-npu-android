#!/usr/bin/env python3
"""onnx_to_tf_pb.py -- 把 tap-split ONNX 转成 QAIRT 可用的 TF frozen graph (.pb)。

这是 TF 直转路径的关键一步。直接用 onnx2tf 生成的 saved_model 给 QAIRT 会失败，
原因有三（全部在本脚本里解决）：

  1. onnx2tf 的 saved_model 把计算逻辑包在 FunctionDef 里，graph_def 只剩
     Placeholder。QAIRT 只读 graph_def，看不到计算节点。
     -> 用 convert_variables_to_constants_v2 展开成扁平图。

  2. QAIRT 的 TF 转换器不支持 Softplus（Mish 的标准分解是 Softplus + Tanh）。
     -> 把 Softplus 改写成 Log(1 + Exp(x))。

  3. 节点名不匹配：onnx2tf 把 biasg 的 Conv 命名成 tf.nn.convolution_120，
     引擎按 "conv1g" 识别 tap；输入节点名是小写，引擎要求 InputSpatial/InputMask。
     -> 重命名输入节点 + 三个 tap 输出节点（OUTP1/OUTG1/OUTV1）。

用法：
  python scripts/onnx_to_tf_pb.py --onnx <taps_pool_c.onnx> --out <frozen.pb> \
      [--cal-dir <calib_set>] [--n-calib 50]

产物：frozen.pb（QAIRT 的 snpe-tensorflow-to-dlc 可直接读）
"""
import argparse
import glob
import os
import tempfile

import numpy as np
import onnx
import tensorflow as tf
from tensorflow.core.framework import node_def_pb2, types_pb2
from tensorflow.python.framework import convert_to_constants


def build_cal_npy(cal_dir, n, tmp_dir):
    """从校准集生成 onnx2tf 需要的 .npy 输入样本。"""
    sp = sorted(glob.glob(os.path.join(cal_dir, "spatial_*.raw")))[:n]
    mk = sorted(glob.glob(os.path.join(cal_dir, "mask_*.raw")))[:n]
    ge = sorted(glob.glob(os.path.join(cal_dir, "gembed_*.raw")))[:n]
    if not (len(sp) and len(mk) and len(ge)):
        raise SystemExit(f"校准集不完整: sp={len(sp)} mk={len(mk)} ge={len(ge)}")
    m = min(len(sp), len(mk), len(ge))

    def load(files, shape):
        return np.stack([np.fromfile(f, dtype=np.float32).reshape(shape) for f in files[:m]])

    S = load(sp, (19, 19, 22))
    M = load(mk, (19, 19, 1))
    G = load(ge, (1, 1, 1, 384))
    paths = {}
    for name, arr in (("sp", S), ("mk", M), ("gl", G)):
        p = os.path.join(tmp_dir, f"{name}_t.npy")
        np.save(p, arr)
        paths[name] = p
    return paths, m


def rename_onnx_outputs(onnx_path, tmp_dir):
    """把三个 tap 输出节点改名，让 onnx2tf 生成的 TF 节点名能被引擎识别。

    ONNX 里三个输出是：
      model.policy_head.conv1p            (Conv)  -> 含 conv1p，引擎认
      model.value_head.conv1              (Conv)  -> 含 value_head，引擎认
      model.policy_head.biasg/bias        (Add)   -> 不含 conv1g，引擎不认
    只改第三个。
    """
    m = onnx.load(onnx_path, load_external_data=False)
    renamed = 0
    for n in m.graph.node:
        if n.name == "model.policy_head.biasg/bias":
            n.name = "model.policy_head.conv1g"
            renamed += 1
    out = os.path.join(tmp_dir, "renamed.onnx")
    onnx.save(m, out)
    print(f"  改名 {renamed} 个")
    return out


def onnx_to_saved_model(onnx_path, out_dir, cal):
    """onnx2tf 转换（带 -cind 指定输入范围，保证数值精度）。"""
    import subprocess
    import sys

    # onnx2tf 需要独立的 Python 环境（venv-quant 装了 onnx2tf + TF 2.21）
    py = os.environ.get("ONNX2TF_PY", sys.executable)
    cmd = [py, "-m", "onnx2tf", "-i", onnx_path, "-o", out_dir]
    if cal is not None:
        cmd += ["-cind", "InputSpatial", cal["sp"], "0.0", "1.0",
                "-cind", "InputMask", cal["mk"], "0.0", "1.0",
                "-cind", "ginputresult", cal["gl"], "0.0", "1.0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    pb = os.path.join(out_dir, "saved_model.pb")
    if not os.path.exists(pb):
        raise SystemExit("onnx2tf 转换失败:\n" + (r.stdout or "")[-1500:] + (r.stderr or "")[-1500:])
    return pb


def freeze(saved_model_dir):
    """展开 FunctionDef，得到扁平 GraphDef。"""
    m = tf.saved_model.load(saved_model_dir)
    sig = m.signatures["serving_default"]
    frozen = convert_to_constants.convert_variables_to_constants_v2(sig)
    return frozen.graph.as_graph_def()


def replace_softplus(gd):
    """Softplus(x) -> Log(1 + Exp(x))，QAIRT 不认 Softplus op。"""
    def mk(op, name, inputs, with_t=True):
        n = node_def_pb2.NodeDef()
        n.op = op
        n.name = name
        for x in inputs:
            n.input.append(x)
        if with_t:
            n.attr["T"].type = types_pb2.DT_FLOAT
        return n

    out = []
    replaced = 0
    for n in gd.node:
        if n.op != "Softplus":
            out.append(n)
            continue
        base = n.name[: -len("/Softplus")]
        x = n.input[0]
        out.append(mk("Exp", base + "/exp", [x]))
        c = node_def_pb2.NodeDef()
        c.op = "Const"
        c.name = base + "/one"
        t = c.attr["value"].tensor
        t.dtype = types_pb2.DT_FLOAT
        t.tensor_shape.dim.add().size = 1
        t.float_val.append(1.0)
        c.attr["dtype"].type = types_pb2.DT_FLOAT
        out.append(c)
        out.append(mk("AddV2", base + "/add1", [base + "/one", base + "/exp"]))
        out.append(mk("Log", base + "/log", [base + "/add1"]))
        replaced += 1

    for n in out:
        for i, x in enumerate(n.input):
            if x.endswith("/Softplus"):
                n.input[i] = x[: -len("/Softplus")] + "/log"
            elif x.lstrip("^").endswith("/Softplus"):
                n.input[i] = "^" + x.lstrip("^")[: -len("/Softplus")] + "/log"
    return out, replaced


def rename_nodes(nodes):
    """统一节点名，让 QAIRT 转换器和引擎都能识别。"""
    # 输入节点：QAIRT 需要 InputSpatial/InputMask，引擎按 "Mask" 匹配
    in_ren = {"inputspatial": "InputSpatial", "inputmask": "InputMask"}
    # 三个 tap 输出：引擎按 conv1p / conv1g / value_head 识别。
    # onnx2tf 不保留 ONNX 节点名（全变成 tf.nn.convolution_N），所以按结构特征找：
    #   conv1p  -> 名字里带 conv1p 的 Conv2D
    #   value   -> 名字里带 value_head 的 Conv2D
    #   biasg   -> 名字里带 biasg 的 Add（ONNX 里 biasg/bias 是 Add）
    # onnx2tf 不保留 ONNX 节点名，三个 tap 的输出节点在 TF 图里是
    #   PartitionedCall/Identity    -> conv1p  (已带 conv1p 名字)
    #   PartitionedCall/Identity_1  -> biasg   (名字丢失，需按结构找)
    #   PartitionedCall/Identity_2  -> value   (已带 value_head 名字)
    # 所以：先按名字改 conv1p/value，再从 Identity_1 反查 biasg。
    tap_ren = {}
    # 关键：QAIRT 的 --out_node 要指向**最终输出节点**（output/_24x），
    # 不是中间的 Identity。所以把三个 output/_24x 直接改成 OUTP1/OUTG1/OUTV1。
    # 对应关系（由 Identity 链确定）：
    #   output/_245 -> Identity   -> conv1p
    #   output/_246 -> Identity_1 -> biasg
    #   output/_247 -> Identity_2 -> value
    # QAIRT 的 --out_node 最终落到**实际计算节点**（Conv2D）上，
    # 所以要把计算节点改名，而不是 Identity / output/_24x。
    # 链路（以 biasg 为例）：
    #   convolution_120 (Conv2D) -> multiply_541 (Mul) -> biasg/bias/921/Add
    #   -> Identity_1 -> output/_246
    # 做法：从三个 Identity 反向 BFS，找到最近的计算节点（Conv2D / Add），改名。
    by_out = {}
    for n in nodes:
        for o in n.output if hasattr(n, "output") else []:
            by_out[o] = n
    # TF 里节点名就是它的输出张量名，所以直接用节点名做键。
    producer = {n.name: n for n in nodes}

    def find_compute(start_name, depth=6):
        """从 Identity 反向追，返回链上第一个 Conv2D 节点名。

        QAIRT 会把 biasg 的 Add 融进前面的 Conv2D，所以输出名取的是 Conv2D。
        因此这里只认 Conv2D（跳过 Mul/Add）。
        """
        cur = start_name
        for _ in range(depth):
            n = producer.get(cur)
            if n is None:
                return None
            if n.op == "Conv2D":
                return n.name
            # 继续往上追：用该节点的第一个输入
            if not n.input:
                return None
            cur = n.input[0].lstrip("^")
        return None

    ident_map = {"PartitionedCall/Identity": "PartitionedCall/OUTP1",
                 "PartitionedCall/Identity_1": "PartitionedCall/OUTG1",
                 "PartitionedCall/Identity_2": "PartitionedCall/OUTV1"}
    # 1) 计算节点改名（QAIRT 的 --out_node 最终落到这里）
    for n in nodes:
        if n.op == "Identity" and n.name in ident_map and n.input:
            tgt = find_compute(n.input[0])
            if tgt:
                tap_ren[tgt] = ident_map[n.name]

    ren = {**in_ren, **tap_ren}
    for n in nodes:
        if n.name in ren:
            n.name = ren[n.name]
        for i, x in enumerate(n.input):
            base = x.lstrip("^")
            if base in ren:
                n.input[i] = ("^" if x.startswith("^") else "") + ren[base]
    return ren


def strip_func_prefix(gd):
    """去掉 frozen 产生的 Func/ 命名空间前缀（否则节点引用断裂）。"""
    for n in gd.node:
        if n.name.startswith("Func/"):
            n.name = n.name[5:]
        for i, x in enumerate(n.input):
            if x.startswith("Func/"):
                n.input[i] = x[5:]
            elif x.startswith("^Func/"):
                n.input[i] = "^" + x[6:]


def add_out_transpose(nodes):
    """给 OUTP1/OUTG1/OUTV1 加 Identity + NHWC->NCHW transpose。

    顺序（避免环）：
      1. 原节点改名（OUTP1 -> OUTP1_nhwc）
      2. 其他节点引用改成 OUTP1_nchw
      3. 加 Identity（OUTP1_nhwc -> OUTP1_id）—— 阻断 QAIRT 把 Add 融进 Conv（否则 bias 丢）
      4. 加 transpose（OUTP1_id -> OUTP1_nchw）
    """
    for name in ("PartitionedCall/OUTP1", "PartitionedCall/OUTG1", "PartitionedCall/OUTV1"):
        src = next((n for n in nodes if n.name == name), None)
        if src is None:
            continue
        renamed = name + "_nhwc"
        idn = name + "_id"
        tname = name + "_nchw"

        # 1. 原节点改名
        src.name = renamed
        # 2. 其他节点引用改成 tname（Identity/transpose 还没加入）
        for n in nodes:
            for i, x in enumerate(n.input):
                if x == name:
                    n.input[i] = tname
                elif x == "^" + name:
                    n.input[i] = "^" + tname
        # 3. Identity（阻断融合）
        idop = node_def_pb2.NodeDef()
        idop.op = "Identity"
        idop.name = idn
        idop.input.append(renamed)
        idop.attr["T"].type = types_pb2.DT_FLOAT
        nodes.append(idop)
        # 4. shape const（Reshape 用）
        c = node_def_pb2.NodeDef()
        c.op = "Const"
        c.name = tname + "_shape"
        tt = c.attr["value"].tensor
        tt.dtype = types_pb2.DT_INT32
        tt.tensor_shape.dim.add().size = 4
        # 从原输出的元素数推 NCHW shape
        # OUTP1: [1,1,19,19], OUTG1: [1,1,1,1], OUTV1: [1,3,1,1]
        if "OUTP1" in name:
            dims = [1, 1, 19, 19]
        elif "OUTG1" in name:
            dims = [1, 1, 1, 1]
        else:
            dims = [1, 3, 1, 1]
        for v in dims:
            tt.int_val.append(v)
        c.attr["dtype"].type = types_pb2.DT_INT32
        nodes.append(c)
        # 5. Reshape（元素数不变，只改视图）
        t = node_def_pb2.NodeDef()
        t.op = "Reshape"
        t.name = tname
        t.input.append(idn)
        t.input.append(tname + "_shape")
        t.attr["T"].type = types_pb2.DT_FLOAT
        t.attr["Tshape"].type = types_pb2.DT_INT32
        nodes.append(t)


def add_nchw_transpose(nodes):
    """在 InputSpatial/InputMask 前加 transpose（NCHW -> NHWC）。

    tflite 后端按 NCHW 喂数据，但 onnx2tf 生成的图是 NHWC。
    """
    for nhwc_name, nchw_name, dims in (
            ("InputSpatial", "InputSpatialNCHW", [1, 22, 19, 19]),
            ("InputMask", "InputMaskNCHW", [1, 1, 19, 19])):
        tname = nhwc_name + "_t"
        for n in nodes:
            for i, x in enumerate(n.input):
                if x == nhwc_name:
                    n.input[i] = tname
        # 删掉原来的 placeholder（已被 transpose 替代，留着会变成游离节点，
        # TFLiteConverter 报 "'tf.Placeholder' op is neither a custom op nor a flex op"）
        nodes[:] = [n for n in nodes if not (n.op == "Placeholder" and n.name == nhwc_name)]
        p = node_def_pb2.NodeDef()
        p.op = "Placeholder"
        p.name = nchw_name
        for d in dims:
            p.attr["shape"].shape.dim.add().size = d
        p.attr["dtype"].type = types_pb2.DT_FLOAT
        nodes.append(p)
        c = node_def_pb2.NodeDef()
        c.op = "Const"
        c.name = tname + "_perm"
        tt = c.attr["value"].tensor
        tt.dtype = types_pb2.DT_INT32
        tt.tensor_shape.dim.add().size = 4
        for v in [0, 2, 3, 1]:
            tt.int_val.append(v)
        c.attr["dtype"].type = types_pb2.DT_INT32
        nodes.append(c)
        t = node_def_pb2.NodeDef()
        t.op = "Transpose"
        t.name = tname
        t.input.append(nchw_name)
        t.input.append(tname + "_perm")
        t.attr["T"].type = types_pb2.DT_FLOAT
        t.attr["Tperm"].type = types_pb2.DT_INT32
        nodes.append(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, help="tap-split 的最终 ONNX")
    ap.add_argument("--out", required=True, help="输出 .pb")
    ap.add_argument("--cal-dir", default="", help="校准集目录（含 spatial_/mask_/gembed_ raw）")
    ap.add_argument("--n-calib", type=int, default=50)
    ap.add_argument("--out-transpose", action="store_true",
                    help="输出加 NHWC->NCHW transpose（b10/b15/b20 旧架构需要）")
    ap.add_argument("--nhwc-input", action="store_true",
                    help="生成 NCHW 输入 + transpose（tflite 用；DLC 不需要）")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="onnx2tf_")
    if args.cal_dir:
        cal, n = build_cal_npy(args.cal_dir, args.n_calib, tmp)
        print(f"校准样本: {n} 组")
    else:
        cal = None
        print("无校准集，用默认输入范围")

    # 先在 ONNX 层面把三个 tap 输出改成引擎认识的名字。
    # onnx2tf 会保留 ONNX 的节点名，这样 TF 图里就有 conv1p/conv1g/value_head。
    print("重命名 ONNX 输出节点...")
    onnx_path = rename_onnx_outputs(args.onnx, tmp)

    sm_dir = os.path.join(tmp, "sm")
    print("onnx2tf 转换中...")
    onnx_to_saved_model(onnx_path, sm_dir, cal)

    print("展开 FunctionDef...")
    gd = freeze(sm_dir)
    print(f"  节点数: {len(gd.node)}")

    print("去掉 Func/ 前缀...")
    strip_func_prefix(gd)

    print("替换 Softplus...")
    nodes, n_sp = replace_softplus(gd)
    print(f"  替换 {n_sp} 个")

    print("重命名节点...")
    ren = rename_nodes(nodes)
    print(f"  {len(ren)} 处")

    # 必须在 rename_nodes 之后：placeholder 这时才叫 InputSpatial/InputMask
    if args.nhwc_input:
        print("加 NCHW->NHWC transpose...")
        add_nchw_transpose(nodes)

    if args.out_transpose:
        print("加输出 transpose...")
        add_out_transpose(nodes)

    newgd = tf.compat.v1.GraphDef()
    newgd.node.extend(nodes)
    with open(args.out, "wb") as f:
        f.write(newgd.SerializeToString())
    print(f"saved {args.out}  nodes={len(newgd.node)}")


if __name__ == "__main__":
    main()
