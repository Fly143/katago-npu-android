#!/usr/bin/env python3
"""onnx_to_tflite.py -- 完整图 ONNX 转 int8 tflite（TF 直转路径）。

与 onnx_to_tf_pb.py（DLC 路径）的区别：产物是 .tflite，不是 .dlc。

流程：
  ONNX -> onnx2tf saved_model -> freeze -> .pb -> TFLiteConverter -> int8 tflite

关键点：
  1. 输入是 NCHW（引擎按 NCHW 喂），但 onnx2tf 生成 NHWC 图。
     在 frozen graph 里加 transpose（NCHW -> NHWC），让 tflite 直接接受 NCHW。
  2. 校准数据必须与推理时一致（用引擎 KATAGO_DUMP_INPUTS 采集的 spatial/mask/gembed）。

用法：
  python scripts/onnx_to_tflite.py --onnx <full_gembed.onnx> --out <model.tflite> \\
      --cal-dir <采集目录> [--n-calib 500]

  校准目录里应有：spatial_*.raw mask_*.raw gembed_*.raw（一一对应）
"""
import argparse
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import tensorflow as tf
from tensorflow.core.framework import node_def_pb2, types_pb2
from tensorflow.python.framework import convert_to_constants


def build_cal_npy(cal_dir, n, tmp):
    sp = sorted(glob.glob(os.path.join(cal_dir, "spatial_*.raw")))[:n]
    mk = sorted(glob.glob(os.path.join(cal_dir, "mask_*.raw")))[:n]
    ge = sorted(glob.glob(os.path.join(cal_dir, "gembed_*.raw")))[:n]
    if not (len(sp) and len(mk) and len(ge)):
        raise SystemExit(f"校准集不完整: sp={len(sp)} mk={len(mk)} ge={len(ge)}")
    m = min(len(sp), len(mk), len(ge))

    def load(fs, shape):
        return np.stack([np.fromfile(f, dtype=np.float32).reshape(shape) for f in fs[:m]])

    S = load(sp, (19, 19, 22))
    M = load(mk, (19, 19, 1))
    G = load(ge, (1, 1, 1, -1)) if False else np.stack(
        [np.fromfile(f, dtype=np.float32).reshape(1, 1, 1, -1) for f in ge[:m]])
    paths = {}
    for name, arr in (("sp", S), ("mk", M), ("gl", G)):
        p = os.path.join(tmp, f"{name}_t.npy")
        np.save(p, arr)
        paths[name] = p
    return paths, m


def onnx_to_saved_model(onnx_path, out_dir, cal):
    py = os.environ.get("ONNX2TF_PY", sys.executable)
    cmd = [py, "-m", "onnx2tf", "-i", onnx_path, "-o", out_dir]
    if cal is not None:
        cmd += ["-cind", "InputSpatial", cal["sp"], "0.0", "1.0",
                "-cind", "InputMask", cal["mk"], "0.0", "1.0",
                "-cind", "ginputresult", cal["gl"], "0.0", "1.0"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    pb = os.path.join(out_dir, "saved_model.pb")
    if not os.path.exists(pb):
        raise SystemExit("onnx2tf failed:\n" + (r.stdout or "")[-1200:])
    return pb


def freeze(sm_dir):
    m = tf.saved_model.load(sm_dir)
    sig = m.signatures["serving_default"]
    frozen = convert_to_constants.convert_variables_to_constants_v2(sig)
    return frozen.graph.as_graph_def()


def replace_softplus(gd):
    def mk(op, name, inp):
        n = node_def_pb2.NodeDef()
        n.op = op
        n.name = name
        for x in inp:
            n.input.append(x)
        n.attr["T"].type = types_pb2.DT_FLOAT
        return n

    out, replaced = [], 0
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


def rename_and_transpose(nodes, cal):
    """输入改名 + 加 NCHW->NHWC transpose + 输出改名。"""
    # 输入改名
    in_ren = {"inputspatial": "InputSpatial", "inputmask": "InputMask",
              "ginputresult": "ginputresult"}
    for n in nodes:
        if n.name in in_ren:
            n.name = in_ren[n.name]
        for i, x in enumerate(n.input):
            b = x.lstrip("^")
            if b in in_ren:
                n.input[i] = ("^" if x.startswith("^") else "") + in_ren[b]

    # 加 transpose：引擎传 NCHW，图内部是 NHWC
    # 做法：把 InputSpatial/InputMask 的消费者改指向 transpose 输出，
    # 新增 NCHW placeholder + Const(perm) + Transpose
    producer = {n.name: n for n in nodes}

    def add_transpose(nhwc_name, nchw_name, perm):
        tname = nhwc_name + "_t"
        for n in nodes:
            for i, x in enumerate(n.input):
                if x == nhwc_name:
                    n.input[i] = tname
        # NCHW placeholder
        p = node_def_pb2.NodeDef()
        p.op = "Placeholder"
        p.name = nchw_name
        shape = p.attr["shape"].shape
        dims = [1, 22, 19, 19] if "Spatial" in nchw_name else [1, 1, 19, 19]
        for d in dims:
            shape.dim.add().size = d
        p.attr["dtype"].type = types_pb2.DT_FLOAT
        nodes.append(p)
        # perm const
        c = node_def_pb2.NodeDef()
        c.op = "Const"
        c.name = tname + "_perm"
        tt = c.attr["value"].tensor
        tt.dtype = types_pb2.DT_INT32
        tt.tensor_shape.dim.add().size = 4
        for v in perm:
            tt.int_val.append(v)
        c.attr["dtype"].type = types_pb2.DT_INT32
        nodes.append(c)
        # transpose
        t = node_def_pb2.NodeDef()
        t.op = "Transpose"
        t.name = tname
        t.input.append(nchw_name)
        t.input.append(tname + "_perm")
        t.attr["T"].type = types_pb2.DT_FLOAT
        t.attr["Tperm"].type = types_pb2.DT_INT32
        nodes.append(t)

    add_transpose("InputSpatial", "InputSpatialNCHW", [0, 2, 3, 1])
    add_transpose("InputMask", "InputMaskNCHW", [0, 2, 3, 1])

    # 输出改名（5 个）
    ident_map = {
        "PartitionedCall/Identity": "OutputPolicyPass",
        "PartitionedCall/Identity_1": "OutputPolicy",
        "PartitionedCall/Identity_2": "OutputValue",
        "PartitionedCall/Identity_3": "OutputScoreValue",
        "PartitionedCall/Identity_4": "OutputOwnership",
    }
    # 输出改名 + 加 transpose（NHWC -> NCHW，引擎按 NCHW 读输出）
    for n in nodes:
        if n.op == "Identity" and n.name in ident_map:
            n.name = ident_map[n.name]
    for n in nodes:
        for i, x in enumerate(n.input):
            b = x.lstrip("^")
            if b in ident_map:
                n.input[i] = ("^" if x.startswith("^") else "") + ident_map[b]

    # 输出 transpose：OutputPolicy [1,19,19,1] -> [1,1,19,19]
    #                OutputValue [1,1,1,3] -> [1,3,1,1]
    #                OutputScoreValue [1,1,1,4] -> [1,4,1,1]
    #                OutputOwnership [1,19,19,1] -> [1,1,19,19]
    #                OutputPolicyPass [1,1,1,1] 不用转
    for out_name in ("OutputPolicy", "OutputValue", "OutputScoreValue", "OutputOwnership"):
        # 找这个输出节点，在它后面加 transpose
        src = next((n for n in nodes if n.name == out_name), None)
        if src is None:
            continue
        tname = out_name + "_nchw"
        c = node_def_pb2.NodeDef()
        c.op = "Const"
        c.name = tname + "_perm"
        tt = c.attr["value"].tensor
        tt.dtype = types_pb2.DT_INT32
        tt.tensor_shape.dim.add().size = 4
        for v in [0, 3, 1, 2]:
            tt.int_val.append(v)
        c.attr["dtype"].type = types_pb2.DT_INT32
        nodes.append(c)
        t = node_def_pb2.NodeDef()
        t.op = "Transpose"
        t.name = tname
        t.input.append(out_name)
        t.input.append(tname + "_perm")
        t.attr["T"].type = types_pb2.DT_FLOAT
        t.attr["Tperm"].type = types_pb2.DT_INT32
        nodes.append(t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--onnx", required=True, help="完整图 ONNX（已改接 ginputresult）")
    ap.add_argument("--out", required=True, help="输出 .tflite")
    ap.add_argument("--cal-dir", required=True, help="校准集目录（spatial/mask/gembed）")
    ap.add_argument("--n-calib", type=int, default=500)
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="onnx2tfl_")
    print("校准样本...")
    cal, n = build_cal_npy(args.cal_dir, args.n_calib, tmp)
    print(f"  {n} 组")

    print("onnx2tf...")
    sm = os.path.join(tmp, "sm")
    onnx_to_saved_model(args.onnx, sm, cal)

    print("freeze...")
    gd = freeze(sm)
    print(f"  {len(gd.node)} 节点")

    print("strip Func/...")
    for x in gd.node:
        if x.name.startswith("Func/"):
            x.name = x.name[5:]
        for i, v in enumerate(x.input):
            if v.startswith("Func/"):
                x.input[i] = v[5:]
            elif v.startswith("^Func/"):
                x.input[i] = "^" + v[6:]

    print("replace Softplus...")
    nodes, nsp = replace_softplus(gd)
    print(f"  {nsp} 个")

    print("rename + transpose...")
    rename_and_transpose(nodes, cal)

    newgd = tf.compat.v1.GraphDef()
    newgd.node.extend(nodes)
    pb = os.path.join(tmp, "frozen.pb")
    with open(pb, "wb") as f:
        f.write(newgd.SerializeToString())
    print(f"  frozen.pb: {len(newgd.node)} 节点")

    # 输出节点名
    outs = [n.name for n in newgd.node
            if n.op == "Identity" and n.name.startswith("Output")]
    # 输出转 NCHW 后的名字
    outs = [o if o == "OutputPolicyPass" else o + "_nchw" for o in outs]
    print(f"  outputs: {outs}")

    print("tflite 量化...")
    cdir = args.cal_dir

    def rep():
        sps = sorted(glob.glob(os.path.join(cdir, "spatial_*.raw")))
        mks = sorted(glob.glob(os.path.join(cdir, "mask_*.raw")))
        ges = sorted(glob.glob(os.path.join(cdir, "gembed_*.raw")))
        m = min(len(sps), len(mks), len(ges))
        for i in range(m):
            yield [np.fromfile(sps[i], dtype=np.float32).reshape(1, 22, 19, 19),
                   np.fromfile(mks[i], dtype=np.float32).reshape(1, 1, 19, 19),
                   np.fromfile(ges[i], dtype=np.float32).reshape(1, 1, 1, -1)]

    # ginputresult 维度从模型推断（b10=128, b18=384, b28=512）
    gdim = 384
    for n in newgd.node:
        if n.op == "Placeholder" and n.name == "ginputresult":
            gdim = n.attr["shape"].shape.dim[3].size
            break
    print(f"  ginputresult dim = {gdim}")

    conv = tf.compat.v1.lite.TFLiteConverter.from_frozen_graph(
        pb,
        input_arrays=["InputSpatialNCHW", "InputMaskNCHW", "ginputresult"],
        output_arrays=outs,
        input_shapes={"InputSpatialNCHW": [1, 22, 19, 19],
                      "InputMaskNCHW": [1, 1, 19, 19],
                      "ginputresult": [1, 1, 1, gdim]})
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.float32
    conv.inference_output_type = tf.float32
    t = conv.convert()
    with open(args.out, "wb") as f:
        f.write(t)
    print(f"saved {args.out} ({len(t)} bytes)")


if __name__ == "__main__":
    main()
