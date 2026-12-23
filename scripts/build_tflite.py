#!/usr/bin/env python3
"""build_tflite.py -- 从官方 ONNX 一键构建 int8 .tflite（+ 可选 .bin.gz 存根）。

这是 `go/newfolder/3/` 里 b10/b15/b20/b40/b60 五个 tflite 的**唯一**构建入口。
整条链路已逐字节复现验证：对同一个源 ONNX，产物 md5 与 `3/` 完全一致。

流程（顺序不可换）：
    ONNX
      -> [flatten_global_input]  InputGlobal rank4 -> rank2（仅 b20 需要）
      -> fold_norm               把 Conv -> Mul(scale) -> Add(bias) 合成一个带偏置的 Conv
      -> pool_rewrite            ReduceMean/Max/Sum(axes=[2,3]) -> AveragePool/MaxPool
      -> mask_const              Sqrt(mask_sum)/Div(mask_sum) 折成常量 19 / 1/361
      -> onnx2tf -osd            ONNX -> SavedModel（NHWC）
      -> TFLiteConverter         SavedModel + 代表数据集 -> int8 tflite
      -> reorder_tflite_outputs  输出顺序改成引擎约定的 3,1,4,2,0
      -> make_stub（可选）        从官方模型生成 .bin.gz 存根

用法：
    # b10 / b15 / b60（InputGlobal 是 rank4，不要 flatten）
    python scripts/build_tflite.py \\
        --onnx  work/b10/kata1-b10c128-s1141046784-d204142634.onnx \\
        --out   out/kata1-b10c128-s1141046784-d204142634.tflite \\
        --cal-dir calib/cal_rep \\
        --stub  work/kata1-b10c128-s1141046784-d204142634.txt.gz

    # b40（额外要 --keep-shape-input，保住 InputGlobal 的 [1,19,1,1]）
    python scripts/build_tflite.py \\
        --onnx  work/b40/kata1-b40c256-s12860905472-d3197353276.onnx \\
        --out   out/kata1-b40c256-s12860905472-d3197353276.tflite \\
        --cal-dir calib/cal_rep --keep-shape-input InputGlobal

    # b20（InputGlobal 是 rank4，必须先 flatten 成 rank2；
    # --flatten-gemm 是为了逐字节复现 go/newfolder/3/）
    python scripts/build_tflite.py \\
        --onnx  work/b20/kata1-b20c256x2-s5303129600-d1228401921.onnx \\
        --out   out/kata1-b20c256x2-s5303129600-d1228401921.tflite \\
        --cal-dir calib/cal_rep --flatten --flatten-gemm \\
        --stub  work/kata1-b20c256x2-s5303129600-d1228401921.bin.gz

    # 只跑到 tflite，不生成存根
    python scripts/build_tflite.py --onnx a.onnx --out b.tflite --cal-dir cal_rep

    # 已有图优化好的 ONNX，跳过前三步
    python scripts/build_tflite.py --onnx pre_optimized.onnx --out b.tflite \\
        --cal-dir cal_rep --skip-graph-opt

依赖：
    onnx, numpy, tensorflow==2.21.*, onnx2tf==1.28.*
    （`fetch-quant-tools.sh` 会建好 venv-quant 并装齐）

校准数据：
    `--cal-dir` 下需要三个 .npy：InputSpatial.npy / InputGlobal.npy / InputMask.npy。
    用 `scripts/collect_calib.sh` + `scripts/make_calib_gtp.py` 从引擎采集，
    或者直接用仓库自带的 `calib/cal_rep`。**校准集必须和推理时的输入布局一致**
    （InputSpatial 是 NCHW [N,22,19,19]，脚本内部会按需转 NHWC）。
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")

# 引擎约定的输出顺序（见 reorder_tflite_outputs.py）
DEFAULT_ORDER = "3,1,4,2,0"


def log(msg):
    print("[build_tflite] %s" % msg, flush=True)


def run(cmd, label, env=None):
    log("-> %s" % label)
    p = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    out = ((p.stdout or "") + (p.stderr or "")).strip()
    if p.returncode != 0:
        sys.stderr.write(out[-2000:] + "\n")
        raise SystemExit("步骤失败：%s (rc=%d)" % (label, p.returncode))
    # 只回显关键行，避免 onnx2tf 的几十行日志刷屏
    for line in out.splitlines():
        if any(k in line for k in ("folded", "rewrote", "removed", "wrote",
                                   "signature inputs", "fed shapes", "OK ",
                                   "saved", "new order", "current outputs")):
            log("   " + line)
    return out


def need(path, what):
    if not os.path.exists(path):
        raise SystemExit("找不到%s：%s" % (what, path))


def main():
    ap = argparse.ArgumentParser(
        description="从官方 ONNX 构建 int8 tflite（KataGo NPU 路线）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--onnx", required=True, help="官方 ONNX（dumponnx 导出）")
    ap.add_argument("--out", required=True, help="输出 .tflite 路径")
    ap.add_argument("--cal-dir", required=True,
                    help="校准数据目录（含 InputSpatial/InputGlobal/InputMask.npy）")
    ap.add_argument("--work", default=None,
                    help="中间产物目录（默认临时目录）")
    ap.add_argument("--flatten", action="store_true",
                    help="先跑 flatten_global_input（InputGlobal rank4 -> rank2，b20 需要）")
    ap.add_argument("--flatten-gemm", action="store_true",
                    help="flatten 时用 Gemm 而不是 MatMul 表达 ginputw"
                         "（b20 要逐字节复现 go/newfolder/3/ 时必须加）")
    ap.add_argument("--skip-graph-opt", action="store_true",
                    help="输入已是图优化后的 ONNX，跳过 fold_norm/pool_rewrite/mask_const")
    ap.add_argument("--order", default=DEFAULT_ORDER,
                    help="输出重排顺序，默认 %s" % DEFAULT_ORDER)
    ap.add_argument("--stub", default=None,
                    help="官方模型（.txt.gz / .bin.gz），生成同名 .bin.gz 存根")
    ap.add_argument("--onnx2tf-py", default=sys.executable,
                    help="onnx2tf 用的解释器（默认当前 python）")
    ap.add_argument("--keep-shape-input", default=None,
                    help="onnx2tf 的 -kat：强制保持该输入的形状不被转置"
                         "（b40 需要 InputGlobal；其余模型不用）")
    args = ap.parse_args()

    need(args.onnx, "源 ONNX")
    need(args.cal_dir, "校准数据目录")
    for f in ("InputSpatial.npy", "InputGlobal.npy", "InputMask.npy"):
        need(os.path.join(args.cal_dir, f), "校准文件 " + f)

    work = args.work or tempfile.mkdtemp(prefix="build_tflite_")
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)

    py = sys.executable
    cur = os.path.abspath(args.onnx)

    # ---- 1. flatten（可选）------------------------------------------------
    if args.flatten and not args.skip_graph_opt:
        nxt = os.path.join(work, "s1_flatten.onnx")
        cmd = [py, os.path.join(SCRIPTS, "flatten_global_input.py"),
               "--in", cur, "--out", nxt]
        if args.flatten_gemm:
            cmd.append("--gemm")
        run(cmd, "flatten_global_input" + (" --gemm" if args.flatten_gemm else ""))
        cur = nxt

    # ---- 2. 图优化 ---------------------------------------------------------
    if not args.skip_graph_opt:
        nxt = os.path.join(work, "s2_fold_norm.onnx")
        run([py, os.path.join(SCRIPTS, "fold_norm.py"), cur, nxt], "fold_norm")
        cur = nxt

        nxt = os.path.join(work, "s3_pool_rewrite.onnx")
        run([py, os.path.join(SCRIPTS, "pool_rewrite.py"), cur, nxt], "pool_rewrite")
        cur = nxt

        nxt = os.path.join(work, "s4_mask_const.onnx")
        run([py, os.path.join(SCRIPTS, "mask_const.py"), cur, nxt], "mask_const")
        cur = nxt

    log("图优化完成：%s" % cur)

    # ---- 3. onnx2tf --------------------------------------------------------
    sm = os.path.join(work, "saved_model")
    if os.path.exists(sm):
        shutil.rmtree(sm)
    cmd = [args.onnx2tf_py, "-m", "onnx2tf", "-i", cur, "-o", sm, "-osd"]
    if args.keep_shape_input:
        # b40 必须保留 InputGlobal 的 [1,19,1,1]，否则 onnx2tf 会把它转成
        # [1,1,1,19]，产物和 go/newfolder/3/ 对不上（多 352 字节）。
        cmd += ["-kat", args.keep_shape_input]
    run(cmd, "onnx2tf -osd" + (" -kat " + args.keep_shape_input if args.keep_shape_input else ""))
    need(os.path.join(sm, "saved_model.pb"), "onnx2tf 产物 saved_model.pb")

    # ---- 4. int8 量化 ------------------------------------------------------
    raw = os.path.join(work, "quant_raw.tflite")
    run([py, os.path.join(SCRIPTS, "quantize_tflite_rep.py"),
         sm, raw, args.cal_dir], "int8 量化（代表数据集）")
    need(raw, "量化产物")

    # ---- 5. 输出重排 -------------------------------------------------------
    run([py, os.path.join(SCRIPTS, "reorder_tflite_outputs.py"),
         "--in", raw, "--out", args.out, "--order", args.order], "输出重排")
    need(args.out, "最终 tflite")

    log("tflite 完成：%s（%.1f MB）"
        % (args.out, os.path.getsize(args.out) / 1048576.0))

    # ---- 6. 存根（可选）---------------------------------------------------
    if args.stub:
        need(args.stub, "官方模型（--stub）")
        stub_out = os.path.splitext(args.out)[0] + ".bin.gz"
        # 存根第一行的模型名取输出文件名（如 kata1-b10c128-...），
        # 这样和 go/newfolder/3/ 的产物一致。官方 .txt.gz 里只有 b10c128-...。
        model_name = os.path.splitext(os.path.basename(args.out))[0]
        run([py, os.path.join(SCRIPTS, "make_stub.py"),
             "--name=%s" % model_name, args.stub, stub_out],
            "生成 .bin.gz 存根")
        log("存根完成：%s" % stub_out)

    log("全部完成")


if __name__ == "__main__":
    main()