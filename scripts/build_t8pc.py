"""Build the pool-rewritten b18 tap DLC: ONNX -> f32 dlc -> int8 dlc.

Step A: snpe-onnx-to-dlc on b18_taps_pool_c.onnx (mask muls kept, scalar chain
        folded -- see rewrite_mask_fold.py v4).
Step B: qairt-quantizer, same recipe as the shipped t8 (b18_taps_i8c) plus
        quantization_overrides widening the three tap outputs so live
        positions stop clamping (value-tap ceiling caused the win-rate spikes).

ACTIVATION BITWIDTH: defaults to 16 (ACT_BW env var). Measured on a 60-position
independent validation set against the app's own b18 f16 model (policy corr vs
ORT float, total-variation L1, top-1 move match):

  model            meanCorr   L1(TV)   top1    nnEval/s
  app b18 f16      0.9972    0.0378   58/60      120.8
  act16 (this)     0.9955    0.0473   57/60      132.6
  int8 (ACT_BW=8)  0.9755    0.1106   53/60      361.2

act16 is 99.8% of the f16 model's accuracy at 110% of its speed. int8 is 2.7x
faster but loses ~2 points of correlation and 6x the L1 error, so 16-bit
activations are the right default when the goal is to match the original.

Run:  python scripts/build_t8pc.py [convert|quant|all]
      ACT_BW=8 ... build_t8pc.py all      # for the fast int8 variant
"""
import json
import os
import subprocess
import sys

SDK = os.environ.get("QAIRT_SDK") or sys.exit("请设置 QAIRT_SDK 指向 QAIRT 2.51 根目录")
PY = os.environ.get("KATAGO_PY") or sys.exit("请设置 KATAGO_PY 指向 Python 解释器")
TMP = os.environ.get("KATAGO_TMP") or sys.exit("请设置 KATAGO_TMP 指向工作目录")
BIN = os.path.join(SDK, "bin", "x86_64-windows-msvc")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 校准目录与 cTrunk 可用环境变量覆盖：b18 是 384，b28 是 512
CAL_DIR = os.environ.get("KATAGO_CAL_DIR") or os.path.join(TMP, "calib_set")
CTRUNK = int(os.environ.get("KATAGO_CTRUNK", "384"))
# 图名可用 KATAGO_TAP_ONNX 覆盖（b18/b28 的 tap 图同名不同目录时方便）
ONNX = os.environ.get("KATAGO_TAP_ONNX") or os.path.join(TMP, "b18_taps_pool_c.onnx")
F32 = os.path.join(TMP, "b18_taps_c_f32.dlc")
I8 = os.path.join(TMP, "b18_taps_c_i8c.dlc")
IL = os.path.join(CAL_DIR, "input_list_c.txt")
OVR = os.path.join(TMP, "tap_override.json")
ENCJSON = os.path.join(TMP, "tap_enc_dump.json")

def _detect_taps():
    """从 ONNX 图的输出读三个 tap 名。

    以前这里写死 b18 的三个张量名（conv1p/biasg/conv1），一旦把切点后移
    （例如切到 actg/act1），图输出变了而这里没改，转换出的 DLC 仍然导出
    旧张量，设备端报 `One or more specified output layers don't exist`，
    fallback 到 Eigen 后 value 全零。改为自动探测。
    """
    import onnx
    m = onnx.load(ONNX, load_external_data=False)
    names = [o.name for o in m.graph.output]
    if len(names) != 3:
        raise SystemExit(f"{ONNX} 的输出应为 3 个 tap，实际 {len(names)}: {names}")
    return names


TAPS = _detect_taps()

# Widened tap ranges (calib min-max was p/g [-13.5,8.2]/[-9.8,9.4], v [-52.4,39.7];
# live app evals hit the v ceiling 39.84 -> spikes). ~35% margin on value,
# ~15% on the policy taps.
# tap 输出的量程覆盖。**必须按 TAPS 的实际名字匹配**，不能写死节点号：
# b18 是 conv1p/918、biasg/bias/921、conv1/944，b28 是 /1436、/1439、/1467。
# 写死 b18 的节点号时 b28 的 override 一条都匹配不上（量化器静默忽略），
# value tap 只能吃 entropy 自己算的范围 —— 实测 b28 得到 [-40.2, 43.1]，
# 而数据实际到 [-53.1, 46.3]，长尾被裁掉。
# 值域可用 KATAGO_TAP_RANGES='{"conv1p":[-16,10],...}' 覆盖。
RANGES_BY_ROLE = {
    "conv1p": (-16.0, 10.0),
    "biasg": (-12.0, 11.0),
    "conv1": (-70.0, 60.0),
}


def resolve_ranges(taps):
    """把 TAPS 名字映射到量程。名字里同时含 conv1p/biasg 时按更具体的优先。"""
    import json as _json
    override = os.environ.get("KATAGO_TAP_RANGES")
    if override:
        raw = _json.loads(override)
        return {t: tuple(raw[k]) for t in taps for k in raw if k in t}
    out = {}
    for t in taps:
        for role in ("conv1p", "biasg", "conv1"):
            if role in t:
                out[t] = RANGES_BY_ROLE[role]
                break
    return out

env = dict(os.environ)
env["PYTHONPATH"] = SDK + r"\lib\python"
env["PATH"] = BIN + os.pathsep + env["PATH"]
env["QNN_SDK_ROOT"] = SDK


def run(cmd):
    print("+", " ".join(str(c) for c in cmd)[:220])
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, encoding="utf-8", errors="replace")
    tail = ((p.stdout or "") + "\n" + (p.stderr or ""))[-1200:]
    print(tail)
    if p.returncode != 0:
        raise SystemExit(f"command failed rc={p.returncode}")
    return p


def make_override(path, ranges):
    # 位宽跟着 ACT_BW 走：value tap 的量程宽达 [-70,60]，8-bit 步长 0.51 会
    # 把 value 头打穿（whiteWin 0.759 vs 参照 0.619）。16-bit 步长 0.002，
    # 实测 whiteWin 回到 0.62 量级。
    bw = int(os.environ.get("ACT_BW", "16"))
    qmax = float((1 << bw) - 1)
    act = {}
    for name, (lo, hi) in ranges.items():
        scale = (hi - lo) / qmax
        zp = round(-lo / scale)
        act[name] = [{
            "bitwidth": bw,
            "min": lo,
            "max": hi,
            "scale": scale,
            "offset": zp,
        }]
    doc = {"activation_encodings": act, "param_encodings": {}}
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
    print("wrote", path, f"(bitwidth={bw})")
    return doc


def convert(overrides=None):
    if os.path.exists(F32):
        os.remove(F32)
    args = [PY, os.path.join(REPO, "scripts", "conv_wrap.py"),
            "--input_network", ONNX,
            "--output_path", F32,
            "-d", "InputSpatial", "1,22,19,19",
            "-d", "InputMask", "1,1,19,19",
            "-d", "ginputresult", f"1,{CTRUNK},1,1"]
    for t in TAPS:
        args += ["--out_name", t]
    if overrides:
        args += ["--quantization_overrides", overrides]
    run(args)
    print("f32 size:", os.path.getsize(F32))


def quant(overrides=None, out=None, dump=False):
    out = out or I8
    if os.path.exists(out):
        os.remove(out)
    cmd = [PY, BIN + r"\qairt-quantizer",
           "--input_dlc", F32,
           "--output_dlc", out,
           "--input_list", IL,
           # 校准算法由 QUANT_CAL 指定，默认 entropy。
           # 实测（SM8550，b18 tap-split，同一 6 子局面）：
           #   min-max   policy corr 0.9436  ownership corr 0.7391  whiteWin 0.759
           #   entropy   policy corr 0.9769  ownership corr 0.9702  whiteWin 0.525
           #   sqnr      policy corr 0.8100  ownership corr 0.9562  whiteWin 0.639
           #   mse       policy corr 0.6609  ownership corr 0.9528  whiteWin 0.644
           # entropy（KL 散度）优化的是分布匹配，对 policy 最友好；
           # sqnr 优化数值精度，对 value 更友好但会牺牲 policy。
           # 只有 entropy 的 top-1 与全精度参照一致。
           "--act_quantizer_calibration", os.environ.get("QUANT_CAL", "entropy"),
           "--act_quantizer_schema", "asymmetric",
           "--param_quantizer_calibration", "min-max",
           "--param_quantizer_schema", "asymmetric",
           "--apply_algorithms", "cle",
           "--use_per_channel_quantization",
           "--target_backend", "HTP",
           "--act_bitwidth", os.environ.get("ACT_BW", "16"),
           "--weights_bitwidth", "8",
           "--bias_bitwidth", "8",
           "--float_bitwidth", "32"]
    if dump:
        cmd += ["--dump_encoding_json"]
    run(cmd)
    print("i8 size:", os.path.getsize(out))
    # dump_encoding_json writes next to the output dlc by default
    for cand in (ENCJSON, out.replace(".dlc", "_encodings.json"),
                 os.path.join(os.path.dirname(out), "encodings.json")):
        if os.path.exists(cand):
            print("encodings json at", cand)
            with open(cand) as f:
                doc = json.load(f)
            for t in TAPS:
                for sect in ("activation_encodings", "param_encodings"):
                    if t in doc.get(sect, {}):
                        print(" ", t, doc[sect][t])
            break


def make_input_list(path=IL):
    """Write the quantiser --input_list in the DLC's input order.

    The DLC orders inputs by first use in the graph, not by ONNX order. With the
    mask chain folded (rewrite_mask_fold.py v4) InputMask is first used late, so
    the order is [InputSpatial, ginputresult, InputMask] -- the mask column must
    come LAST. Columns map positionally, so getting this wrong feeds the mask
    file into InputSpatial and the quantiser aborts with "populateInputTensor
    FromFiles failed".
    """
    import glob
    rows = []
    for sp in sorted(glob.glob(os.path.join(CAL_DIR, "spatial_*.raw"))):
        gp = sp.replace("spatial_", "gembed_")
        mk = sp.replace("spatial_", "mask_")
        rows.append(f"{sp} {gp} {mk}")
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"wrote {path} ({len(rows)} rows, order: InputSpatial ginputresult InputMask)")


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "all"
    if phase in ("convert", "all"):
        ranges = resolve_ranges(_detect_taps())
        missing = [t for t in _detect_taps() if t not in ranges]
        if missing:
            print(f"警告：这些 tap 没有量程覆盖，将吃 entropy 自己算的范围：{missing}")
        make_override(OVR, ranges)
        convert(overrides=OVR)
    if phase in ("quant", "all"):
        make_input_list()
        quant(overrides=None, out=I8, dump=True)


if __name__ == "__main__":
    main()
