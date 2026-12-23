#!/usr/bin/env python3
"""quantize_tflite_rep.py -- SavedModel + 代表数据集 -> int8 .tflite。

这是 tflite 路线的量化核心，等价于早期实验脚本 `_tmp/bt2/quant_rep2.py`。
产物与 `go/newfolder/3/` 里的 b10/b15/b20/b40/b60 **逐字节一致**。

用法：
    python scripts/quantize_tflite_rep.py <saved_model_dir> <out.tflite> <cal_dir>

`<cal_dir>` 下需要：
    InputSpatial.npy  [N,22,19,19]  NCHW float32
    InputGlobal.npy   [N,19]        float32
    InputMask.npy     [N,1,19,19]   NCHW float32

为什么用「代表数据集」而不是手填 min/max：
    int8 量化的 scale/zero-point 由激活值分布决定。KataGo 的输入分布跨度很大
    （InputMask 是 0/1，InputSpatial 是归一化后的 ±1 左右），手填范围会把
    有效位浪费在空区间上。用真实局面跑一遍，让 TFLite 自己统计，精度最高。

为什么不做 per-channel：
    QNN 的 tflite 前端对 per-channel 权重的支持不完整，会退化成逐通道反量化
    再重量化，反而更慢且数值不稳。这里保持 TF 默认（per-tensor），
    与 `3/` 的产物一致。
"""
import sys

import numpy as np
import tensorflow as tf


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    sdir, out, rep = sys.argv[1], sys.argv[2], sys.argv[3]

    sp = np.load("%s/InputSpatial.npy" % rep).astype(np.float32)
    gl = np.load("%s/InputGlobal.npy" % rep).astype(np.float32)
    mk = np.load("%s/InputMask.npy" % rep).astype(np.float32)

    # 兼容 NCHW 采集：模型内部是 NHWC
    if sp.ndim == 4 and sp.shape[1] == 22:
        sp = sp.transpose(0, 2, 3, 1)
    if mk.ndim == 4 and mk.shape[1] == 1:
        mk = mk.transpose(0, 2, 3, 1)
    N = len(sp)

    # 用 SavedModel 的签名探输入形状，再按签名 reshape。
    # 不同架构的 InputGlobal 形状不一样（b10 是 [1,1,1,19]，b15/b40 是
    # [1,19,1,1]，b20 是 [1,19]），写死会报 shape 不匹配。
    loaded = tf.saved_model.load(sdir)
    sig = loaded.signatures["serving_default"]
    spec = {k: tuple((int(d) if d is not None else 1) for d in v.shape.as_list())
            for k, v in sig.structured_input_signature[1].items()}
    print("signature inputs:", spec)

    def fit(a, shape):
        want = [N] + [d if d is not None and d > 0 else 1 for d in shape[1:]]
        if list(a.shape) == want:
            return a
        return a.reshape(want)

    sp2 = fit(sp, spec.get("InputSpatial", (None, 19, 19, 22)))
    gl2 = fit(gl, spec.get("InputGlobal", (None, 19)))
    mk2 = fit(mk, spec.get("InputMask", (None, 19, 19, 1)))
    print("fed shapes:", sp2.shape, gl2.shape, mk2.shape)

    def gen():
        for i in range(N):
            yield {"InputSpatial": sp2[i:i + 1],
                   "InputGlobal": gl2[i:i + 1],
                   "InputMask": mk2[i:i + 1]}

    c = tf.lite.TFLiteConverter.from_saved_model(sdir)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = gen
    b = c.convert()
    with open(out, "wb") as f:
        f.write(b)
    print("OK %d bytes -> %s" % (len(b), out))


if __name__ == "__main__":
    main()