#!/usr/bin/env python3
"""add_ginputw.py -- 给 nbt 存根补 ginputw 块。

引擎的 computeGlobalEmbedding 需要存根里的 ginputw（19 x cTrunk 的投影矩阵）
才能算 ginputresult。

**不是所有 nbt 模型都缺 ginputw**，取决于模型文件的 version：
  version 14（b18c384nbt 等）—— 文件里没有 ginputw，make_stub.py 也就不会保留，
                                必须用本脚本补。
  version 15（b28c512nbt 等）—— 文件里**有** ginputw，make_stub.py 会原样保留，
                                不要再跑本脚本（跑了会重复插入）。

用法：
  python scripts/add_ginputw.py <full.onnx> <stub.bin.gz> <out.bin.gz>

参数：
  full.onnx     完整图 ONNX（dumponnx 导出，含 model.linear_global）
  stub.bin.gz   make_stub.py 生成的存根（无 ginputw）
  out.bin.gz    输出（含 ginputw）

验证：
  存根第 11 行应该是 ginputw，第 12-13 行是 ic/oc（19 / cTrunk）。
  ⚠ 写入的必须是 [ic][oc] 布局（本脚本已转置）。写成 [oc][ic] 会让 gembed
    与真值相关只有 0.0006，见 docs/Pitfalls.md §3.28。
"""
import gzip
import sys

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        raise SystemExit(1)
    onnx_path, stub_in, stub_out = sys.argv[1], sys.argv[2], sys.argv[3]

    # 1. 从 ONNX 提取 linear_global.W
    m = onnx.load(onnx_path, load_external_data=False)
    W = None
    for i in m.graph.initializer:
        if i.name in ("model.linear_global.W", "ginputw.W"):
            W = numpy_helper.to_array(i)
            break
    if W is None:
        raise SystemExit("ONNX 里找不到 model.linear_global.W 或 ginputw.W")
    # ONNX 的 linear_global.W 是 [oc, ic, 1, 1]，但引擎的 computeGlobalEmbedding
    # 按 gInputW[i * C + oc] 读（[ic][oc] 布局），所以要转置。
    W = W.reshape(W.shape[0], W.shape[1]).T  # [ic, oc] = [19, cTrunk]
    ic, oc = W.shape
    print(f"ginputw: {ic} -> {oc} (transposed to [ic][oc])")

    # 2. 读存根
    d = gzip.decompress(open(stub_in, "rb").read())
    lines = d.split(b"\n")

    # 3. 找插入点：必须落在 trunk 的**所有子层之后**、`model.norm_trunkfinal` 之前。
    #    为什么不能插在 dims 后面：`desc.cpp` 的 `TrunkDesc` 紧跟 dims 之后解析
    #    `initialConv`（model.conv_spatial）等主干子层，它不认识 `ginputw`。
    #    插早了会被当成子层名，报
    #    "ginputw: convlayer failed to parse sizes and channels and dilations"。
    #    正确位置是 trunk 块结束、`model.norm_trunkfinal`（或 trunk/norm）之前。
    ti = next((i for i, l in enumerate(lines) if l.strip() == b"trunk"), None)
    if ti is None:
        raise SystemExit("存根里找不到 trunk 行")
    anchor = next((i for i, l in enumerate(lines)
                   if l.strip() in (b"model.norm_trunkfinal", b"trunk/norm")), None)
    if anchor is None:
        raise SystemExit("存根里找不到 model.norm_trunkfinal / trunk/norm")
    insert_at = anchor
    if insert_at <= ti:
        raise SystemExit(f"锚点位置异常（trunk={ti}, norm={anchor}）")

    # 4. 构造 ginputw 块
    # nnhead.cpp 的 ginputw 只读 2 个值（ic, oc），不是 ConvLayerDesc 的 6 个
    blk = b"ginputw\n%d\n%d\n@BIN@" % (ic, oc)
    blk += W.astype("<f4").tobytes()
    blk += b"\n"

    out = b"\n".join(lines[:insert_at]) + b"\n" + blk + b"\n".join(lines[insert_at:])
    with gzip.open(stub_out, "wb", compresslevel=9) as f:
        f.write(out)
    print(f"wrote {stub_out} ({len(out)} bytes decompressed)")


if __name__ == "__main__":
    main()
