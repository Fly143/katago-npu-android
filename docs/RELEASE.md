# 量化权重交付说明（2026-12-20）

本目录**只放最新的量化权重**，文件名与 `../1/`（tflite 源）和 `../2/`（DLC 源）
里的原始模型名一一对应，可直接替换。

- `../1/` → 量化为 **tflite** 的源模型
- `../2/` → 量化为 **DLC** 的源模型
- 编译好的引擎与运行库在 `../katago-npu-android/`

## tflite（对应 1/）

全部用同一条流水线产出：`fold_norm → pool_rewrite → mask_const → onnx2tf → 量化 → 重排`。

| 源模型（1/） | 大小 | meanCorr | top1 | L1(TV) | 最差局面 | FC |
|---|---|---|---|---|---|---|
| `kata1-b10c128-...d204142634` | 3.1 MB | 0.9641 | 49/60 | 0.1232 | 0.7631 | 0 |
| `kata1-b15c192-...d466197061` | 10.1 MB | **0.9765** | 53/60 | **0.1020** | 0.7621 | 0 |
| `kata1-b20c256x2-...d1228401921` | 23.8 MB | 0.9518 | 44/60 | 0.1368 | 0.5871 | 1 |
| `kata1-b40c256-...d3197353276` | 47.3 MB | 0.9144 | 43/60 | 0.1950 | 0.4541 | 0 |
| `kata1-b60c320-...d3726032357` | 109.7 MB | 0.8835 | 40/60 | 0.2208 | 0.4114 | 0 |

验证口径：60 个独立局面（与校准集不重叠），policy 分布与 ORT float32 的皮尔逊相关。
本地口径与官方口径（引擎 `kata-raw-nn`）系统性差约 0.008，相对比较有效。

**b20 保留 1 个 `FULLY_CONNECTED`**：那是 onnx2tf 自己把 `ginputw` 的 Gemm 转出来的，
精度比手工转 Conv 高 0.026，速度不变（SM8550 实测 946 nnEvals/s）。

## DLC（对应 2/）

| 源模型（2/） | 量化产物 | 大小 | 结构 | meanCorr | top1 | nnEvals/s |
|---|---|---|---|---|---|---|
| `kata1-b18c384nbt-...d4316597426.bin.gz` | `.dlc` + `.bin.gz` | 27.3 MB | **完整图（head 在图内）** | 0.9713 | 51/60 | **356.74** |
| `kata1-b28c512nbt-...d5935380940.bin.gz` | `.dlc` + `.bin.gz` | 77.2 MB | **完整图（head 在图内）** | 0.9076 | 47/60 | **180.60** |

### 结构变更（2026-12-20）

从 tap-split（trunk-only + CPU 算 head）改为**完整图**（head 全在图内）。

**为什么改**：tap-split 把 head 拆到 CPU 后，float head 消费的是未与主干协同校准的 int8 tap，
value 精度损失明显（同一局面 0.6369，完整图 1.0000）。完整图让量化器把 trunk + head
一起校准，误差协同。

### 速度对照（SNPE 2.51，4 线程，400 visits）

| 权重 | 结构 | nnEvals/s |
|---|---|---|
| b18 完整图 | head 在图内 | **356.74** |
| b18 tap-split（旧） | head 在 CPU | 348.96 |
| b28 完整图 | head 在图内 | 180.60 |

### 精度对照（q000 局面：单白子 D16，贴目 7.5）

| 权重 | whiteWin | whiteLead |
|---|---|---|
| b18 完整图 | 1.000000 | 34.167 |
| b18 tap-split（旧） | 0.991537 | 15.599 |
| b28 完整图 | 0.946962 | 9.775 |

### b28 精度（60 局面独立验证集）

| 指标 | b28 |
|---|---|
| meanCorr | 0.9076 |
| top1 | 47/60 |
| 最差局面 | 0.0410 |
| value（q000） | whiteWin 0.946962 / whiteLead 9.775 |

b28 是 28 blocks / 512 通道 / 72.8M 参数，比 b18 深 10 个 block、宽 1.33 倍。
精度低于 b18 是深度增加导致的量化误差累积（末端 block 的 8-bit 步长比首端粗 30 倍以上）。

### 构建方法

```sh
# 1. 图改写（QNN 兼容性）
python _tmp/bt2/pool_rewrite.py _tmp/b18_full.onnx _tmp/bf1.onnx
python _tmp/bt2/mask_const.py  _tmp/bf1.onnx  _tmp/bf2.onnx

# 2. 量化（gpsum 16-bit）
CALIB_IL=D:/DS/_tmp/calib_full.txt \
PYTHONPATH=D:/DS/tools/qairt/qairt/2.51.0.260929/lib/python \
python scripts/build_full18.py full18 gpsum
```

**输入**：`InputSpatial` (1,22,19,19) / `InputMask` (1,1,19,19) / `InputGlobal` (1,19,1,1)
**输出**：5 个头（OutputPolicy / OutputValue / OutputScoreValue / OutputOwnership / OutputPolicyPass）

### 存根格式（.bin.gz）

下载的 `.bin.gz` 与本引擎格式不同，需要三处修正（详见 `docs/Pitfalls.md` §3.7）：
1. 删掉第 4-10 行（7 行 postProcessParams）
2. `model.linear_global` → `ginputw`
3. 尾部追加 `SNPE_OUTPUT_LAYERS=PartitionedCall/OutputOp,...`

### 已知问题

- 稀疏局面（如单白子）value 会判得很极端（是模型行为，不是量化问题）
- SM8550 测试机需 SNPE 2.51（`kata7/snpe251`），旧版 2.39 会 `DlContainer_OpenBuffer FAIL`

## 关键技术（按重要性排序）

1. **QNN delegate 分区数决定速度**。3 分区意味着 CPU↔NPU 来回切换，光这一步就吃掉 19% 性能。最终全部做到 1 分区（204/204 节点在 NPU）。
2. **`FULLY_CONNECTED` 不在 QNN 支持范围** → ginputw 的 Gemm 改成 1×1 Conv。
3. **`SQRT`/`DIV` 不在 QNN 支持范围** → mask_sum 折成常量（19×19 满盘恒为 361）。
4. **per-channel 权重量化** → 精度 +0.028（相对 per-tensor）。
5. **norm 的 `Mul(scale)+Add(bias)` 折进卷积** → 减少 22 个逐元素算子。
6. **`ReduceMean/Max` → `AveragePool/MaxPool`** → HTP 原生算子。

## 部署

```bash
adb push <name>.tflite  /data/data/<pkg>/files/app/
adb push <name>.bin.gz  /data/data/<pkg>/files/app/
adb shell su 0 chown <uid>:<uid> /data/data/<pkg>/files/app/<name>.*
```

`-model` 指向 `.bin.gz`，引擎自动找同名的 `.tflite`。

## 已知限制

- **只对 19×19 满盘有效**（mask_sum 折成了常量 361）。
- b40/b60 的精度（0.934/0.892）低于 b20，大模型 int8 量化损失更大；如需更高精度可用 float16（精度无损但速度慢约 30%）。
- 剩余优化空间：25 个未融合的 bias Add 和 13 个 1×1 conv。

## 量化陷阱：不要手工把 ginputw 的 Gemm 转成 Conv

b20 的 `ginputw` 在官方 ONNX 里是 `Gemm(InputGlobal[1,19], W[19,C])`。
早期流水线用 `gemm_to_conv.py` 手工把它改成 1×1 Conv（理由是 QNN 的 TFLite
delegate 不覆盖 `FULLY_CONNECTED`），结果**精度掉了 0.026**（0.9518 → 0.9257），
而 delegate 分区数并没有改善（转换前后都是 5 分区）。

**正确做法：交给 onnx2tf 自己转。** 它内部会把 Gemm 变成 Conv，产物里
`FULLY_CONNECTED` 为 0，精度保持 0.9518，速度不变（SM8550 实测 946 nnEvals/s）。

判据：转换后 tflite 里若出现 `RESHAPE` + 多一个 `CONV_2D`，就是走了手工转换那条路。

b10/b15/b40/b60 的官方 ONNX 里 `ginputw` 本来就是 Conv（0 Gemm / 0 MatMul），
不受影响——这也是为什么只有 b20 是精度异常点。

## 已验证无效的方向（不要重试）

- **删掉 gpsum 的 ×361 / ÷361**：图改写数值等价（max|diff| 7.6e-6），但量化后
  反而更差（0.9518 → 0.9216）。因为 ×361 与 ÷361 在量化上是**精度中性**的——
  误差也一起被 361 缩放，删掉不改变有效精度。
- **主干单输出 + 引擎 CPU 算头**：本地验证 +0.022（0.9518 → 0.9741），但设备端
  三种切点（`rconv20` / `trunk/norm/bias` / `trunk/tip/mask`）全部低于整图
  （0.887 / 0.877 / 0.836 vs 0.910）。

  **根因（已定位到数据格式）**：`fold_norm` 把 `g1/norm`、`v1/norm` 折进了卷积
  （ONNX 里这两个节点已不存在，权重是 `g1/w.W.folded`），但 `.bin.gz` 存根里
  仍然带着 `g1/norm`、`v1/norm` 的 beta。引擎的 CPU 头对 g1/p1/v1 **无条件**
  调一次 `bnRelu`，于是 folded bias 被加了两次。

  把存根里 `g1/norm`、`v1/norm` 的 beta 置 0 后，设备端反而塌成均匀分布
  （0.029）——说明存根里的头部权重与 ONNX 的 folded 权重并非简单对应关系，
  需要引擎侧统一「存根头部权重是否已折叠」的约定。

  **结论：这条路要动引擎，不是量化流水线能解决的。** 要么生成未折叠的存根
  头部权重，要么让引擎对已折叠的头部跳过 `bnRelu`。
