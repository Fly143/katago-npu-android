# katago-npu-android

在 Android 上跑 KataGo 的 NPU 引擎。一个 `libkatago.so` 同时读 `.tflite`（TFLite / QNN）和 `.dlc`（SNPE），
缺加速文件时回落 Eigen CPU。以子进程 + GTP 的方式被 App 调用。

基于 [KataGo](https://github.com/lightvector/KataGo) **v1.18.2**（MIT）。完整上游历史已保留，
`upstream` remote 可随时合并；上游原始 README 存于 [`docs/upstream/README.md`](docs/upstream/README.md)。

## 状态

**真机可用，已反超原版。** 当前仓库 = 上游 v1.18.2 完整快照 + LiteRT/QNN、SNPE、Eigen 三后端，
小米 13 Pro（SM8550）实测：**引擎 + App 内置 20b 权重 = 2018/3112 v/s，原版 1670**（见下「性能」）。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 0 | 环境准备（NDK / CMake / Ninja） | 完成 |
| 1 | CPU 版（Eigen）交叉编译 | 完成（arm64-v8a） |
| 2 | 原生 TFLite + QnnTFLiteDelegate（int8 `.tflite`，QNN NPU） | 完成，真机实测跑通（不再用 LiteRT） |
| 3 | SNPE 后端（`.dlc`，HTP v73） | **942 nnEval/s**（QNN 参考 1098）：App 原生运行时 + 自产 int8 dlc（真实局面校准），5 输出齐全、reuse 健康、连跑零崩溃 |
| 4 | 性能调优 | 引擎 + 内置权重反超原版（3112 vs 1670 v/s）；自研量化 1099 evals/s 也反超参考（1070），过程见下 |
| 5 | 模型转换流水线 | 已跑通（见「官方权重 → `.tflite` 的完整链条」）|

已完成：工具链打通（NDK r27c + CMake 4.4.5 + Ninja），上游 v1.18.2 在
`arm64-v8a` 上编译通过；原生 TFLite + QnnTFLiteDelegate 通路在真机实测跑通。
HYBRID 构建（`arm64-v8a`）132/132 通过，产物 94.5 MB，三个后端符号齐全，
`DT_NEEDED` 只含 `libz/libm/libdl/libc`（TFLite 与 SNPE 均运行期 dlopen，不链接）。
SNPE 后端端到端已在真机验证（见阶段 3 与下文各节）。

### 最终路线：**int8 + 真实局面校准**（本条为结论，展开见后文）

模型与精度已经定案，不再分叉：

- **精度走 int8**。fp16 理论上更准，但在这台机器的 HTP 上，我们自己的转换链
  把同一份算子图编译出了 **7.8 倍的 DSP 指令流**（`in_runlist` 525K vs 参考
  67K，算子直方图、权重逐字节体积、运行时选项全部已对齐），导致 fp16 在
  transformer 上只有 9.6 rows/s 而参考 dlc 有 22；这个差距只能在转换器/编译器
  一侧解决，不是图结构问题。**int8 的 20b 路线不受此影响，是生产方案。**
- **校准用真实棋盘局面**，不用合成随机数。引擎的 `KATAGO_DUMP_INPUTS` 把每次
  推理真正喂给 dlc 的输入转储出来，跑几手棋就能收集几十个真实局面：

  | 模型 | 指标 | 合成校准 | **真实校准** |
  | --- | --- | --- | --- |
  | 11b transformer | policy KL | 0.4541 | **0.0468**（9.7×↓） |
  | 11b transformer | Score/Value 相对误差 | ~0.27 / ~0.21 | **~0.16 / ~0.13** |
  | **20b（生产）** | policy KL | 0.0946 | **0.0778** |
  | **20b（生产）** | **top-1 选点一致率** | 9/12 | **11/12（75%→92%）** |

  速度不受影响：20b 真实校准版 **942 nnEval/s**（合成版 912-915，差异在噪声内）。
- 完整可复现流程（三个脚本都已入库）：

  ```bash
  # 1) 收集真实局面：跑几手棋，引擎把喂给模型的输入原样转储
  KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model 20b.bin.gz -config gtp.cfg
  adb pull /data/local/tmp/cal ./cal

  # 2) 切分校准/留出测试，同时产出 dlc 与 tflite 两种格式的校准数据
  python scripts/make_calibration.py --dump ./cal --out ./calib \
      --holdout 12 --order mask,spatial,global     # 顺序以 qairt-dlc-info 为准

  # 3) 量化（真实校准）
  python scripts/quantize_dlc.py --dlc float.dlc --out int8.dlc \
      --input-list ./calib/input_list.txt
  python scripts/quantize_tflite.py float.tflite int8.tflite --rep-dir ./calib
  ```

  `--holdout` 会把最后 N 个样本排除在校准集之外并在 `split.json` 里标出，
  用来测"量化器没见过"的局面的误差。**校准集与测试集绝不能混用**——混用会让
  真实校准看起来比合成校准更差（实测过一次：policy KL 0.36→1.36），纯粹是
  测试输入出了校准分布。

### 量化模型的三个适用边界（都实测过，不是猜的）

固定形状 + 定范围量化必然会带来一些"这条模型只在这个范围里有效"的限制。三个
边界、成因和结论如下。

**1. 小棋盘：不是量化的锅，缺一个配置项**

`.dlc` / `.tflite` 是**固定 19×19 的图**（输入 `[1,22,19,19]`，内部 reshape 全是
361）。而 GTP 默认 `nnXLen = boardXSize`，所以 `boardsize 13` 时引擎按 13×13=169
准备输入，撞上图要求的 361：

```
Neural net: SNPE input 'InputMask' expects 361 elements, engine has 169
```

**修法是上游自带的 config 项，不用改代码、不用重新导出**：

```ini
gtpForceMaxNNSize = true    # nnXLen/nnYLen 固定为 Board::MAX_LEN，小棋盘 padding 到 19×19
```

实测：加上后 13×13 正常落子（C13 / B13）；`requireExactNNLen` 同时被置 false，
即允许"棋盘比图小"。KataGo 用 spatial 的 mask（棋盘外的点置 0）表达棋盘大小，
全局特征里**没有**棋盘尺寸字段，所以 19×19 的图服务小棋盘是设计内行为。

**2. 超大棋盘：当前构建是编译期上限 19**

`cpp/game/board.h` 的 `COMPILE_MAX_BOARD_LEN` 默认 19，`Board::MAX_LEN` 取它，
`NNPos::MAX_BOARD_LEN` 和 `MAX_NN_POLICY_SIZE`（= 面积+1）都从它派生——**全部是
编译期常量，运行时改不了**。我们的 `build-android.sh` 没有覆盖，所以：

```
? unacceptable size (Board::MAX_LEN is 19, consider increasing and recompiling)
```

上游为此提供了两个档（`cpp/CMakeLists.txt`）：

| 选项 | 上限 | 官方备注 |
| --- | --- | --- |
| 默认 | 19 | — |
| `-DUSE_BIGGER_BOARDS_EXPENSIVE=1` | **50** | *"will use more memory and slow down KataGo, even when playing on boards of size 19"* |
| `-DCOMPILE_MAX_BOARD_LEN=N` | N | 手写值，`Board::MAX_LEN` 直接用 |

**所以"支持 50 路"的代价是 19 路也一起变慢、内存变大**——这正是它名字里
`EXPENSIVE` 的意思。实践上应该**编译两份引擎**（19 路标准版 + 50 路大棋盘版），
按场景选，而不是只出一份 50 路版。

而且引擎支持 ≠ 能用：大棋盘还需要**对应尺寸的加速图**（19×19 的固定 dlc 装不下
25×25 的 buffer），以及**针对大棋盘训练的模型**（官方说明：官方网络未为大棋盘
训练，`should work fine for mildly larger sizes (21,23,25)`）。

**棋盘尺寸实测矩阵**（部署的固定 19×19 int8 图 + `20b`）：

| boardsize | 无 `gtpForceMaxNNSize` | 加该配置 |
| --- | --- | --- |
| 9 | ✗ `expects 361, engine has 81` | ✓ 正常落子 |
| 13 | ✗ `expects 361, engine has 169` | ✓ |
| 17 | ✗ `expects 361, engine has 289` | ✓ |
| 19 | ✓ | ✓ |
| **20 / 21** | ✗ `unacceptable size (MAX_LEN is 19)` | ✗ 同样拒绝（编译期）|

即：**任意 ≤19×19 共用一个模型**（padding 进 19×19），>19 才需要重编引擎+重导图。

**3. 大 komi：会被 int8 输入量化截断，已修**

komi 是**归一化输入**而不是权重：`rowGlobal[5] = selfKomi/20`
（`fillRowV7`，version 40017 起用 /20；更早的 V3-V5 用 /15），并且
`selfKomi` 先被 clamp 到 `±(棋盘面积+1)`。

所以 int8 的 InputGlobal 量化区间就是 **komi 的可用范围**。实测 dump 引擎发出的
真实输入值，与部署 dlc 的编码区间对比：

| komi | 引擎发出的 `rowGlobal[5]` | 网络实际收到（真实校准 ±0.5） |
| --- | --- | --- |
| 7.5 | 0.3750 | 0.3750（komi 7.50）✓ |
| 9.5 | 0.4750 | 0.4750（komi 9.50）✓ |
| **20** | 1.0000 | **0.4976（komi 9.95）✗ 饱和** |
| **200** | ∓10.0000 | **∓0.5015（komi ∓10.03）✗ 饱和** |

即：用真实局面校准出来的 int8 模型**只对 komi ±10 以内的对局可信**。

**修法（`make_calibration.py --global-fill 20`）**：往校准集里追加两行"真实特征
+ 极端 komi"的样本，把输入区间撑到目标范围。两个必须注意的点：

- **量化器不能加 `--use_enhanced_quantizer`**。它会"优化"区间并把这些离群点当
  噪声裁掉——实测加了 enhanced 后，极值样本只影响了内部张量（`±4.44`），输入
  编码仍是 `±0.5`；换成 regular 量化（严格取 min/max）后立即变成
  `-1.0039..0.9961`（komi ±20）。
- 范围不是越宽越好：`--global-fill 20` → komi ±20、komi 精度 0.156；
  若按上游 clamp 上限填 362，区间变成 ±18.1、komi 精度退化到 2.84。默认 20 够用。

修复后实测 **944 nnEval/s**（原 942，无退化）、落子正常。

**顺带说明 spatial 侧**：InputSpatial/InputMask 的量化区间是 `0..1`（特征本身
就归一到这个范围），不受棋盘大小或 komi 影响；小棋盘的差异只体现在 mask 的 0
更多，仍在区间内。

**komi 范围 ↔ 精度是个定量权衡**（8 bit 线性量化，255 级，`rowGlobal[5] = komi/20`）：

| 覆盖范围 | InputGlobal 区间 | 一级代表 | komi 分辨率 | komi=7.5 会被量化成 |
| --- | --- | --- | --- | --- |
| komi ±10 | ±0.5 | 0.0039 | 0.078 目 | ≈7.50 |
| **komi ±20（当前部署）** | ±1.0 | 0.0078 | **0.156 目** | ≈7.50 |
| komi ±50 | ±2.5 | 0.0196 | 0.39 目 | ≈7.45 |
| komi ±200 | ±10.0 | 0.0784 | **1.57 目** | **≈7.84（误差 0.34 目）** |
| komi ±362（引擎 clamp 上限）| ±18.1 | 0.142 | 2.84 目 | ≈6.8~8.5 |

**结论：覆盖极端 komi 会连带牺牲常规 komi 的精度**——因为量化区间是整条曲线共用的，
撑到 ±200 时 komi=7.5 会有约 0.34 目的量化误差。所以「一份权重通吃」不是好方案，
应该按用途分：

- **常规对局权重**：`--global-fill 20`（komi 分辨率 0.156 目，几乎无损）；
- **极端 komi 权重**：`--global-fill 200`（分辨率 1.57 目）——但极端 komi 下胜负
  早已悬殊，1.57 目的分辨率对决策影响可以忽略；
- 若两份都嫌麻烦且极端场景要求高精度，该场景直接用**非量化**模型（fp16/float32
  或 Eigen），int8 本来就是拿精度换速度。

#### 「一份 ±200 的权重日常下 7.5 贴目」实测：会明显变弱，但**不是因为 komi**这个组合值得单独测，因为直觉上"komi 只是差 0.34 目"应该无关紧要，实测却不是：

同一批 12 个留出真实局面（komi 全是 ±7.5），三个 dlc 对比（policy 张量）：

| 权重 | policy KL | max\|Δ\| | **top-1 选点一致** |
| --- | --- | --- | --- |
| float32（基准） | — | — | — |
| **int8，校准 ±20** | 0.0926 | 1.60 | **10/12（83%）** |
| **int8，校准 ±200** | 0.2975 | 3.24 | **7/12（58%）** |

变差很显著。但隔离实验证明**根因不是 komi 的量化误差**：拿 float32 模型跑同一批
局面，只把 komi 输入从 7.50 改成 7.84（±200 编码下 7.5 会被量化成的值，误差
0.34 目），输出几乎不变——**policy KL=0.00028、top-1 一致 12/12**。

真正的原因是**极值校准样本污染了内部激活的量化范围**。为了让 rowGlobal[5] 覆盖
±10，校准集里那两行"komi=±200"的样本会把网络**下游**激活值撑大一个量级
（`k200` vs `k20` 的编码跨度比）：

| 张量 | ±20 权重跨度 | ±200 权重跨度 | 比值 |
| --- | --- | --- | --- |
| `rconv1/pre/mask` / `rconv1/actv1` | 3.117 | **40.758** | **13.1×** |
| `rconv2/actv1` | 3.463 | 34.693 | 10.0× |
| `sv3/b/324` | 2.864 | 23.238 | 8.1× |
| `valuehead/v/gpsum` | 2225.8 | 15449.3 | 6.9× |

跨度涨 7-13 倍 = 那些张量的量化分辨率掉 7-13 倍，整个网络精度跟着掉。

**所以「一份权重通吃」在 int8 上做不到无损**，两个可行方向：

1. **分两份权重**（推荐）：常规 ±20、极端 ±200，按 komi 切换。两份都 22.6MB，
   切换成本很低。
2. **只扩输入、不扩内部**：需要让量化器对输入用指定编码、内部仍自动优化。`snpe-dlc-quant`
   做不到（`regular` 严格取 min/max 会被极值污染，`enhanced` 又会把极值当噪声裁掉，
   实测极值只剩内部张量的影响而输入仍停在 ±0.5）；官方路径是
   `qairt-converter --quantization_overrides` 在**转换阶段**写入输入编码，再配
   `snpe-dlc-quant --override_params` 保留，需要从 ONNX 重转一遍。

（komi 分辨率=1.57 目时，常规 komi 的 0.34 目误差主要影响**形势判断的绝对值**，
对**着法选择**影响较小——搜索会用胜率反馈部分抵消，但不如专用权重干净。）

#### 那「只按 7.5 校准」会不会更准？—— 压不下去，而且**朴素真实校准就是最优**

一个自然的想法是"我日常就下 7.5，把窗口收到 ±7.5 应该更准"。**做不到，而且不需要**：

InputGlobal 是 **19 维共用一个量化参数**，而决定窗口宽度的不是 komi 那一维，是
**索引 18 的 komi parity wave**（`fillRowV7` 里 `rowGlobal[18] = wave`）。实测 62 个
真实局面逐维统计：

| 维度 | 特征 | min | max |
| --- | --- | --- | --- |
| 5 | komi/20 | -0.375 | 0.375 |
| **18** | **komi parity wave** | **-0.500** | **0.500** |
| 其余 17 维 | pass/规则/encore 等标志 | 0 | 0 |

wave 是 komi 奇偶性的三角波，komi=7.5（奇棋盘不可和）正好取到 ±0.5。所以：

- `--global-fill 7.5` 实测产出的窗口**仍是 ±0.5**（被 wave 顶住，fill 值比它小，无效）；
- 强行压到 ±0.375 会**截断 wave**——62/62 个真实样本的元素 18 全部被 clip。

三个窗口在 komi ±7.5 真实局面上的实测（12 个留出样本，policy）：

| InputGlobal 窗口 | komi 覆盖 | komi 分辨率 | policy KL | top-1 一致 |
| --- | --- | --- | --- | --- |
| **±0.5（朴素真实校准，不加 `--global-fill`）** | **±10** | **0.078 目** | **0.0778** | **11/12** |
| ±1.0（`--global-fill 20`）| ±20 | 0.157 目 | 0.0926 | 10/12 |
| ±10（`--global-fill 200`）| ±200 | 1.57 目 | 0.2975 | 7/12 |

**结论：不加 `--global-fill` 的朴素真实校准就已经是精度最优的日常配置**（窗口被
wave 自然定在 ±0.5 = komi ±10，分辨率 0.078 目）；加 fill 只是用精度换 komi 范围。
所以权重的正确分层是：

| 用途 | 做法 | komi 覆盖 | 分辨率 |
| --- | --- | --- | --- |
| **日常（推荐默认）** | 真实校准，**不加** `--global-fill` | ±10 | 0.078 目 |
| 需要稍大 komi | `--global-fill 20` | ±20 | 0.157 目 |
| 极端 komi | `--global-fill 200` | ±200 | 1.57 目（且内部激活被撑大，见上）|

日常这份**不需要额外动作**，就是 `scripts/quantize_dlc.py --input-list <真实校准>` 的
输出；我们此前部署的 `20b_int8_k20`（±20）反而是次优的，日常场景应换回朴素真实校准版。

#### 混合精度能同时解决「极端 komi」和「精度」——代价是速度

前面说"一份权重通吃做不到无损"，那是指**纯 int8**。换成**混合精度**就没有这个矛盾了：
`snpe-dlc-quant` 本身支持 8/16 位（`--act_bitwidth` / `--weights_bitwidth`），实测

```bash
snpe-dlc-quant --input_dlc 20b_full.dlc --output_dlc 20b_act16.dlc \
    --input_list <含 komi±200 极值行的校准> --act_bitwidth 16
```

产出 **权重 int8 + 激活 uFxp_16**，dlc 仍是 22.6MB（权重没变大），而 InputGlobal 变成：

```
InputGlobal  uFxp_16  min -10.0002  max 9.9998  scale 0.000305
                     -> komi ±200，分辨率 0.0061 目
```

**一套权重同时拿到 ±200 的范围和 0.006 目的分辨率** —— 比纯 int8 覆盖 ±200 时的
1.57 目好 **257 倍**，甚至比纯 int8 覆盖 ±10 时的 0.078 目还好 13 倍。

精度实测（12 个留出真实局面，policy，float32 为基准）：

| 权重 | policy KL | top-1 一致 |
| --- | --- | --- |
| 纯 int8，±10 | 0.0778 | 11/12 |
| 纯 int8，±200 | 0.2975 | 7/12 |
| **混合：权重 int8 + 激活 uFxp_16（±200）** | **0.0437** | 10/12 |

混合精度不仅解决了 komi 范围，**整体精度还比纯 int8 更好**（KL 0.0437 最低）。

**代价是速度**：同一 20b 权重，**520 nnEval/s**（纯 int8 是 944），即 **-45%**。16 位激活
在 HTP 上就是更贵。所以合理的用法是按场景选：

| 场景 | 权重 | 速度 | komi |
| --- | --- | --- | --- |
| 日常对局 | 纯 int8，朴素真实校准 | 944 | ±10 |
| **需要极端 komi，可接受较慢** | **混合 act16** | 520 | **±200 @0.006 目** |
| 极端 komi 且要快 | 纯 int8 + `--global-fill 200` | 944 | ±200 @1.57 目 |

**引擎侧已支持**（`cpp/neuralnet/snpebackend.cpp`）：`uFxp_16` 的编码类型是 TF16（type=11），
和 fp16 一样是 `elemSize==2`，靠 **`step>0` 区分**——`step>0` 是 16 位定点（`TfN(stepFor0,
step, 16)`，码空间 0..65535），`step==0` 才是 fp16（`FloatN(16)`）。实测 `stepFor0`
推导正确（InputGlobal 得 32768、output 得 61901/65535），5 输出绑定正常、落子合理
（第一手 C19 与 float32 一致）。

**可以直接覆盖 ±362**（引擎自身的 komi clamp 上限 = 棋盘面积+1）：用
`--global-fill 362` + `--act_bitwidth 16`，得到

```
InputGlobal  uFxp_16  komi ±362, resolution 0.011 目
实测 policy KL=0.0433, top-1 10/12   （与 ±200 的 0.0437 持平）
```

也就是说 **16 位定点一次就能覆盖引擎允许的全部 komi 范围，且精度几乎不损失**
（0.011 目 vs 只覆盖 ±20 时纯 int8 的 0.156 目还好 14 倍）。速度仍是 520 nnEval/s。

#### 20b 上 tflite/QNN 其实更快——但它的 komi 量化范围有坑

同样 20b，两条后端的历史实测是 **tflite/QNN 1098 nnEval/s > SNPE 944**，所以
`tflite` 才是 20b 的主力路径。但检查量化参数时发现现有 tflite 模型的
`InputGlobal` 是 **per-tensor** 单 scale，范围只有：

| 模型 | InputGlobal 量化范围 | 等效 komi |
| --- | --- | --- |
| `20b_int8.tflite`（1098 那个）| 0.0 .. 2.00 | **0 .. +40，负 komi 全被截断** |
| `pool_int8_asym.tflite` | -0.029 .. 1.79 | -0.6 .. +36 |

komi 是 `selfKomi/20` 而 `selfKomi` 是**当前行棋方视角**，白方为负——所以现有
tflite 模型在白方评估时把 komi 一律截成 0，等价于系统性偏差半个 komi。这是
速度测试看不出来的（`nnEval/s` 与它无关），必须查量化参数才会暴露。

已试过用真实校准（`--rep-dir` 指向含 komi±362 极值行的 npy）重新量化 20b tflite，
结果范围仍是 0..2.2 —— 和 SNPE 侧的 `--use_enhanced_quantizer` 同样的毛病：
**量化器把极值当离群值裁掉了**。所以 tflite 路径要拿到宽 komi 范围，需要
（a）关掉/绕开那套范围优化，或（b）改用 TFLite 的 **16x8 量化**（16 位激活 +
8 位权重，官方支持的混合精度方案）。这两条都还没验证，是 tflite 侧的待办。

#### 关键：App 自己的 20b.tflite 用的是「float32 I/O + int8 内部」

沿着 komi 范围问题去查 App 自带的模型，发现它根本不是 int8 I/O：

```
D:\DS\go\20b.tflite（App 内置，25.4MB）
  tensor dtypes: INT8×245, INT32×57, FLOAT32×5
  inputs : swa_model/BiasAdd, swa_model/Reshape_3,
           swa_model/mask_sum_hw_sqrt, swa_model/inv_mask_sum_hw   ← 全是 FLOAT32
  output : swa_model/add_93                                        ← FLOAT32
```

**float32 进、float32 出、中间 int8** —— 这是 TFLite 标准的「全整数量化 + float I/O」。
对照我们自产的模型（`pool_int8_asym` 输入是 `INT8`）和参考 dlc（4961 个张量全
`Float_16`、零量化编码，即纯 fp16）：

| 模型 | I/O 精度 | 内部 | komi 范围 |
| --- | --- | --- | --- |
| App 内置 `20b.tflite` | **float32** | int8 | **不受限**（根本没量化 I/O）|
| 我们自产 tflite | int8 | int8 | ±40 且负值被截断 |
| 参考 `kata1-tf3-*.dlc` | Float_16 | Float_16（纯 fp16）| 不受限 |

**所以 komi 被限制住是我们自己选的 int8-I/O 造成的，不是量化的必然。**
正确做法是照 App 的样子做 **float32 I/O + int8 内部**：

- komi **完全不受限**（不用 `--global-fill`，也不用 16 位定点）
- 只在图的入口/出口各做一次 float↔int8 转换，内部仍全 int8，速度基本不损
- **引擎无需改动**：float I/O 走的就是 `wrapAndAdd` 里 `elemSize==4` 的现成分支

这也说明前面那条 act16（520 nnEval/s、±362）其实是绕远路——正确的解法在
I/O 类型上，不在激活位宽上。**待办：把 tflite 量化流程改成 float32 I/O**，
届时一份权重即可覆盖任意 komi 且保持 int8 速度。

**原版 b28 的做法（2026-12-08，直接分析 aki65 v1.23.1 release 的 `kata1-zhizi-b28c512nbt-muonfd2.dlc`）**：
它是纯 int8（`uFxp_8`），但图里**没有 `InputGlobal`**，输入是
`transformed_bin_inputs`（空间特征）、`ginputresult`（全局投影结果）、
`inv_mask_sum_hw` / `mask_sum_hw_sqrt`（mask 标量）。即 `ginputw` 和 mask 归约都在
**图外**用 float 算好再喂进去，komi 从不进入 8 位量化图。

我们照做了（提交 `14024ca7`：SNPE 后端识别 cTrunk 大小的非标准输入，CPU float 算
`computeGlobalEmbedding` 再按该层编码量化）。trunk 用 `ginputresult` 输入、头部权重
从存根读，测试机实测：

| trunk 配置 | HTP vs CPU trunk 相关（komi 7.5）| komi 361 |
| --- | --- | --- |
| int8 激活 + ginputresult | 0.75 | 0.72 |
| **16 位激活 + ginputresult** | **0.996** | **0.998** |

HTP/CPU 的 std 也一致（1.37 vs 1.38），komi 变化两边反应一致。交付里
`_d16g`（16 位激活）和 `_i8g`（纯 int8，更快但 0.75）就是这一族；存根里注入了
`ginputw` 权重（nbt 官方文件本身不含这一块）。

**SNPE 侧同样可以做 float I/O（2026-12-07 实验，未定稿）**：

```bash
qairt-quantizer -i b18_trunk_f32.dlc -o b18_trunk_fio_i8.dlc \
    -l calmix_dlc.txt --preserve_io_datatype
```

产物 `snpe-dlc-info` 显示 3 个输入和 trunk 输出都是 `Float_32`、内部 int8
（多出 Convert 层），komi 从结构上就不受 int8 输入窗口限制。但 V73 测试机上 HTP 与
CPU 的 trunk 输出相关性仍然很差（komi 7.5 时 corr 0.10，std 3.8 vs 1.4），还不能作为
交付默认；需要先在 K90 上复测再定。

**16 位激活（`--act_bitwidth 16`）是 V73 上数值对齐的钥匙（2026-12-07 实测）**：

| trunk dlc（V73 HTP vs CPU trunk corr，komi 7.5）| corr | 说明 |
| --- | --- | --- |
| int8 默认（`b18_trunk_i8`）| **0.09** | 崩溃 |
| int8 + mse/cle（`i8b/i8c`）| **0.81 / 0.89** | 有改善但不够 |
| **16 位激活（`a16`）** | **0.99** | 对齐（max\|diff\| 1.75）|
| 16 位激活 + fill362（`a16f`，有子局面）| **0.41** | fill 把内部激活撑大、精度掉下来 |

`a16f` 的 InputGlobal 编码 `-18.1..18.1`（komi ±362、分辨率 0.011 目），HTP execute
9ms，但精度明显低于 `a16`（输出 step 0.06 vs 0.002，差 30 倍）：实测同一局面
（C4/Q4 后）value 从 CPU 的 25% 胜率飘到 60%，K90 App 上甚至到 92%。
**交付策略（2026-12-09 定稿）**：默认用 `_d16g`（16 位激活 + ginputresult，komi 不受限，HTP/CPU 0.996）；
`_i8g` 是同结构的纯 int8（最快，但精度只有 0.75）；`_d16` = a16（komi ±10）、`_d16w` = a16f（极端 komi ±362）
是旧的 InputGlobal 方案，仅留作对照。四个都在交付目录里；K90 App 上的最终复测待设备上线后进行。

**K90（SM8850/V81）进展与未决问题（2026-12-10）**：
- 旧 APK（12/8 引擎）加载 `_d16g` 报 `SNPE input layer 'ginputresult' does not match a KataGo
  export input`——12/8 构建早于 gEmbed 判断逻辑，测试机（12/9 构建）同一模型正常。
  用 12/9 引擎重打包 APK（同 debug 证书，v1+v2+v3 验签通过）安装成功，App 内
  初始化正常（HTP skel 加载、cache 生成、`GTP ready`）。
- 但用户实测**选点乱跳**（单 visit 选点在几个点间晃）。已开文件调试开关
  （`kt_capture_stderr`、`kt_head_dbg_path`）准备拉 `kt_head.dbg` 做逐段对比
  （trunk/P1RAW/G1RAW/POL），设备随后掉线，待复测。
- 待回答的关键问题：**V81 HTP 的 16 位激活数值是否与 CPU 一致**（V73 是 0.996，
  V81/DSP 版本不同可能有差异）；以及 K90 上单次 trunk execute 曾出现 ~3.4s 的
  异常慢（旧引擎日志 stage1/execute 计时异常，疑似 CPU 回退或重试），需用新引擎
  的 `kt_timing.txt` 复核。

另：K90 上本仓库 CLI 二进制 `gtp` 子命令会静默退出（`version` 正常），卡在 K90 的
运行环境环境变量上，最终以 App 内复验为准。

### 部署陷阱：App 重装会同时打断三件事（发版必看）

App 重新安装后引擎突然不能用 SNPE/QNN，排查下来是**三个独立问题叠在一起**，
而且前两个的报错都指向"skel 加载失败"，很容易误判：

| 变化 | 症状 | 修法 |
| --- | --- | --- |
| UID 从 `u0_a389` 变成 `u0_a390` | 我们推到 `files/` 下的文件属主不对，App 读不到 | 脚本里**动态取** `stat -c %u:%g <appdir>`，不要硬编码 UID |
| `files/app/hexagon/` 只剩 QNN 的 skel | `libSnpeHtpV73Skel.so` 不见了（原版 App 走 QNN，不带 SNPE skel）| 补 SNPE skel；QNN 路径不受影响 |
| `gtp.cfg` 被重置 | `gtpForceMaxNNSize` 丢失，小棋盘又崩 | 重装后重新写入 |

**最隐蔽的一个**：`ADSP_LIBRARY_PATH` 在 HYBRID 构建里会被**重置**。
实测日志顺序（同一个进程）：

```
line 2  HYBRID: ADSP_LIBRARY_PATH = /data/data/<pkg>/files/app/hexagon  (我们设的)
line 5  SNPE: incoming ADSP_LIBRARY_PATH = ;/system/lib/rfsa/adsp;...    (两行后就被改回去了)
```

原因是 LiteRT/QNN 的 `globalInitialize()` 在 dlopen 时会触发 **FastRPC 的一次性
初始化**，它读完 `ADSP_LIBRARY_PATH` 就把变量**重写成平台默认值**；之后 SNPE 后端
再设已经太晚，DSP 永远找不到 skel（`loadRemoteSymbols failed with err 4000`）。
对比实验证明与 skel 本身无关：**同一个 skel（md5 相同）用 `snpe-net-run` 能正常加载**。

现在的处理（`hybridbackend.cpp`）：
- `resolveHexagonDir()` 优先**从自身库路径推导** App 的 hexagon 目录
  （`/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so` → `/data/data/<pkg>/files/app/hexagon`），
  不再信任被改写过的继承值；
- 一个 `__attribute__((constructor))` 在 **main 之前**设置一次（FastRPC 可能在
  任何显式初始化之前就碰 DSP）；
- `globalInitialize()` 里在 LiteRT 之后、SNPE 之前**再恢复一次**。

**另有两条环境事实值得记住**：
- **运行引擎的 UID 会影响 DSP 访问**：同一份配置用 root 跑报 568 条 skel 错误，
  换成 App 自己的 UID 跑降到 2 条。测试必须用 App 的 UID 才有意义。
- **`files/` 下新建目录的 SELinux label 会缺 App 的 MLS categories**
  （App 自己的是 `app_data_file:s0:c134,c257,c512,c768`，新建的是 `s0`），
  `restorecon` 也补不回来——这类文件应当由 App 自己创建，或用
  `chcon` 复制 App 的完整上下文。

**对发版的结论**：引擎必须**自包含**或**完全由 App 提供环境**，不能依赖
"用户设备上恰好存在某个 skel"。具体是两条路：
1. **发布包自带运行库**（SNPE 全套约 125MB：`libSNPE.so` + `libSnpeHtpPrepare.so` +
   stub + skel，模型包解压到 App 私有目录时由 App 创建，label 自动正确）；
2. **主推 tflite/QNN 路径**——App 本来就自带完整 QNN 栈且日常在用，
   零额外依赖，而且 20b 上 QNN 本来就比 SNPE 快（1098 vs 944 nnEval/s）。

**发版前必须做的验收**：在一台**干净安装**的设备上跑完整回归（重装 → 部署 →
实际对局），因为在开发机上"看起来好的"环境往往已经被手工改过。

### 最耗时的一个假象：`su <uid>` 测试 ≠ App 真实环境

排查"为什么 dlc 加载不了"时，`su <AppUid>` 起的引擎报了几千条
`library "libcdsprpc.so" not found ... in namespace (default)` + skel err4000，
据此追了 FastRPC、ADSP_LIBRARY_PATH、SELinux label 一整轮。**这些失败是测试
方法本身造成的**：

- `libcdsprpc.so`（FastRPC 客户端）**本来就在** `/vendor/etc/public.libraries.txt`
  里，真实 App 的 linker namespace 可以按名访问它。证据是时间线：用户在 `00:52`
  报告"App 跑 20b tflite 正常"，而我们把 `libcdsprpc.so` 复制进 App lib 目录是
  `01:09` 的事——**那之前 App lib 里没有这个库，App 照样跑通了 QNN/DSP**。
- `su <uid>` 派生的进程用的不是 App 的 classloader namespace：按名搜不到 vendor
  公开库，绝对路径 `/vendor/lib64/...` 也会被拒。同样的二进制、同样的模型，
  `su` 起来满屏报错，App 里跑得好好的。
- 由此，之前那条 `t12`（`SNPE inference execution failed`，00:41）也是 `su`
  测试的产物，不能当作"App 会失败"的证据；`00:48:59` 那次"一直初始化"更可能是
  **11b 首次 HTP 编译慢**（86MB transformer，1–2 分钟），不是崩溃。

**给引擎加的自愈**（`snpebackend.h: snpeEnsureFastrpcLoaded()`）：启动时先按名
`dlopen("libcdsprpc.so")`，失败再试 `/data/data/<pkg>/files/lib/`（release 包可把
库解压到这里）和 `/vendor/lib64/` 绝对路径，都不行才打 WARNING；幂等，且在第一次
QNN/SNPE 初始化之前跑。注意 **Android 不允许从 App 私有数据目录 dlopen**——实测
`files/lib` 下即使 owner 和 SELinux label 全对也加载失败，所以这条只是兜底，
真正的保证是真实 App namespace 对公开库的访问。

**测试规程**（避免再浪费时间）：
- 验证"App 会不会坏"必须**在 App 里操作**，`su <uid>` 只能验证引擎自身逻辑；
- 首次加载要给 HTP 编译留1–2 分钟，别把"编译中"当成"卡死"；
- App lib 目录（`/data/app/...`）root 可写但**重装即丢**——凡放这里的文件都要
  假设它会消失。

### 性能：已反超 BadukAI 原版（同机同模型同场景）

同机对照（小米 13 Pro / SM8550 / **20b 权重**，双方都是 App 内置的那份 `20b.tflite`）。
**CPU 频率已锁死**（`performance` governor，min=max，温度 27°C 无降频），
口径为**空盘、8 线程、每手思考 8 秒、连续 10 手**（GTP `time_settings 0 10 1`）：

| | BadukAI 原版 | 我们 |
| --- | --- | --- |
| 空盘首手 | 1670 v/s | **2018 v/s（1.21×）** |
| 10 手平均 | 1670 v/s | **3112 v/s（1.86×）** |
| NN evals/s | — | 1066 |

原始数据（`Root visits` / `Time taken`，来自 `logSearchInfo`）：

```
手  时间(s)  visits  NN rows   v/s
 1   8.007   16157     8577   2018   ← 空盘首手，与原版同场景
 2   8.008   16169     8540   2019
 3   8.007   13315     8576   1663
 4   8.008   17070     8578   2132
 5   8.007   23508     8568   2936
 6   8.007   24430     8572   3051
 7   8.007   28788     8475   3595
 8   8.006   39324     8520   4912
 9   8.008   45978     8465   5742
10   8.008   24435     8501   3051
合计 80.072  249174    85372
```

**自研量化 b20 全 int8 实测（K90 Pro Max / 骁龙 8 Elite Gen 5 / HTP v81 / App 内）**：
用本仓库管线转出的 `b20c256x2` 全 int8（22.7MB，int8 权重+激活、float32 IO）在 App 里
10 秒分析约 **25000 visits → ≈2500 v/s**（空盘，单 NN 线程，QNN delegate 缓存已生效）。
首启会编译一次 HTP 图（`cache_dir` 默认开，落在模型目录上一级），之后 RESTORE 秒开。

> 注意：上面 SM8550 那组数（2018/3112 v/s）来自**另一台设备**（小米 13 Pro / 骁龙 8 Gen 2 /
> v73）配 App 内置 20b；本组 2500 v/s 是 K90 Pro Max + 自研 int8，**两台机器、两代 HTP、
> 两种模型格式，不能直接横比**。可比的是同一台 K90 上：早先的 dynamic-range 版（fp32 激活）
> 数值错误无法用，全 int8 版既正确又达到 ~2500 v/s——**在 v81 上全 int8 是唯一可行形态**。

**怎么读这些数**：

- **`v/s` 含缓存复用**，同一手的 `visits ÷ NN rows` 从 1.88 涨到 5.43（局面越不对称、
  重复子树越少，比值越高）。所以 v/s 的波动（1663 → 5742）**不是速度变了**，是缓存命中率变了。
  同模型同搜索算法下原版的缓存行为一致，**v/s 对比才是公平的**。
- **`NN evals/s` 才是硬件指标**：十手全部稳定在 1066（每手 8465~8578 行 ÷ 8s），
  正好顶着 `runMutex` 锁内 `input 0.01 + invoke 0.88 + read 0.02 = 0.91ms` → 1099/s 的天花板。
  说明 8 个 NN 线程已把 NPU 打满。

**为了让原版的 1670 可比，注意它测的也是 v/s**（不是 nnEval/s）。早期 README 里
"1637 evals/s" 与 "544 evals/s" 的对照把两个不同口径混在一起了，已作废。

### 自研量化模型的 v/s（同口径实测）

换算关系：**`v/s = nnEval/s × 复用系数（visits ÷ NN rows）`**——nnEval/s 是硬件
吞吐，复用系数由棋路决定（同一手内重复子树走 NN 缓存，不产生行）。

同口径（空盘、8 线程、每手 8 秒、10 手，`logSearchInfoForChosenMove=true`、
去掉 `maxVisits=500` 封顶才能吃到时间预算），自研量化模型（invoke 0.81ms 快图）：

```
手   时间(s)  visits   NN rows   v/s
 1   8.008    11948     8863    1492   ← 空盘首手
 2   8.006    18643     8796    2329
 ...
10   8.003    26082     8789    3259
合计 80.05   260166    87898   3250   ← 10 手平均
rows/s = 1098（与 benchmarknn 的 1099 吻合）   复用 = 2.96
```

| | 我们（自研量化，1098 rows/s） | 参考权重（1066 rows/s） |
| --- | --- | --- |
| 空盘首手 | **~1470 v/s**（复用 1.33，3 次 1435~1501） | 2018 v/s（复用 1.88） |
| 10 手平均 | **3250 v/s**（复用 2.96） | 3112 v/s（复用 2.92） |

**读法**：硬件 rows/s 1098 > 1066、10 手平均 3250 > 3112，速度达标；**空盘首手
1470 < 2018 不是 NPU 慢**（rows/s 反而更高），是复用系数掉了——空盘高度对称，
参考权重的搜索树重复子树多（缓存命中多），量化后策略微变、对称平局被打破，
重复子树变少。这是棋路/搜索行为差异，同模型同算法下不可比时要先看 rows/s。

### 这 3 倍是怎么追回来的

起点 600 v/s（nnEval/s 也是 600，说明当时完全没有并行），三处改动：

1. **头线程数 4 → 1**（`nnhead.cpp`，commit `0492373b`）
   `runMutex` 把整段串行，同一时刻只有一个线程在算头，OpenMP 开 4 个线程纯属给自己加栅栏。
   实测单 NN 线程 599 → 728 evals/s（+21%），多线程 644 → 741（+15%）。

2. **`runMutex` 收窄到「写输入 → invoke → 读输出」**（commit `fc45143a`）
   头和策略组装只碰 per-thread 的 `outputTensors`/`raw`（`createComputeHandle` 每个
   NN server 线程各一份，见 `nneval.cpp:675`），移到锁外即可与别的线程的 NPU 推理重叠。
   多线程 742 → **1070 evals/s（+44%）**，且 `sum-of-per-thread ≈ wall`（之前 5955 vs 742，
   8 倍差距全在排队）。输出逐位校验不变（`max_abs_diff = 0.0`）。
   **曾经收窄到只包 Invoke 就挂死 120s，真凶是 `HeadPool::run()` 的单一 job 槽位**
   （两个线程互相覆盖 `job_`/`remaining_`，`cvDone_` 永远等不到），不是 QNN 并发进 delegate
   —— 旧注释归因错了，现已给 `HeadPool` 单独加 `concurrentMtx_`。

3. **默认 `numSearchThreads = 8`**（commit `1cbf548c`），与参考 App 对齐，见 `gtp_example.cfg`。

### 剩余瓶颈：`invoke 0.88ms`，已贴近 NPU 算力上限

```
锁内: input 0.01 + invoke 0.88 + read 0.02 = 0.91ms → 天花板 1099 nnEval/s（实测 1066）
锁外: head 1.13ms → 5 大核 / 1.13ms ≈ 4425/s，不再是限制
```

已排除的方向（都实测过，别再试）：

- **QNN delegate 参数**：`htp_performance_mode` 扫 0/1/2/3/5 → invoke 3.23/0.97/**0.91**/0.97/2.58ms，
  我们默认的 2（SUSTAINED）已是最优；`htp_use_conv_hmx` 0/1、`htp_optimization_strategy` 0/2/3 全平。
- **NNAPI**：设备是 **Android 16（SDK 36），NNAPI 运行时已被移除**（全系统只剩 11KB 的
  `libneuralnetworks_packageinfo.so`）。原版的 `StatefulNnApiDelegate` 在这台机器上同样不可用，
  它的 gtp_logs 显示回退 Eigen CPU——**README 早期"原版走 NNAPI 所以快"的猜测不成立**。
- **SNPE / `.dlc`**：App 自带的 `kata1-tf3-b11c768*.dlc` 在 `Build` 阶段失败
  （`No backend could validate Op=... Type=RmsNorm`，三个后端都不认），原版 App 同样失败
  （其 gtp_logs 的 `No SNPE model created` 就是这个）。主机上只有运行时 `libSNPE.so`，
  **没有 `snpe-onnx-to-dlc` 转换器**（官方 SDK 需 Qualcomm 账号），造不出新 dlc。
- **量化**：那份 `20b.tflite` **内部本来就是 int8**（245 个 int8 张量，只有 4 输入 1 输出是
  float32）。再量化一次权重一个字节不变，只把 I/O 也转成 int8、数值退化到 corr 0.987，收益为零。
- **批量（batch>1）**：用「只剩 conv1」的图测出 QNN 每次 invoke 的**固定开销只有 0.12ms**，
  摊 4 行每行省 0.09ms（0.88 → 0.79ms，约 10%），代价却是改图 + 改后端 + 改 batch policy，
  **不值得**。`NN avg batch size` 实测恒为 1.00093，也印证批量从未发生。

### 自研量化（官网 20b → int8）：1099 evals/s，反超老模型

自己转的 20b int8 全链路跑通后（转换链条见下文），性能演进与对照：

| 阶段 | invoke | nnEval/s | 精度 corr（vs f32 源） |
| --- | --- | --- | --- |
| float32 | 2.64 ms | ~364 | — |
| 只量 CONV 的 int8 | 2.23 ms | — | 0.99691 † |
| 全算子 int8（对称激活） | 1.41 ms | 663 | 0.99040 |
| + `htp_use_fold_relu=1`（已默认） | 1.35 ms | 691 | 0.99040 |
| + 激活改非对称（`symmetric: False`） | 0.95 ms | 943 | 0.99333 ↑ |
| **+ 满盘走免掩码快图（双模型派发）** | **0.81 ms** | **1099** | 同上（满盘逐位一致） |
| 参考模型（老 App 的 `20b.tflite`） | 0.88 ms | 1070 | — |

† conv-only 行是早期一次性脚本测得；其余 corr 均可用随仓库的
`scripts/verify_int8.py m_f32.tflite m_int8.tflite` 原样复现（内置种子输入；
与旧口径相差 ±0.0015，结论不变）。

**双模型派发**（引擎特性，`cpp/neuralnet/litertbackend.cpp`）：官方导出每块做 43 个
全张量掩码乘法（老模型一个都没有，这是它剩下的结构性优势），而 **19×19 满盘时
mask 全为 1，这些乘法全是恒等变换**。引擎启动时若发现同目录 `20b_maskless.tflite`
（把那 43 个乘法从图里删掉的变体，I/O 张量名与主图一致才启用），每个 eval 前检查
spatial 第 0 通道是否全非零：满盘 `swap` 到快图，小棋盘留在主图——**`vector::swap`
O(1)，所有写入点零改动**。实测：19×19 = 0.81ms / **1099**（反超 1070），
9×9 = 0.96ms 正确回退主图。数值：满盘两图逐位一致（快图就是删掉恒等乘法），
小棋盘只走主图，完全正确。

**快图怎么造**（一条命令链，产物放主图同目录）：
1. 在 ONNX 上删掉**所有操作数含 `InputMask` 的 `Mul`**——每个的消费者改接到
   另一个输入（掩码被广播，删掉后数据流不断），`onnx.checker` 过了再存；
2. 走与主图完全相同的 `onnx2tf → MLIR 转换 → quantize_tflite.py`（同样的
   `symmetric: False` recipe），产物命名 `20b_maskless.tflite`；
3. 张量名/个数必须与主图一致（同源转换天然一致），引擎绑定时还会逐名复核，
   对不上自动禁用快图。**不要**给它配 `.bin.gz`——头权重仍从主图的 sidecar 读。

**小棋盘要跑起来还需要两个配置**（既有行为，与本特性无关）：NN 缓冲尺寸默认取
对局尺寸，而图固定 19×19，契约检查会不匹配——config 里加
`maxBoardSizeForNNBuffer = 19` + `requireMaxBoardSize = false`（`setup.cpp:136-159`）。

**根因（最后一个假设，也是真凶）：激活的 zeroPoint。** 之前的量化 recipe 没写
`symmetric` 字段，aeq 默认对称方案 → 所有卷积输入/输出 `zp=0`。但 ReLU 后的激活是
非负数据，对称量化把量程白白浪费一半（精度），更关键的是**它让 QNN/HTP 走了另一条
int8 卷积内核路径**——实测仅此一项就差 0.40 ms（1.35 → 0.95），而且改成非对称后
精度同时变好（corr 0.9916 → 0.9939，max_abs 6.32 → 4.37，卷积输入 zp 变成 −128，
与参考模型形态一致）。权重保持对称（TFLite 双方约定）。修正在
`scripts/quantize_tflite.py` 的 `symmetric: False`。

**这个发现解释了此前所有矛盾**：

- f32 逐算子 profiling 显示"两边卷积 cycles 相等"——因为 f32/fp16 根本没有 zp 这回事，
  只有 int8 才踩这个坑；
- 所有结构假设（节点数、流量、归约改写、删空算子、剪死张量、清动态 shape、
  relu 挪位置、QNN 各种参数）全部无效——成本不在图结构，在**内核选择**；
- 精度一直只有 0.96-0.99——对称方案浪费的量程。

**诊断过程中建立的引擎侧成本模型**（供后续参考，均在锁频下实测）：

```
固定开销（conv1-only 图）             0.12 ms
合成 10×[256,256,3,3] 卷积链          0.32 ms  → 每卷积 ~22 µs（10.7 TMAC/s，与参考相当）
43 个掩码乘法（全张量，~3.7µs/个）     0.16 ms   ← 参考模型完全没有掩码乘法（0 个）
21 个 norm1 bias ADD                   0.04 ms
44 个 RELU                             0.03 ms
```

参考模型**不做逐块掩码乘法**（它的掩码张量只喂 1 个卷积；我们 44 个，来自官方
dumponnx 导出的结构），这是剩下的 ~0.07ms 差距（0.95 vs 0.88）的主要来源——
QNN 有 `Add_conv`（残差可融）但没有 `Mul_conv`（动态掩码无法融进卷积），
这部分是**架构性**的，改图改不掉。

**参考模型的量化方式**（对照用，标准 TFLite 流程的教科书形态）：

- float32 输入 ×4、输出 ×1 + 图内 `QUANTIZE×4 / DEQUANTIZE×1`
  = `tf.lite.TFLiteConverter` 全整数量化的**默认输出**（`optimizations=[DEFAULT]` +
  `representative_dataset`，不改 `inference_input_type` 就是浮点 I/O）；
- metadata 只有 `min_runtime_version`（官方转换器写的），无 signatureDef、无动态 shape。

**它快的根源是网络本身不同，不是量化工具**：

| | 参考模型 | 我们（官网 kata1-20b） |
| --- | --- | --- |
| 模型名 | `swa_model`（自家 TF 管线） | `g170-b20c256x2-s5303129600-d1228401921` |
| 参数量 | **24.92 M**（全部活权重，0 死数据） | **23.41 M**（dumponnx 报 23,483,463 ✓） |
| 3 处全局池化 | **空间金字塔**：MAX_POOL 19→10→5→3→2 + 15×`[64,3,3,64]` 小卷积 | ReduceSum/ReduceMax 直接归约 |
| norm 位置 | 挂在卷积输出上（bias 折进 conv，relu 落在**常量** MUL 上，全尺寸 ADD 仅 21 个） | 挂在残差流上（42 个全尺寸 ADD） |
| 切通道 | STRIDED_SLICE 先切 192/64 再做小卷积 | 直接全通道卷积 |

两边描述符却写着同一个名字——**参数量与结构都对不上，根本不是同一个网络**。

**已排除的方向（每条都有实测数据，别再试）**：

- **QNN delegate 参数**：`htp_performance_mode` 0/1/2/3/5、`htp_use_conv_hmx`、
  `htp_optimization_strategy` 0/2/3、`htp_precision` 0/1/2 全平；只有
  `htp_use_fold_relu=1` 有效（−4%，已默认）。
- **阻塞等待**：invoke 期间线程 CPU 时间 = 墙钟（两边都是），不是在等 DSP 返回。
- **CPU fallback**：181/181 委托、1 分区，QNN 日志开到 level 4 无任何 fallback 字样。
- **节点数 / 流量 / 量化粒度**：均逐项比对，一致或我们更少。
- **图结构改写**（每项都验证数值等价后实测）：归约→池化、摘 93 个空 QUANTIZE、
  死张量 404→311 剪枝、清 173 个动态 `shape_signature`、清 signatureDefs/hasRank、
  关每次 `AllocateTensors`、norm 折进卷积、relu 从 ADD 挪到 mask-MUL —— **全部无变化**；
  删 21 个 norm1 bias ADD 只值 0.04 ms；反向插 44 个 `MUL(1.0)+RELU` 对齐老模型形态
  反而 +0.05 ms（元素级算子在 int8 下本来就便宜）。
- **QNN tiling 警告**：两边一样多（148 vs 144），不是我们独有的问题。
- **工具**：QNN `profiling=1` 需要 delegate 没装的 reporter；本机 simpleperf 事件全被禁；
  QNN CPU 后端 `delegate application failure`——**三条看内部的路都断了**。

### 逐算子 profiling：差距不在卷积，在没被融合的全张量 RELU

上面"三条看内部的路都断了"是当时的状态，后来找到了第四条路——**不需要 Qualcomm 账号**：

**QAIRT（QNN）SDK 社区版有免登录直链**（sherpa 文档给的，1.4 GB，23 MB/s 下完）：

```
https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.40.0.251030/v2.40.0.251030.zip
```

包里 QNN 工具、SNPE 工具（含 `snpe-onnx-to-dlc`，补上阶段 3 缺的转换器）、aarch64-android 版
`qnn-net-run`/`qnn-profile-viewer`、hexagon-v66~v81 skel 全齐。解压到 `D:\DS\tools\qairt\`。

**从 .tflite 到逐算子 cycle 的完整链条**（每一步都踩过坑，脚本在 `D:\DS\tools\qairt\work\`）：

```
1. int8 tflite → f32        dequant_tflite.py
   （aeq 出来的 per-channel int8 转不了 onnx；顺带补空 shape 字段——
     原始 20b.tflite 里就有 shape 缺失的张量，TFLite 容忍但转换器不容忍）
2. tflite → onnx            tflite2onnx 0.4.1 + 四个补丁
   · fakeBroadcast 同名 helper 张量撞车 → 每次调用唯一命名（site-packages/op/binary.py）
   · 无 DIV 支持（opcode 42）→ 加进 TypeMapping
   · PAD 的 pads 常量被多个 PAD 共享，第二次进来 shape 已被摊平 → 加幂等守卫（op/padding.py）
   · strided_slice 的 ends 带 TFLite mask 语义（0/22 = "到头"），ONNX 无 mask →
     按声明的输出形状重建 ends（否则 dim0 切成 [0:0]，形状推断直接失败）
   —— QAIRT Windows 包的 tflite 前端根本不能用：它继承 relay 前端，要 tvm_runtime.dll，
     而这个包只带了 Linux 的 libtvm.so（45 MB），没带 Windows dll
3. onnx → QNN                qnn-onnx-converter（ONNX 前端不 import tvm）
   → model.cpp + model.bin（tar，内含 *.raw 权重）
4. 编 aarch64-android 模型库  build_model_so.py
   （qnn-model-lib-generator 在 Windows 上写死 is_available()=Linux 且用 `export`，
     直接用 NDK clang 手动复刻 Android.mk：4 个 cpp + 每个 .raw 用
     llvm-objcopy -I binary 转 .o——输入路径必须是 obj/binary/X.raw，
     符号名 _binary_obj_binary_X_raw_start 才和生成的 cpp 对得上）
5. 设备上跑                 qnn-net-run --profiling_level detailed
   · skel 必须是 **v73**（SM8550 = 8 Gen 2 = Hexagon V73，不是 V75！用错直接 Device Creation failure）
   · qnn-profile-viewer → CSV（含每个 OpId 的 CYCLES 硬件计数器）
```

**结论（每模型 20 次推理，取硬件 cycle 计数）**：

| | 我们 | 老模型 |
| --- | --- | --- |
| **卷积（含融合块）总 cycles** | **3.01 M** | **2.96 M** ← 差 1.6%，**卷积没问题** |
| 独立 RELU | **1.93 M**（48 个，均 40K） | 1.22 M（86 个，均 **14K**） |
| **≥50K cycle 的独立元素级算子** | **25 个 = 2.13 M** | **8 个 = 0.53 M** |
| 总 cycles | **6.23 M** | **4.97 M**（我们 +25%） |

**差距几乎全部来自"没被融合的全张量元素级算子"**（2.13M − 0.53M = 1.60M ≈ 总差 1.26M），
卷积贡献 ≈ 0。**这修正了本文档早先"我们的卷积内核慢 1.75 倍"的错误归因**——那是用
"invoke 减去估算的元素级开销"倒推的，把元素级的成本错记到了卷积头上。

**根因是结构**：看老模型的算子名就明白——`swa_model_add_36_Conv2D_64_mul_49_add_36_ReadVariableOp1`
是 QNN 融合出的一个块（add+conv+mul+add 同一内核）。它的 norm 是
`CONV → MUL(scale)+RELU`，relu 紧贴卷积 → 融进去；我们的 norm1 是
`残差 → ADD(bias)+RELU → MUL(mask) → CONV`，**relu 前面是 ADD、后面隔着 mask-MUL，
两边都接不上，QNN 只能单开内核**——每个 ≈92K cycle（19×19×256 = 92416 元素 ≈ 1 cycle/元素，
整张量读写一遍）。这与引擎里的观测吻合：图准备日志 `q::ReluMinMax` 被切 **107 次**，老模型 **0 次**。

注意本实验是 **f32**（per-channel int8 转不了 onnx，只能反量化后比），引擎跑的是 int8——
int8 下 RELU 更便宜（引擎里 `fold_relu` 只省 4% 就是这个原因）。
**这个 f32 实验后来被引擎侧的 int8 诊断取代了**：真正的差距根因是激活量化用了对称
方案（zp=0）导致 HTP 走慢内核，见上文「自研量化」一节——f32/fp16 没有 zp 概念，
所以这个实验永远看不到真凶，留着是为了说明"结构假设为什么全部扑空"。

**测量方法上的坑（重要）**：安卓默认 `walt` 调度器 + DVFS + 热降频，**不锁频的 benchmark 没有参考价值**
—— 同一二进制、同一配置连跑三次能差 2 倍（实测 192/192/234 evals/s，另有 186 vs 361 的更夸张情况）。
锁频脚本和 cycles/eval 定位法记在 skill `android-npu-tflite-delegate`。

## 架构

```
App ──stdin/stdout──> libkatago.so（独立进程，PIE 可执行）
                        ├── GTP 命令解析（上游 cpp/command）
                        ├── MCTS 搜索（上游 cpp/search）
                        └── NNInterface 分派（nneval.cpp）
                             ├── 真权重 .bin.gz  → Eigen      （NeuralNetEigen）
                             ├── 存根 + .tflite  → TFLite/QNN   （NeuralNetLiteRT）
                             └── 存根 + .dlc     → SNPE/HTP   （NeuralNetSNPE）
```

三个后端同时编进一个二进制，按模型文件形态在运行时选择。选子进程而非同进程 JNI 的理由见
[`docs/architecture.md`](docs/architecture.md)。

## 目录

| 路径 | 说明 |
| --- | --- |
| `cpp/` | 上游 KataGo 源码（未改动） |
| `cpp/neuralnet/litertbackend.{h,cpp}` | **新增**：TFLite + QNN 后端，读 `.tflite`（文件名与 `USE_LITERT_BACKEND` 宏为历史命名，实际走原生 `libtensorflowlite.so`，非 LiteRT） |
| `cpp/neuralnet/snpebackend.{h,cpp}` | **新增**：SNPE 后端，读 `.dlc` |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | **新增**：三后端分派层，提供 `NeuralNet::` |
| `docs/` | 设计与构建文档 |
| `docs/upstream/` | 上游原始文档快照 |
| `scripts/` | 交叉编译与真机验证脚本 |

## 构建

需要 Android NDK r27c、CMake 3.22+、Ninja、Eigen 3.4.0。详见
[`docs/building.md`](docs/building.md)。

```bash
# 纯 CPU，先验证工具链
BACKEND=EIGEN scripts/build-android.sh

# 完整后端
scripts/build-android.sh
```

输出 `build-android/arm64-v8a/libkatago.so`。

构建期只需要 NDK + CMake + Ninja + Eigen，不需要任何 LiteRT/TFLite SDK——
TFLite 与 QNN 运行库都是运行期 `dlopen` 的，不参与编译。

## 与上游的关系

- 上游：[`lightvector/KataGo`](https://github.com/lightvector/KataGo)，MIT
- 基线：`v1.18.2` = `fd0723fdbc0e9d82cf269c9630af8c27c57c07c4`
- 策略：上游代码尽量不改。改动集中在新增文件与 `cpp/CMakeLists.txt` 的 `HYBRID` 分支，合并上游时冲突面小。
- 已修改的上游文件：`cpp/CMakeLists.txt`（新增 `HYBRID` 后端分支）、`README.md`（本文件）。
  其余均为新增文件。

## 运行库与官方来源

分构建期和运行期两件事，别混。

### 构建期（本仓库脚本已覆盖）

| 组件 | 用途 | 许可 | 来源 |
| --- | --- | --- | --- |
| Android NDK r27c | 交叉编译 | 专有 | 自行安装 |
| Eigen 3.4.0 | Eigen（纯 CPU）后端 | MPL2 | 自行安装 |

TFLite 与 QNN 运行库**不在构建期引入**——后端通过 `dlopen` 在运行期加载，
CMake 里没有 `LITERT_SDK_DIR` 或任何 TFLite/LiteRT 头文件依赖。

> 历史上本仓库用过 Google LiteRT（`libLiteRt.so` + dispatch 库），后已彻底拆除：
> 一个进程只能有一个 TFLite 运行时，`libLiteRt.so` 自带 207 个全局 `TfLite*`，
> 与原生 `libtensorflowlite.so` 同进程必 segfault（bionic 不支持 `RTLD_DEEPBIND` 隔离）。
> 详见 `cpp/neuralnet/litertbackend.h` 顶部注释。LiteRT 本身是 Apache-2.0，
> 可从 [`google-ai-edge/litert`](https://github.com/google-ai-edge/litert) 的 release 取，
> 但本仓库不再使用。

### 运行期（不进仓库，发布 release 时合并进构建产物）

运行库分两类：**高通专有**（设备通常预装）和 **Google / 开源**（需自行获取部署）。

**高通专有库——手机上通常已预装，不需要下载任何东西。** 引擎在运行时按 SoC 自动挑对应的 Stub：

| 库 | 作用 | 设备上的位置 |
| --- | --- | --- |
| `libQnnHtp.so` | QNN HTP 总入口，运行时按环境加载对应 Stub | `/vendor/lib64/` |
| `libQnnHtpV<NN>Stub.so` | 该 SoC 的 HTP 代理库（CPU 侧） | `/vendor/lib64/` |
| `libQnnHtpV<NN>Skel.so` | 在 Hexagon 上执行的骨架库 | `/vendor/lib/rfsa/adsp/` |
| `libQnnHtpPrepare.so` | 图准备；若已有有效缓存可不装 | `/vendor/lib64/` |
| `libSNPE.so` / `libSnpeHtpV<NN>Stub.so` / `libSnpeHtpV<NN>Skel.so` | SNPE 后端（`.dlc`） | `/vendor/lib64/`、`/vendor/lib/rfsa/adsp/` |

**开源库——TFLite 后端需要，手机不预装，必须自行部署。** 放在引擎同目录或 `lib/` 子目录：

| 库 | 作用 | 许可 | 获取来源 |
| --- | --- | --- | --- |
| `libtensorflowlite.so` | TFLite 运行时，`litertbackend.cpp` 用它建解释器 | Apache-2.0 | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)，取对应版本 AAR 里的 `jni/arm64-v8a/` |
| `libQnnTFLiteDelegate.so` | QNN 的 TFLite delegate，挂到解释器上走 NPU | 高通专有（随 QAIRT 分发） | [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt)，与 QNN HTP 库同一套 SDK |

先查自己的设备要哪个 HTP 版本：

```bash
adb shell getprop ro.soc.model      # 例如 SM8550
adb shell ls /vendor/lib64/libQnnHtpV*.so
```

HTP 版本与 SoC 对应（来源：高通 QAIRT 文档、pytorch/executorch `qc_schema.py`）：

| HTP | 代表 SoC |
| --- | --- |
| v68 | SM8350（骁龙 888）、SA8295、QCM6490、SC7280X / SC8280X |
| v69 | SM8450（8 Gen 1）、SM8475（8+ Gen 1）、SM7450 |
| **v73** | **SM8550（8 Gen 2）**、SM8635、SC8380XP（X Elite）、SA8255、QCS9100 |
| v75 | SM8650（8 Gen 3）、SA8620、SA7255 |
| v79 | SM8750（8 Elite） |
| v81 | SM8850（8 Elite Gen 5）、SA8797、SC8480XP（X2 Elite） |

本仓库真机验证在 **SM8550 / HTP v73** 上完成。

### 设备缺失时怎么补

| 要什么 | 官方页面 |
| --- | --- |
| QNN 运行库（`libQnnHtp*.so`、Skel） | [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt) |
| `libQnnTFLiteDelegate.so`（QNN TFLite delegate） | 同上，QAIRT SDK 内 |
| SNPE 运行库（`libSNPE.so`、`libSnpeHtp*.so`） | [Qualcomm Neural Processing SDK](https://www.qualcomm.com/developer/software/neural-processing-sdk-for-ai)（已并入 QAIRT） |
| `libtensorflowlite.so`（TFLite 运行时） | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)，取 AAR 内 `jni/arm64-v8a/` |
| 安装与目录结构 | [QAIRT 安装文档](https://docs.qualcomm.com/doc/80-70033-15B/topic/qairt-install.html) |

注意两点：QAIRT 已把 SNPE 与 QNN 合并进同一个 SDK（不再单独发 SNPE 包）；
SDK 要求 **Ubuntu 22.04** 主机，Windows / macOS 需先在虚拟机里跑。

### 模型转换与量化工具（`.tflite` / `.dlc` 的产出方）

引擎只读转换好的模型，不做转换。两条路线的产出工具都是官方公开的，**不需要任何账号**：

| 产物 | 工具 | 许可 | 平台 | 获取 |
| --- | --- | --- | --- | --- |
| `.tflite`（int8） | **AI Edge Quantizer**（旧名，官方已改名 **LiteRT Quantizer**） | Apache-2.0 | Linux / Windows / macOS | `pip install ai-edge-quantizer`，或 [`google-ai-edge/ai-edge-quantizer`](https://github.com/google-ai-edge/ai-edge-quantizer) |
| `.dlc`（float32） | QAIRT 的 `snpe-tflite-to-dlc` | 高通专有 | 仅 Linux x86_64 | 见下方直链 |
| `.dlc`（int8） | QAIRT 的 `snpe-dlc-quantize`（上一步产出 float dlc 后再量化） | 高通专有 | 仅 Linux x86_64 | 同上 |

QAIRT 直链（Qualcomm 官方 softwarecenter，**匿名可下**，已验证返回 `PK\x03\x04`）：

```
https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.47.0.260601/v2.47.0.260601.zip
```

用 `scripts/fetch-quant-tools.sh` 一并拉取。配套还有官方 [AIMET](https://github.com/quic/aimet)（量化感知训练）与 [QIDK](https://github.com/qualcomm/qidk)（示例，含把 SDK 打成镜像的 `qairt_docker`）。

三条硬约束：

1. **版本必须对齐**。`.tflite` 的 flatbuffer 里烧着编译时的 SDK 版本（`Context binary SDK version: 2.47.0`），
   运行期 TFLite 与 QNN 主版本不一致会告警甚至编译失败。换 QAIRT 大版本前先确认模型的版本号。
2. **平台**。QAIRT 转换器只有 Linux x86_64，Windows 需 WSL/虚拟机；AI Edge Quantizer 是纯 Python，各平台通用。
3. **顺序**。`snpe-tflite-to-dlc` 不吃量化过的 `.tflite`，输入必须是 float32 的 tflite 或 onnx；
   所以 `.dlc` 路线的链条是 `onnx/float32 tflite → .dlc → snpe-dlc-quantize`。

### 官方权重 → `.tflite` 的完整链条（已跑通）

四步，除权重外全是官方公开工具，无需账号：

```bash
# 1. 权重：katagotraining.org 直链，匿名可下（HEAD 会 302，直接 GET）
curl -L -o m.bin.gz https://media.katagotraining.org/uploaded/networks/models/kata1/<name>.bin.gz
#    架构清单与各尺寸最新权重：https://katagotraining.org/networks/

# 2. .bin.gz → ONNX（--model 也可直接吃 .bin.gz 的同一套参数）
#    -skip-scale8 必加，见下方「scale8 陷阱」
katago dumponnx -model m.bin.gz -out m.onnx -nn-x-len 19 -nn-y-len 19 -skip-scale8

# 3. ONNX → float32 TFLite。两段式，不能一步到位：
#    (a) onnx2tf 产出的是 saved_model（-o 是目录不是文件）
python -m onnx2tf -i m.onnx -o sm/
#    (b) 再用 TF 的转换器出 .tflite，且必须 experimental_new_converter=True
#        —— 默认（非 MLIR）路径产出的 conv 权重布局是反的，TFLite 按
#        [out,in,kh,kw] 读成 [out,kh,kw,in]，Prepare 时报
#          conv.cc: input_channel % filter_input_channel != 0 (1 != 0)
#        这个错在 onnx2tf 和 TF 内置量化两条路上都出现过，MLIR 路径没有。
python - <<'EOF'
import tensorflow as tf
c = tf.lite.TFLiteConverter.from_saved_model("sm")
c.experimental_new_converter = True          # MLIR，必须
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
open("m_f32.tflite", "wb").write(c.convert())
EOF

# 4+5. int8 量化 + 设备可读化。一个脚本搞定（见 scripts/quantize_tflite.py）：
python scripts/quantize_tflite.py m_f32.tflite m_int8.tflite
```

这一步默认用**合成校准数据**（够用来收敛 min/max 区间）。要精度就用真实局面：
引擎带 `KATAGO_DUMP_INPUTS=<dir>` 跑几手棋会把喂给模型的输入原样转储，再用
`scripts/make_calibration.py` 切成校准/留出测试两套，`--rep-dir` 指过去即可：

```bash
KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model m.bin.gz -config gtp.cfg
adb pull /data/local/tmp/cal ./cal
python scripts/make_calibration.py --dump ./cal --out ./calib --holdout 12
python scripts/quantize_tflite.py m_f32.tflite m_int8.tflite --rep-dir ./calib
```

（注意 tflite 侧**纯真实局面**校准可能产生 scale≈4e-12 的病态张量导致 delegate
崩溃，需要掺少量合成样本兜底——详见「真实局面校准」一节的教训 3。）

**量化完立刻验证**（`scripts/verify_int8.py`，随仓库提供；它同时证明文件能加载——
aeq 外部缓冲那个 bug 在 PC 上能跑、只有手机上炸）：

```bash
python scripts/verify_int8.py m_f32.tflite m_int8.tflite
# 预期：int8 RUN OK + corr≈0.993（非对称激活）
# 同一脚本实测的两个锚点：对称激活 corr 0.99040 / 非对称 corr 0.99333
```

**最后一步：生成存根 sidecar（没有它引擎不会走加速路径）**（`scripts/make_stub.py`）：

```bash
python scripts/make_stub.py m.bin.gz m_int8.bin.gz    # 官方完整权重 → 与 m_int8.tflite 配对的存根
```

为什么必须有这一步：引擎按"`.bin.gz` 是真权重还是存根"分派——**真权重优先走 Eigen CPU**
（`hybridbackend.cpp`，v1.18.2 起真权重压过兄弟加速文件），所以**不能**把官方 83MB 的
完整文件直接当 `-model` 传。加速路径（`.tflite`/`.dlc`）要的是存根：**描述符 + 头权重，
主干剥掉**（主干本体就在 `.tflite` 里）。量化只改 `.tflite`，存根从头到尾不被碰。

文件格式（`desc.cpp` / `nnhead.cpp`，gzip 内是"文本行 + 二进制浮点块"交替）：

```
<头>        name / version / in通道 / global通道 / "trunk" / 块数 / 5 个主干维度
conv1...    主干卷积块（~93MB 大头，剥掉的就是这段）
ginputw     全局输入权重 + trunk/norm（CPU 补算头要用的主干归一化统计，保留）
trunk/actv / policyhead / valuehead   头权重（保留，一直到文件尾）
```

工具产出 = **重写版本号为 10008 的头 + 官方的 ginputw 块 + 官方 `trunk/norm` 起到文件尾**。
**验收方式**：对官方 `kata1-b20c256x2-s5303129600-d1228401921.bin.gz` 生成的存根，
解压后与 BadukAI 出厂的 `20b.bin.gz` **逐字节一致**（md5 `d5b9dc21...`，269061 B）。
（注意 `@BIN@` 标记后**不跟换行**、floats 块以 `\n` 结尾——必须按字节匹配，按行读会把
二进制当文本，`nnhead.cpp:30` 的注释专门强调了这点。）

**第 4 步的六个坑（`scripts/quantize_tflite.py` 已全部处理，自己写时逐条对）**：

1. **`ai-edge-quantizer` 没有 CLI**，`python -m ai_edge_quantizer` 直接
   `No module named ai_edge_quantizer.__main__`。只能用 Python API
   （`Quantizer` + `RecipeManager.add_quantization_config`）。

2. **必须给 recipe 加 `skip_checks=True`**，否则默认策略的精确配置匹配会拒绝
   （`ValueError: ... was not found in the policy`）。另外 `algorithm_key` 要用
   `AlgorithmName.MIN_MAX_UNIFORM_QUANT.value` 枚举值，传字符串 `'SRQ'`/`'MIN_MAX_UNIFORM_QUANT'`
   都会 `not a valid AlgorithmName`。

3. **模型必须有 SignatureDef**，`calibrate()` 靠 signature key 定位子图。`onnx2tf` 的
   `-osd` 在这个版本不生效（产出仍是 `{}`）；走上面 (b) 的 TF 转换器会自动带上
   `serving_default`。若手上的模型没有（比如原版那份 `20b.tflite`），要先用
   `SignatureDefT`/`TensorMapT` 手工补一个再量化。校准还得把 XNNPack 关掉
   （calibrator 硬编码 `use_xnnpack=True`，而 XNNPack 处理不了这张图的动态 batch）。

4. **【最关键】量化完的文件设备上跑不起来**：
   ```
   ERROR: Input tensor 88 lacks data
   Uncaught exception: TFLite: TfLiteInterpreterInvoke 失败
   ```
   aeq（`ai_edge_litert` schema）把大权重的 `Buffer` **写到了 flatbuffer 外面**——
   `field0=data` 缺失，改用 `field1=offset(u64)` + `field2=size(u64)` 指向文件末尾
   （buffer 86 实测 `offset=23848144, size=4864`，`23848144+4864=23897008 ≤ 文件长`）。
   而**设备上的 TFLite 2.16.1 是老 schema（`field0=data, field1=size(u32)`），只读 field0**，
   读到空 → 每个 conv 权重都加载不到。
   **修法**：读回模型，把 `offset/size` 指的字节搬进 `b.data`，清零 `offset/size`，
   再 `write_model`。验证方法是原始字节解析该 buffer 的 vtable——
   坏的形如 `slots=[0,12,4]`（data 缺失），好的是 `slots=[4]`（data 在 field0）。
   这一步 `quantize_tflite.py` 会自动做，**改完不验证等于没改**。

5. **量化范围直接决定 invoke 快慢，别只量 CONV**（`quantize_tflite.py` 的 recipe 已覆盖全算子）。
   只量化 `CONV_2D/FC` 时，`ADD/MUL/CONCAT` 留在 float32、每个边界插一对 Q/DQ——
   20b 主干上多出约 95 个节点。同机实测：

   | recipe | invoke | 精度（主干输出 vs float32 源） |
   | --- | --- | --- |
   | 不量化（float32） | 2.64 ms | — |
   | 只量 CONV | 2.23 ms | corr **0.99691**，mean_abs 0.078 |
   | **全算子** | **1.41 ms** | corr **0.99040**，mean_abs 0.137 |
   | 全算子 + `htp_use_fold_relu=1`（引擎已默认） | **1.35 ms** | 同上 |
   | 全算子 + 激活非对称（`symmetric: False`，见第 6 坑） | **0.95 ms** | corr **0.99333**，mean_abs 0.114 |
   | 参考模型（全 int8） | 0.88 ms | — |

   **全算子快 1.58 倍，代价是 corr 掉 0.006。** 参考模型本身就是全 int8，所以这个量级
   应该可接受；要更准就用 `--rep-dir` 喂真实局面（脚本默认只用 24 个合成样本）。

   例外：**`SQRT/DIV/SUM/MEAN` 必须留在 float**，TFLite 的 SQRT 内核没有 int8 路径，
   强行量化会在 `Prepare` 阶段报 `Node number 2 (SQRT) failed to prepare`。
   这几个是标量归约，参考模型本来也是在图外算的，留 float 只多几对 Q/DQ。

6. **【单项提速最多，0.40 ms】激活必须写 `"symmetric": False`（非对称）**：
   `activation_tensor_config` 不写 `symmetric` 字段时 aeq 默认**对称**方案，
   所有卷积输入/输出 `zp=0`。ReLU 后的激活是非负数据，对称量化浪费一半量程
   （精度），更要命的是 **zp=0 会让 QNN/HTP 走另一条更慢的 int8 卷积内核**。
   同一模型只改这一行：

   | 激活方案 | 卷积输入 zp | invoke | 精度 corr |
   | --- | --- | --- | --- |
   | 对称（aeq 默认） | 0 | 1.35 ms | 0.99040 |
   | **非对称（`symmetric: False`）** | −128 | **0.95 ms** | **0.99333** ↑ |

   （corr 用 `scripts/verify_int8.py` 实测，与教程里的验证命令同一套输入。）

   权重保持 `symmetric: True`（TFLite 双方约定：权重对称、激活非对称）。
   **验收判据**：量化后 dump 卷积输入的 `zeroPoint`，应与参考模型一致是 **−128**
   而不是 0。这条也是"为什么所有结构假设（节点数/流量/删空算子/挪 relu/QNN 参数）
   全部扑空"的答案——f32/fp16 没有 zeroPoint 概念，只有 int8 才踩这个坑，
   成本在**内核选择**而不在图结构。

**`dumponnx` 的两种获取**：

- 上游 release 直接下，选带 **ONNX 后端**的包（`USE_ONNX_BACKEND` 才编了导出器）：
  `katago-v1.18.1-onnx-openvino2026.2.1-windows-x64.zip`、`katago-v1.18.1-onnx1.24.4-directml-windows-x64.zip`。
  **v1.18.2 起只发 CUDA 包，没有 ONNX 后端** —— 换版本前先 `gh release view <tag>` 看资产名。
  注意 CUDA 包**不能**替代：`USE_CUDA_BACKEND` 不满足 `dumponnx` 的编译守卫。
- 自己编（不想要 ONNX Runtime 时）：`-DUSE_ONNX_EXPORT=ON -DONNX_EXPORT_PROTOBUF_ROOT=<protobuf 前缀>`。
  只编导出器、不编执行后端，但要 protobuf ≥3.21（`protoc` + `libprotobuf`）和 zlib。
  MSVC 下另需 `/utf-8`（已加进 CMake），否则中文注释被按 GBK 解码会炸出一串假语法错误。

Python 依赖（第 3、4 步）：`tensorflow` `tf-keras` `onnx` `onnx2tf` `ai-edge-quantizer`。
`onnx2tf` 缺 `tf_keras` 会直接 `ModuleNotFoundError`，装 `tf-keras`。

**已验证版本**（2026-11，Windows 实测跑通；aeq 官方已改名弃用、API 会漂，
换版本后**必须**按第 6 坑的判据回归——量化完 dump 卷积输入 `zeroPoint` 应为 −128）：

```
ai-edge-quantizer 0.10.1    ai-edge-litert 2.3.0
tensorflow 2.21.0           onnx2tf 1.28.8
onnx 1.23.2                 numpy 2.4.6        flatbuffers 25.12.19
```

**`--rep-dir` 的真实标定数据怎么来**：引擎有 `KATAGO_INPUT_DUMP=<path>` 环境变量，
跑一局/一次基准后落盘的是 `int[3] 头(symmetric, nSpatial, nGlobal) + spatial floats
+ global floats` 的裸二进制，**不是 npy**——要自己按图输入名切成 `.npy` 放进目录
（`InputSpatial` 重排成 `[1,19,19,22]`、`InputGlobal` `[1,19]`，`InputMask` =
spatial 第 0 通道；脚本按输入名大小写不敏感子串匹配 `.npy`）。默认的 24 个合成
样本已够 corr 0.994，只在要榨最后一点精度时才需要走这条路。

**scale8 陷阱（拆分式链路必加 `-skip-scale8`，否则差 8 倍）**：

`dumponnx` 默认调 `applyScale8ToReduceActivations()`（`desc.cpp:355`），把整网重参数化成
「激活÷8」的等价形式供 CUDA 内核用；`eigenbackend` **不调它**，`nnhead` 又从 `.bin.gz` 读
**未变换**的头权重。两边尺度不一致 → 主干÷8、头不变。

| 判据 | 加了 `-skip-scale8` | 没加 |
| --- | --- | --- |
| 主干输出范围 | `-32.2 .. 25.7` | `-4.0 .. 3.2`（正好 ÷8） |
| 过 `bnRelu` 后 vs Eigen | **cos=1.000000** maxdiff=0.0001 | cos=0.967 maxdiff=20.6 |

调用点只有 `dumponnx.cpp:123` 和 `cudaandrocmbackend.inc:4653`；`-skip-scale8` 时日志会打
`scale8Applied=false`，**看到 `true` 就是错的**。转换前先用这条判据自检，别等跑完棋才发现。

### SNPE 后端：运行库与已验证的调用序列

**运行库有两份，差别很大**：

| 来源 | 大小 | 实测 |
| --- | --- | --- |
| 设备 `/vendor/lib64/libSNPE.so` | 11 MB（精简版） | `Snpe_DlContainer_Open` **段错误** ✗ |
| 高通 SNPE SDK 自带 `libSNPE.so` | 27.5 MB（完整版） | 正常，31/32 符号 ✓ |

引擎按裸名 `dlopen("libSNPE.so")`，所以谁在前取决于 `LD_LIBRARY_PATH`。
**必须让完整版在前**，否则一调 `DlContainer_Open` 就崩。

**调用约定已用探针验证**（`Snpe_Util_IsRuntimeAvailable` 返回
`cpu=yes gpu=yes dsp=yes aip=no`）—— 这一条同时证明了枚举值（`kRuntimeDsp = 3`）
和函数签名都是对的，因为签名错了会直接崩或读到垃圾。探针在 `D:/DS/_tensors/snpe_probe.cpp`。

**可用的调用序列**（逐步跑通）：

```
DlContainer_Open(dlc) -> SNPEBuilder_Create -> RuntimeList(dsp,gpu,cpu)
-> SNPEBuilder_SetRuntimeProcessorOrder -> SetPerformanceProfile -> Build
-> SNPE_SNPE_GetInput/OutputTensorNames -> SNPE_ExecuteUserBuffers
```

用户缓冲走 **量化 UserBufferMap**（`UserBufferMap_Create` → `Util_CreateUserBuffer` →
`UserBufferMap_Add`），输入侧按每层的 TF-N 编码（`TfN_GetMin` / `GetQuantizedStepSize`）
做 float→定点转换，输出侧反向还原。这与反汇编 `0x11ac24–0x11ade0` 的调用序列一致。
（此前探针阶段误判"该库没有 `Snpe_UserBufferMap_*`"，实际 `llvm-nm -D libSNPE.so` 已确认全部导出，已更正。）

**这份库缺的符号**：`Snpe_SNPEBuilder_Save`（缓存落盘这条路走不通，不影响推理）。
`Snpe_SNPEBuilder_ValidateCache` 只在完整版里有。

**已打通：`.dlc` 可被 SNPE 正常加载，且推理走 DSP。**

`.dlc` 文件本身**不是** zip/gzip 等归档（头部是 `axgoJupdj905cbks...`，无 `PK` 魔码，
内容高熵），但**它确实是合法的 SNPE 容器**——之前 `DlContainer_Open` 返回 NULL 的根因
**不是文件格式，而是缺少 DSP 运行环境**。SNPE 打开容器需要与 Hexagon DSP 侧 skel 库
握手，环境不全就失败。

**关键：必须带 `hexagon` 目录的 DSP 环境**（App 的 `hexagon/` 里是各版本
`libSnpeHtpV<NN>Skel.so`、`libQnnHtpV<NN>Skel.so`）：

```sh
export LD_LIBRARY_PATH="<lib_dir>:<hexagon_dir>:/vendor/lib64:/system/vendor/lib64"
export ADSP_LIBRARY_PATH="<lib_dir>;<hexagon_dir>;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"
```

**实测证据（小米 13 Pro / SM8550 / Hexagon v73）**：

- 引擎启动即打印 `use SNPE on DSP`；DSP 侧加载 `libSnpeHtpV73Skel.so`（`snpe_2_51_0`）。
- `strace` 抓到引擎**真的打开了同名 `.dlc`**：
  `openat(AT_FDCWD, ".../kata1-tf3-b11c768-s12002M-d6304M.dlc", O_RDONLY) = 4`
- 模型加载成功：`Loaded model .../kata1-tf3-b11c768-s12002M-d6304M.bin.gz`，
  `Model name: kata1-tf3-b11c768-s12002M-d6304M`。
- `genmove_analyze b` 返回完整分析（visits / winrate / utility / PV），`play D17`。

**启动方式**（与 App 一致，`libkatago.so` 直接当可执行文件跑）：

```sh
libkatago.so gtp -model <stub.bin.gz> -config <gtp.cfg>
```

`.bin.gz` 是**元数据存根**（解压后约 109 字节，含模型名与 `40017 / 22 / 19 / 2 / 3 / 6 / 1`），
引擎读它后按**同名**去找 `.dlc` 本体——两者必须配套、同目录同名。

> 注：以上验证用的是参考引擎（App 内 `libkatago.so`，md5 `15c7f32d...`）。

### SNPE 运行时顺序：默认必须 DSP-only（2026-12-07 实测）

`{DSP,GPU,CPU}` 的运行时列表在 V73 测试机上会让 SNPE 把图的一部分静默分给 GPU，
而 GPU 的 int8 user buffer 输出路径是坏的：

| 运行时 | split trunk 输出（138624 字节）|
| --- | --- |
| `{DSP,GPU,CPU}`（旧默认） | **全 0** |
| GPU only | 常数 / 全 0 |
| DSP only | 正常非零（std 2.10，热 execute ≈ 4.5ms）|

同一个 `_dsplit.dlc` 用 Qualcomm 的 `snpe-net-run --userbuffer_tf8` 在 DSP 上输出正确
（与 Float 路径数值一致），所以 dlc 与 HTP 都没问题，是运行时列表导致的静默回落。
默认已改为 DSP-only（`KATA_SNPE_RUNTIMES=2` 之外仍可覆盖；`KATAGO_SNPE_CPU=1` 保持纯 CPU）。

顺带 A/B 过另外两处与原版引擎的差异，均**不影响** V73 上的 trunk 数值（相关都停在
0.808）：`SetCacheCompatibilityMode` 单次 vs 两次（`KATAGO_SNPE_SINGLE_CACHE_COMPAT=1`），
以及 `SetAcceleratedInit` 调用与否。后者仍保持默认不调用（它会留下错误 1700，原版也不调）。

### 自产 `.dlc` 与本仓库 SNPE 后端（阶段 3，端到端已跑通）

**自产 dlc 的转换链**（`qairt-converter` 是 Python 脚本，`PYTHONPATH=<sdk>/lib/python`）：

```bash
# 1. 去掉输出端的 Identity（5 个纯透传节点；opset20 下 qairt-converter 报
#    "Identity: unsupported version"，而带 ReduceSum 的完整模型不能降 opset——
#    ReduceSum 要 ≥13、MaxPool 只注册到 12，两边冲突，所以只删节点不改版本）
# 2. 三个输入都有动态 batch 维，必须用 -s 逐个给死，否则报
#    "Missing command line inputs for dynamic inputs"
qairt-converter -i 20b_full_noid.onnx -o 20b_full.dlc \
    -s InputSpatial 1,22,19,19 -s InputGlobal 1,19,1,1 -s InputMask 1,1,19,19
# 产物 89.8MB，ZIP 未加密（参考 App 的 dlc 是 XOR 加密的，我们不再解密——
# 引擎遇到非 ZIP 头会直接报"这是别家的加密 dlc"）
```

**配套存根是 8 字段纯元数据**（与拆分式 `.tflite` 的存根不同，SNPE 路径不需要头权重）：

```
name / version / inCh / globCh / valueCh / scoreCh / policyCh / ownershipCh
g170-b20c256x2-s5303129600-d1228401921
40017 / 22 / 19 / 3 / 4 / 1 / 1
```

**本仓库 snpebackend 的修正清单**（全部对照 QAIRT SDK 的 `include/SNPE` 头逐个核过）：

| 问题 | 修正 |
| --- | --- |
| `kRuntimeDsp=3` 是错的 | A/B 实测：3 → SNPE 目标 `GPU16_A740`（GPU fp16），**2 才是 DSP**（目标变 `HTP_V73_SM8550_8MB`） |
| `GetInputTensorNames` 绑成出参 | 原型是**直接返回 StringList**，计数用 `StringListSize` |
| `GetInputOutputBufferAttributes` 绑成数组出参 | 原型是**按张量名取单个 attrs** |
| `ExecuteUserBuffers` 多了 batch 参数 | 原型 3 参、`Snpe_ErrorCode_t` 返回（0=成功，按 bool 读会把成功当失败） |
| `UtilCreateUserBuffer` 参数全错 | 原型 `(buffer, bytes, strides, encoding)`——**包装调用方自己的数组**，名字属于 `UserBufferMap_Add`；strides 不能为 null |
| `TensorShape_CreateDimsSize` 维度是 `size_t*` | 按 `int*` 传会被读成垃圾维度 → CreateUserBuffer 返回空 |
| 输出层硬编码参考模型的 3 个名字 | 默认**不设 SetOutputLayers**（用 dlc 自己声明的输出），`KATAGO_SNPE_OUTPUT_LAYERS=a,b,c` 可覆盖 |
| XOR 解密 | **移除**（只保留 ZIP 魔数检查，非 ZIP 报"别家加密 dlc"） |
| 输出打包 | 按**元素数**识别 policy/pass/value/score/ownership（与 litert 的 packRaw 同策略，顺序无关） |

**端到端验证**（真机，自产 dlc + 元数据存根）：Build OK → 输入绑定
（`InputMask=361 / InputSpatial=7942 / InputGlobal=19`）→ Execute → 打包 →
**GTP 正常落子**（`genmove` 返回 D16/Q4/R17...）。

**DSP 已打通（根因：`ADSP_LIBRARY_PATH` 必须只有一个目录）**：

```
remote_handle_open_domain: dynamic loading failed for
file:///libSnpeHtpV73Skel.so?snpe_2_51_0_skel_handle_invoke&_modver=1.0&_dom=cdsp
(dlerror Undefined symbol "snpe_2_51_0_skel_handle_invoke_uri")
```

用参考引擎做**环境交叉实验**（同一二进制、同一模型，只变这一个环境变量），
五组对照钉死了规律——**是条目数量，不是内容**：

| `ADSP_LIBRARY_PATH` 的值 | 结果 |
| --- | --- |
| `…/files/app/hexagon`（单条目） | ✅ skel 打开、`use SNPE on DSP`、落子 |
| `hexagon:;/system/…`（我们引擎拼出的值，含分号） | ❌ Undefined symbol |
| `hexagon:/system/lib/rfsa/adsp`（冒号+一个系统目录） | ❌ Undefined symbol |
| `hexagon:/data/local/tmp/空目录`（**空目录也挂**） | ❌ Undefined symbol |
| `dir1:dir2`（两个都是真 skel 目录） | ❌ Undefined symbol |

连**空的第二个条目**都会让 DSP 侧"文件打开成功但符号解析为 undefined"——loader
不报真实原因。修复（`snpebackend.cpp` 的 `ensureAdspLibraryPath`）：**候选目录只取
第一个存在的（永远单条目）、绝不追加原值**；无候选时把原值裁成第一段。
进入时的毒值 `;/system/lib/rfsa/adsp;…`（带前导分号）由进程更早的代码写入，
打印在 `incoming ADSP_LIBRARY_PATH` 一行里留作证据。

修复后：`SNPEBuilder Runtime - 2`（DSP）、**568 个算子全部 `runtime=DSP` 验证通过**
（CPU=0）、Build OK、GTP 落子 ✓。

**当前速度与下一步**：上面的 DSP 已跑在 **int8 量化 dlc** 上，**463 nnEval/s**
（10 手搜索日志 rows/s 稳定 456-467；float 版是 274，QNN int8 是 1098）。
量化链（全部在 PC 上用 SDK 工具完成，产物是未加密 dlc）：

```bash
# 1) 校准数据：InputMask(361)/InputSpatial(7942)/InputGlobal(19) 三个 raw float，
#    input_list 每行一个样本、顺序 = SNPE 输入序（Mask, Spatial, Global）
# 2) 量化。注意：snpe-dlc-quant 直接量化出来的 dlc 在设备上会报
#    "unexpected GraphHtpSettings option 66"（量化器写入的图设置，App 的
#    snpe_2_51_0 skel 不认识这个新 ID），int8 I/O 路径因此执行失败。
#    用 qairt-quantizer 加 --preserve_io_datatype：内部 int8、输入输出保持
#    float —— option66 仍在但不再致命，且走引擎里已验证过的 float 缓冲路径。
python qairt-quantizer -i 20b_full.dlc -o 20b_pio.dlc \
    -l input_list.txt --preserve_io_datatype
```

**引擎侧配套修正**（对照 SDK 头逐个核过）：

| 问题 | 修正 |
| --- | --- |
| `TfNGetMin/GetQuantizedStepSize` 绑成 `(handle, float*)` 出参 | 原型是**按值返回 float**——旧绑定让 min/step 永远读不到（打印出垃圾返回码）。只对 encType 10/11（TF8/TF16）调用 |
| TF-N 零点 | `stepFor0 = -128 - min/step`（TFLite 约定），encode `code=clamp(round(x/step)+stepFor0)`，decode `real=(code-stepFor0)*step` |
| int8 user buffer | `wrapAndAdd` 按层创建 TfN 编码、字节步长按 `elemSize` 计算；输入量化到 `int8_t` 暂存（`reserve` 防指针失效），输出执行后反量化 |
| 量化参数来源 | `IBufferAttributes_GetEncoding_Ref` + `GetEncodingType`（10=TF8）+ `TfN_GetMin/GetQuantizedStepSize`；float dlc 上 encoding 是 FLOAT 类型、跳过 |

**速度差距的现状与已排除项**（463~467 vs QNN 的 1098，单次 Execute 折算
2.06ms vs 0.91ms，与批量无关——GTP 里两边都是 batch≈1，benchmarknn batch16
下同样 486，说明是 DSP 侧每次执行本身的成本）：

已实测排除的嫌疑：

| 嫌疑 | 结论 |
| --- | --- |
| SNPE VERBOSE 日志洪流（10手12.4万行） | 丢弃 stderr 只有 +5%（463→486） |
| 批量结构 / 每次执行的固定开销 | batch1 与 batch16 每行同价 → 是每行成本 |
| 算子数/融合度 | dlc 284 vs tflite 307，相当 |
| 性能档位 | 0→5：264→488，已用最优（5=BURST，注释曾误标 sustained-high） |
| preserve_io vs 默认量化 | 两者都 463~467，无关 |

**剩下的主证据：量化图在 FP16 模式下执行**——量化版日志有
`FP16 precision enabled for graph`（float 版只有 `precision mode is hybrid`），
HTP 跑 fp16 ≈ 慢 2×，正对上 2.25× 的差距。与之纠缠的是 **option66**：
QAIRT 2.40 的量化器给 dlc 写入的图设置 `GraphHtpSettings option 66`，App 的
`snpe_2_51_0` skel 不认识——**int8-I/O 的 dlc 会直接执行失败，float-I/O 时非致命**
（日志仍有该错误但能跑）。这是**工具链（2.40）与 App 运行时（2.51）的版本错配**：

- 用 SDK 自带整套栈（libSNPE2.40 + 配套无版本号 skel）：option66 消失 ✓，但
  该组合下部分算子掉到 GPU、图被切成3段，反而只有 280；且混搭（App 的
  libSNPE + SDK 的 skel）会 `runtime=DSP not available` 掉到 GPU/CPU（14/s）——
  **两套栈必须整体成对替换，不能混**。
- `--use_quantize_v2`、`--preserve_io_datatype`、`snpe-dlc-quant` 与
  `qairt-quantizer` 的产物都带 option66（或 fp16），没有开关能关掉。

**下一步（按性价比）**：① 找 SNPE 2.51 时代的 SDK/工具产出匹配 skel 的量化
dlc（根治）；② 定位 QAIRT2.40 输出里触发 fp16/option66 的具体设置并从 dlc 中
剔除（需要 model proto schema，可从 QNN 开源样例拿）；③ 短期接受 463。
注意 `scripts/quantize_dlc.py` 里的配方产出的就是当前这个 463 配置。

### 最新：912-915 nnEval/s（把1.20× 差距钉住的四个修复）

上面的463 是中间态；叠加下面四个修复后，**同一台机器 10 手搜索日志两次连跑
912 / 915 nnEval/s，reuse 2.8-3.0，连跑零崩溃**（QNN 参考1098 → 差距1.20×）：

1. **`SetOutputLayers`（存根第9字段）**——SNPE 默认**只暴露1个输出**，
   value/score/ownership/pass 全丢（reuse 退化到7-13、value 恒0）。参考引擎
   的符号表里就有 `SetOutputLayers`，这是它拿全五个头的方式。节点名（不是
   张量名！张量名报204）：`p2/w,matmulpass,v3/w,sv3/w,vownership/w` —— 写进
   我们自己的存根第9个 token（`make_snpe_stub.py --output-layers`），引擎解析
   后设置；`KATAGO_SNPE_OUTPUT_LAYERS` 可覆盖，旧8字段存根自动回退。
2. **I/O 对象常驻化（`ioBuilt`）**——原先每次 eval 建/销 map/编码/缓冲，
   SNPE 内部留悬空指针 → `Snpe_SNPE_ExecuteUserBuffers` 内 null+8 的偶发
   SIGSEGV（tombstone 符号化确认）。现在首次 eval 创建、之后复用，
   `freeComputeHandle` 统一释放；顺带消掉每 eval 的对象开销。
3. **TF-N 无符号约定**——按有符号(−128..127)解读输出是垃圾（reuse 97、棋
   出界）。用 `snpe-net-run` 黑盒标定拿到 **SNPE 自己产出的 int8 码**与它自
   己的 float 输出对照：`real = min + code×step`、码空间0..255、编码表
   `offset=-238` 即 `zp=238` —— 与 `stepFor0 = round(−min/step)` 逐位吻合。
   按此修正后着法完全正常。`KATAGO_SNPE_TF_SIGNED=1` 保留有符号变体可 A/B。
4. **日志级别**——`buildSnpeHandle` 曾把级别强制回 VERBOSE(4)（10手12万行
   stderr 的真正来源，loadApi 设的 WARN 被它覆盖）→ 改回 WARN(2)。

配置组合（**两套栈必须成对替换**）：`snpelibs/`（SDK 的 libSNPE +
libSnpeHtpPrepare + libSnpeHtpV73Stub）置顶 LD_LIBRARY_PATH + 模型旁
`hexagon/`（SDK 的无版本号 skel）→ option66=0、FP16 行=0、568 算子全 DSP；
App 的 libSNPE 配 SDK 的 skel 会 `runtime=DSP not available` 掉到 GPU/CPU
（14/s）——混搭必炸。int8-I/O 用 `snpe-dlc-quant` 的产物（5输出齐），
`qairt-quantizer` 默认保 float I/O。

剩余1.20× 的归因（`KATAGO_SNPE_TIME=1` 分段计时，8700+ 样本）：

| 段 | 耗时 | 占比 |
| --- | --- | --- |
| Stage1 特征构建 | 0.05 ms | 0.6% |
| 绑定+量化 | 0.17 ms | 2.2% |
| **Execute（含排队）** | **7.85 ms** | **97.1%** |
| 反量化+打包 | ~0 | ~0 |

- **host 侧只有2.9%，无可优化**；纯 DSP 侧执行。
- GTP 里 **99% 是 batch=1**；benchmarknn(batch16)=947 与 GTP 的912 同量级，
  换算 DSP 服务时间 batch1≈1.06ms/行、batch16≈1.06ms/行 —— **线性、无固定
  开销可摊，调批量无益**。
- 量化旋钮全部实测无速度变化（±0.01ms）：`--use_per_channel_quantization`、
  `--use_encoding_optimizations`。
- SNPE 自带 profiling 读不到（C API 没有 GetRuntimeProfilingInfo；
  level1/2 只产生 "Failed to find profile handle" 报错）；builder 的其余
  setter（PlatformConfig 等）只覆盖 GL/GPU，无 HTP 图优化旋钮。
- **结论：残差在 HTP 图执行内部（IR/调用层），旋钮面已正式穷尽**——证据链：
  1. **图侧 A/B（各3次干净测量）**：默认 / `ir_optimizer_mainline` /
     `ir_optimizer_experimental` 三档全部落在 **891-921 的同一噪声带**
     （均值898 vs903，差0.5%）；`--use_per_channel_quantization`、
     `--use_encoding_optimizations` 也零变化（7.86 vs7.85ms/batch1）。
  2. **DSP 侧图选项与 QNN 路径逐项相同**（两边 verbose 日志对比）：
     `enable_advanced_activation_fusion=1`、`use_standard_optimizations=1`、
     `fuse_memgroups=-4`、`vtcm_size=8388608`、`hvx_threads=-1→max4`、
     `enable_dlbc=0`、`optimization_registry_list=core,test` —— 全等。
     HVX/DLBC/融合/HMX 配置都不是差异来源。
  3. 档位、日志、批量、host 占比（2.9%）此前均已排除。
  → 同一后端、同一套运行时选项，残差只能来自 **ONNX→dlc 与 TFLite→QNN 两条
  转换管线产出的图本身**（SNPE 封装层的固定开销已由"批量线性"实验证伪：
  batch1 与 batch16 每行同价 → 无固定开销可摊）。工具链内已无可用杠杆；
  继续缩差需要换转换管线（如把我们的 tflite 图喂给 QNN）或等新工具的图优化。

### 参考 dlc 解剖（解密后确认）：它们是 FP16，从未量化

App 自带的两个 dlc 是 XOR 混淆的；密钥在 git 历史（`f79ad962` 引入、`b71fa288`
改内存解密、`43c3a493` 按决策移出工作树），分析用解密副本
`D:\DS\go\*_dec.dlc`（50字节循环 XOR，首4字节 `PK\x03\x04` 校验通过）。结论：

- **两个参考 dlc 都没有量化**：`snpe-onnx-to-dlc` 直接产出、`float_bitwidth=16`、
  五个输出张量全是 `Float_16`、无任何编码表，元数据里**连量化器命令都没有**。
  App 从不量化 → 从不产生 option66 → 从未撞过 skel 拒收图设置这堵墙。
- **`.dlc` 不是量化产物**：它是高通的模型容器（zip：proto + params + metadata），
  装什么精度都行——同一格式在本仓库里就有三种：`Float_32`（我们的 float 版
  89.8MB）、`Float_16`（参考）、`uFxp_8`（我们的 int8 版 23MB）。HTP 本身
  fp32/fp16/int8 都能算（日志里的 `Graph precision mode is hybrid` 即为此）。
- **"存根 + 本体"两个文件是 KataGo/BadukAI 的约定，与高通无关**：KataGo 的
  `-model X.bin.gz` 要读它原生的描述头（name / modelVersion / 22 / 19 /
  通道数——正是存根那8个字段，一个字不多），BadukAI 复用这套接口：存根只给
  元数据，同名 `.dlc` 当本体，引擎按 `kata.bin.gz -> kata.dlc` 推导路径。
  我们的 `make_stub.py` / `make_snpe_stub.py` 沿用同一约定（第9字段是本仓库的
  扩展：SetOutputLayers 用的节点名）。
- 参考模型是 transformer 混合结构（`RmsNorm×66、Softmax×33、MatMul×66、
  FullyConnected×187`，70M 参数），与我们的 b20c256 纯 CNN（23.5M）不同族，
  **速度不可互比**；它的输出节点名是
  `OutputPolicyPass/OutputPolicy/OutputValue/OutputScoreValue/OutputOwnership`。
- **本仓库路线不变：int8**——同参数量下 int8 的 DSP 吞吐优于 fp16（参考选
  fp16 是免校准的省事做法，不是速度选择）；我们的量化链
  （`scripts/quantize_dlc.py` + snpe-dlc-quant）继续产出 int8 dlc。

### 新版工具链已到位：QAIRT2.51 匹配运行时，免换栈

从 Qualcomm softwarecenter 匿名直链拿到与设备运行时**同构建日期**的工具链
（`v2.51.0.260929.zip`，2.77GB，`fetch-quant-tools.sh` 的 URL 规律即可用），
用它重跑整条链（converter + snpe-dlc-quant 同源）：

- **Python 是3.10**：2.51 的 Windows 包只带 `Py310/Py312` 的 pyd（3.8 没有模块，
  3.12 又删了 `distutils`）；`onnx` 要钉 `==1.16.2`（新版没有 `onnx.version`），
  另需 `numpy pyyaml tqdm protobuf packaging`。
- **input_list 顺序跟着 dlc 走**：2.51 转换器声明的输入序是
  `InputSpatial, InputGlobal, InputMask`（旧2.40链是 Mask, Spatial, Global），
  用 `qairt-dlc-info` 的 Input Name 表为准；顺序错了报
  `populateInputTensorFromFiles failed ... index N`。
- **结果（App 自家运行时，不换栈）**：**901 nnEval/s**、reuse3.08、
  transport 错误0、落子正常。option66 仍然打印但**非致命**——匹配的
  工具链+运行时下它不再阻断 int8-I/O 执行（旧工具的同款产物是会执行失败的）。
  部署因此简化：不需要 `snpelibs/` 换栈，App 原生 libSNPE + 原生 skel 即可。

| 配置 | nnEval/s |
| --- | --- |
| float dlc |274 |
| int8 + QAIRT2.40 SDK 栈（换栈）|912 |
| **int8 + QAIRT2.51 工具 + App 运行时（本配方）** | **901** |
| QNN int8（参考路径）|1098 |

`quantize_dlc.py` 已同步：默认走 `snpe-dlc-quant`（`--use_enhanced_quantizer`）、
输入序改为2.51声明序、docstring 记录了 python3.10/onnx 版本与 option66 的
匹配规则；`qairt-quantizer` 降级为无经典工具时的备选。

### 对照 B 完成：11b transformer 上 SNPE 显著快于 QNN（架构相关）

自建了 b11c768（transformer，70M）的两条后端链路，**同一权重、同口径10手**：

| 后端 | nnEval/s | 机制 |
| --- | --- | --- |
| **SNPE（int8 dlc）** | **20** | qairt-converter 整图编进 HTP，单图执行 |
| **QNN（int8 tflite，TFLite 代理）** | **9** | `Replacing2483/2549 nodes`——266个节点未被代理接管，**碎成67个分区**，NPU↔CPU 反复同步 |

结合 CNN 的结果（20b：QNN1098 > SNPE898），**快慢是架构相关的**：

- **CNN：QNN 快1.2×**——代理全盘接管 + SNPE 图侧残差（上一节已归因）。
- **Transformer：SNPE 快2.2×**——SNPE 的转换器把 RmsNorm/attention 整图编译到
  HTP；TFLite→QNN 代理对这类算子回退 CPU，分区同步开销吃掉一切。
  "SNPE 应该更快"的直觉**在新架构上成立**。
- （参考引擎的 fp16 版同模型测得22 rows/s，与我们的 int8 版20基本持平——
  这个模型上精度不是变量，**图编译方式才是**。）

自建链路（全部可复现）：
1. 官网下载全量 `kata1-tf3-b11c768-s12382M-d6533M.bin.gz`（249.9MB，URL 规律见
   `nets.html`）；
2. `build-onnx/katago.exe dumponnx` 导出 ONNX——**本仓库支持 nbt transformer**
   （`transformerNHWC=true`）；
3. 用 onnx 补丁把1870处符号 batch 维钉死为1（否则 QNN 代理以
   "dynamic-sized tensor" 拒图，回退 CPU 静默跑不动）；
4. `onnx2tf` → `quantize_tflite.py`（**真实局面校准**，见「真实局面校准」）→ int8 tflite；
5. SNPE 侧 `qairt-converter` → `snpe-dlc-quant` → int8 dlc；
   存根：litert 路径走 SidecarDesc 回退（4字段头+默认值），SNPE 路径走
   8字段简化解析——两套解析器并存，测试时 `clean_measure.sh` 按存在性拷贝
   `.dlc`/`.tflite` 兄弟文件，避免旧兄弟残留导致 dispatch 走错后端。

### fp16 谜题：参考 dlc 确是 fp16（非 int8），慢在我们导出图的 rope 结构

质疑"加密混淆了 int8 数据"→ 三条证据排除：
1. **XOR 是全有全无**：zip 能被 `qairt-dlc-info` 完整解析（1862算子全列出）
   = 密钥正确、解密后与原文件逐字节一致，不存在"藏住一部分"；
2. **编码对照实验**（同一工具）：我们的 int8 dlc → `uFxp_8 ×3820`、
   **1910/1910 行都带编码**；参考 dlc → `Float_16 ×3724`、**0 行编码**，
   与"确定未量化"的自产 fp16 完全同签名 → **参考确是纯 fp16**；
3. `float_bitwidth=16` 是**转换器参数**（记录转换阶段），量化是之后单独一步
   ——单看它确实不能定罪，所以才要做第2条的内部张量检查。

速度矩阵（同一 s12382M、同口径10手、全部确认跑 DSP）：

| 产物 | nnEval/s | 结构特征 |
| --- | --- | --- |
| 我们 int8 dlc | **20** | 与参考结构差异不影响 int8 路径 |
| 我们 fp16（NHWC 导出） | 6 | Gather×66、FC×253 |
| 我们 fp16（NCHW 导出） | 11 | Gather×66、FC→0（Conv×266） |
| 参考 fp16（s12002M） | **22** | **Gather=0**、rope=Transpose+Conv2d、Conv79/FC187 |

**结论**：同速（22≈20）不是因为参考是 int8，而是**编译得好的 fp16 与 int8 在
HTP 上同级**；我们的 fp16 慢是**导出图结构问题**——我们的 `dumponnx` 把 rope
的相邻对交换实现为 **Gather×66**，参考的转换管线将其化为 **Transpose+Conv2d**
（0 Gather），且 normactconv 我们导出为 FC、参考为 Conv2d。int8 路径对这些
结构不敏感（20），fp16 路径敏感（6→11，去掉 Gather 预期到 ~22）。工具版本
（2.51 同款工具仍6）、优化器档位、运行时归属（全 DSP）均已排除；`--onnx_enable_rope_fusion` 的 pass 跑了但未匹配我们的 rope 模式。**下一步：在导出器或
ONNX 后处理里把 rope_swap 的 Gather 改写为参考的 Transpose+Conv2d 形式**。

### 一次走偏的实测：合成校准的高误差曾让人以为该转 fp16

用 `snpe-net-run`（Windows/CPU，12 个合成样本，float32 为基准）测自产 int8 dlc
时，误差看起来很大：

| 输出 | int8 vs float32（**合成校准 + PC/CPU 路径，已作废的测法**） |
| --- | --- |
| OutputPolicy | KL=0.057，max\|Δ\|=2.45 logits |
| OutputValue | 相对 max\|Δ\|=47% |
| OutputScoreValue | 相对 max\|Δ\|=65% |
| OutputPolicyPass | 相对 max\|Δ\|=37% |
| OutputOwnership | max\|Δ\|=0.41 |

当时据此判断"int8 精度不行，应该修 fp16"。**这个判断建立在两个错误上**，后来
都被推翻了：一是校准用合成随机数（换成 50 个真实局面后 11b 的 policy KL 从
0.4541 降到 0.0468），二是这组数是在 Windows CPU 路径上测的、根本没走到 dlc 的
int8 输入/激活编码（详见上一节教训 2）。fp16 本身仍在 PC 上无法直接比（CPU
后端拒收 fp16 图：`No backend could validate Op=InputMask/sum`）。

**所以结论反过来了**：在真实局面校准下 int8 的精度足够，而 fp16 的速度优势在这
台机器上不成立（图结构完全对齐后仍慢 2.3 倍，见后两节的 runlist 分析）。精度不
再是需要转 fp16 的理由。

### 真实局面校准（最终方案的一部分）：留出测试 policy KL 改善 9.7×，20b 选点一致率 75%→92%

引擎的 **`KATAGO_DUMP_INPUTS=<dir>`** 在 `getOutput` Stage1 之后、按行写出
`spatial/global/mask_NNNN.raw`——**正是 dlc 实际收到的字节**（NCHW、已做完
对称变换）。跑 20 手棋即可收集几十个真实局面（实测 62 个）。

切分：**前 50 做校准、后 12 留出做测试，绝不混用**
（`scripts/make_calibration.py --holdout 12` 会写进 `split.json`）。

**11b transformer，留出 12 个真实局面，真机 DSP，float32 为基准**
（`snpe-net-run --use_dsp`，Android 版工具在 `bin/aarch64-android/`）：

| int8 dlc | policy KL | policy max\|Δ\| | Score/Value 相对误差(均) |
| --- | --- | --- | --- |
| 合成校准 | 0.4541 | 2.49 | ~0.27 / ~0.21 |
| **真实校准（50 局面）** | **0.0468**（9.7×↓） | **1.47** | **~0.16 / ~0.13** |

**20b（生产模型），同样 12 个留出真实局面**：

| int8 dlc | policy KL | policy max\|Δ\| | **top-1 选点一致** |
| --- | --- | --- | --- |
| 合成校准 | 0.0946 | 1.79 | 9/12 |
| **真实校准（50 局面）** | **0.0778** | 1.66 | **11/12** |

速度不受影响：20b 真实校准版 **942 nnEval/s**（合成版 912-915，噪声内）。
CNN 对校准不如 transformer 敏感，所以 20b 的 KL 改善幅度（18%）远小于 11b
（9.7×），但**选点一致率从 75% 提到 92%** 是实质收益。

**三个方法论教训（都踩过，写下来避免再犯）**：
1. **测试集必须与校准同分布**：最初拿"合成随机"当测试集，真实校准反而
   "更差"（policy KL 0.36→1.36）——纯属 OOD 错觉，换留出真实测试立即反转；
2. **Windows CPU 后端测不了校准效果**：`snpe-net-run` PC 版无 DSP 运行时，
   CPU 路径把输入当 float 直喂（不走 dlc 的输入编码表），两份不同校准的 dlc
   输出**逐字节相同**——PC 上算出的 KL 其实只是权重量化误差；校准只在
   int8 边界生效，**必须上真机**；
3. **纯真实校准会让 tflite 出 3 个 scale≈4e-12 的病态张量**（真实局面下某些
   中间量近似恒定→零区间），delegate 原生崩溃；**混合校准（50 真实 + 12 合成）
   归零坏 scale**（合成样本给死张量兜底区间），QNN 路径恢复 9 nnEval/s。
   dlc 侧的 `snpe-dlc-quant` 对同样数据无此问题（真实校准直接可用）。

**输入顺序按 dlc 声明序，不能凭经验**：同样是我们自己的 ONNX，11b 的 dlc 声明
`Spatial, Global, Mask`，20b 的声明 `Mask, Spatial, Global`（顺序错了会报
`populateInputTensorFromFiles failed ... index N`）。以 `qairt-dlc-info` 的
`Input Name` 表为准，对应 `make_calibration.py --order`。

tflite 侧 PC 验证也踩坑：Windows TF 解释器加载该量化模型原生崩溃
（0xC0000354，XNNPACK/参考算子都炸），量化参数只能用 flatbuffer schema 直接
解析检查——设备上 QNN 路径运行正常，属平台差异。

### rope/qkv 改写把图结构做到与参考完全一致，但速度仍是 10：根因是 runlist

按参考 dlc 的实际结构改写我们的 ONNX 图（两个 pass，均在
`scripts/` 之外的本轮临时脚本里验证）：

1. **rope 相邻对交换**：`Gather(axis, [1,0,3,2,...])` → 精确的**置换矩阵
   MatMul**（0/1 矩阵，逐比特等价，已验证 `max|d|=0`）。参考用的是
   `Transpose+Conv2d` 形式，所以最终改为 **NHWC 下 Transpose→1x1 Conv(32×32
   置换核)→Transpose**，与参考逐算子一致。
2. **q/k/v 三投影融合**：我们每块有 `MatMul(Wq)/MatMul(Wk)/MatMul(Wv)` 三次
   GEMM（99 个），参考是**一个 361→1152 的 FC + Split**。融合后
   `[x]@[Wq|Wk|Wv]` 等价（无 bias，逐比特相等），Split 是免费视图。

改写后算子直方图与参考**完全一致**：

| op | 参考 | 我们（rope-conv + qkv） |
| --- | --- | --- |
| Reshape | 474 | **474** |
| Transpose | 232 | **232** |
| FullyConnected | 187 | **187** |
| Conv2d | 79 | **79** |
| MatMul | 66 | **66** |
| RmsNorm / Softmax / Split / ElementWiseNeuron | 66/33/33/61 | **66/33/33/61** |
| Eltwise_Binary | 624 | 658 |
| 总计 | 1862 | 1896 |

**但速度没变（仍 ~10）**。于是转向 HTP 编译产物本身，用我们的引擎开
`KATAGO_SNPE_LOGLEVEL=4` 抓 `finalize_runlist`：

| | 参考 dlc | 我们的 dlc |
| --- | --- | --- |
| in_runlist | **67,026** | **525,549** |
| runlist 主项 | 40,651 | 282,925 |
| vec 项 | 24,797 | 33,119 |
| pending_dummy_ops | 3,000 | 20,202 |
| target ops | 1298 | 1285 |

**算子数几乎相同，但我们的 DSP 指令数多 7.8 倍、dummy(对齐/填充)操作多
6.7 倍。** 这就是 2 倍多性能差距的真正来源——不是图结构，而是**同一份算子图
在 HTP 上被编译成了 7 倍冗余的指令流**（大量 DMA/对齐搬运）。NCHW 导出同样
是 523K，与布局无关；`remote-weight rewrite` 两边都是 0 候选；两侧 DSP 侧
runtime options 逐项相同。

**顺带纠正两个测量陷阱（都影响过结论）**：
- `SNPE time:` 的 execute/total 含**多线程排队等待**，比真实每行耗时高 4-7 倍
  （78 次调用对应 103 行，与端到端完全吻合，但分项耗时不可加总）。**只有端到端
  rows/s 可信**。
- 11b 的存根必须带第9字段（5 个输出**节点名**），否则 `SetOutputLayers` 被跳过、
  只暴露 1 个输出，测出来的速度与参考（5 输出）不可比。

下一步（已定位方向）：让转换器产出与参考同等质量的 HTP 图——候选包括离线
`snpe-dlc-graph-prepare`（`--htp_cached_weights` / `--enable_reference_weight_sharing`，
已能成功生成带 SM8550 cache 的 dlc，待接线验证）以及对比 2.39 系转换器的图重写。

### 后续验证：权重已逐字节对齐，runlist 差距仍在（瓶颈锁定在 HTP 编译层）

顺着 runlist 线索又做了三件事，结论是把"图"这一层彻底排除了：

1. **权重去重**：dumponnx 给每个 attention 块的 q/k 各存一份 `ropecos` /
   `ropesinsigned`，ONNX 里 1026 个 initializer 只有 504 个不同（36.6MB 纯重复；
   转换器的 `--enable_tensor_deduplication` 并不合并它们）。用按内容 hash 的
   ONNX 去重 pass 合并后重新转换：

   | | dlc 总大小 | model.params.bin |
   | --- | --- | --- |
   | 参考 | 160.6 MB | **159.2 MB** |
   | 我们（去重前） | 178.9 MB | 177.5 MB |
   | 我们（去重后） | **160.6 MB** | **159.2 MB** |

   **与参考逐字节同规格。** 但 runlist 仍是 523,800（参考 67,026），引擎端实测
   仍是 9.6 rows/s（参考 22）——**权重体积不是原因**。

2. **纯 dlc 推理对比**（`snpe-net-run --use_dsp`，同一输入重复 N 次，绕开我们的
   引擎）：参考 750 ms/行，我们去重后 1200 ms/行（1.6×；去重前同口径为 3.2×，
   说明去重确实省了 DDR 流量，但没触及主因）。

3. **已排除的其他方向**：2.40 转换器（崩在 `ReduceOp::canonicalizeOp`，
   axes 读成垃圾值，这是 2.40 自身 bug；想降到 opset11 绕过也被
   `No Adapter From Version 18 for Split` 挡住）、`snpe-dlc-graph-prepare` 的
   offline cache（生成成功但 FCB dlc 只暴露 1 个输出，需要额外接线）、
   `enable_tensor_deduplication`（无效）、布局 NCHW/NHWC（runlist 相同）。

**结论（此线到此归档）**：11b fp16 在 SNPE 上 9.6 rows/s（5 输出、落子正常），
参考 dlc 同机 22 rows/s。图结构、权重逐字节体积、算子数、运行时选项、精度格式
**全部已对齐**，唯一未解的差异是 HTP 把同一份算子图编译成了 **7.8 倍的指令流**
（`in_runlist` 525,549 vs 67,026；dummy 对齐操作 20,202 vs 3,000）。这只可能从
转换器/编译器一侧解决（2.39 系工具、或正确接线的离线 prepare + cache），不是
图上还能再优化的东西——`ir_optimizer` 三档、per-channel、encoding-opts、
tensor dedup、NCHW/NHWC、2.40/2.51 转换器都已逐个试过。

**因此生产路线定为 int8**：20b + 真实局面校准 = **942 nnEval/s**，与 QNN 参考
（1098）差 1.17×，精度已实测（选点一致率 92%）。fp16 这条线保留为记录，等
转换器侧的突破再考虑。

### 图的输入输出契约有两种（**换模型前先认清楚是哪一种**）

导出器不同，产出的图契约就不同。引擎按形状 + 张量名认，认不出会**拒绝加载**而不是清零：

| 来源 | 输入 | `maskSum` 从哪来 |
| --- | --- | --- |
| KataGo 官方 `dumponnx` | `InputSpatial` + `InputGlobal` + `InputMask`（3 个） | 图内 `Sqrt`/`ReduceSum`/`Div` 自己算 |
| BadukAI 那次转换 | spatial + 全局嵌入(`cTrunk`) + 两个 1 元素标量（4 个） | 外部喂 `sqrt(Σmask)`、`1/Σmask` |

`InputMask` 等于 `InputSpatial` 第 0 通道，**不是废弃输入**（40b 上被 101 个节点消费）。
两个标量 shape 都是 `[1]`，形状分不开——引擎按**量化 scale** 区分（`sqrt(Σ)` 量级 ~19、`1/Σ` ~0.003，
标定出的 scale 差几个数量级），float32 图才退回节点名。

## 待办（2026-11-28 记录，按用户指令）

   **fp16 速度攻关的变量排除记录（2026-11-29 上午，b11，h2h11 协议，同引擎同机）**：

   | 配置 | nnEval/s |
   | --- | --- |
   | 官方 dlc（fp16，2.39 工具）| **21.9** |
   | 我们 qairt f32 / fp16 |6.1 /6.1 |
   | 我们 snpe-onnx-to-dlc f32（2.51 同款工具）|6.1 |
   | NHWC I/O 布局、transformerNHWC trunk |各6.1 |
   | **官方配方复刻**（`--float_bitwidth16` + `--optimization_pass_mode ir_optimizer_disable`，隐藏参数）|6.1 |
   | **rope 旁路探针**（删66个 Gather，输出作废只测速）| **10.3** |
   | act16（4种量化参数）|3.9（恒定，与编码无关）|

   **split-half rope 落地后（2026-11-29 中午，已提交5a9f993d）与逐层 profiling 定位**：

   修复链（b11, h2h11 协议, fp16, 同引擎同机）：
   swap-Gather rope **6.1** → split-half+Q/K权重置换 **9.0**（+48%，ORT 等价
   1.9e-6，金标准=官方四点）→ NCHW trunk+全 Conv 投影 **9.5** → 官方 **21.9**。

   两个结构性修复（都已验证等价）：
   1. **rope**：applyRope/applyRopeHeadLast 改 split-half（Split→X1*cos-X2*sin,
      X1*sin+X2*cos→Concat），Q/K 投影输出通道做块内 even-odd 置换
      （permuteRopeOutChannels，x'[i]=x[2i], x'[i+D/2]=x[2i+1]），split 对 i
      = 原交错对 i 同角 θ_i，Q'K'^T=QK^T 精确。**故意不融合**（b11 learnable
      rope，pass 切 head0 缓存给所有头 = 数值错）；官方也是分解式（Split 在，
      Gather=0）。注意：融合探针证明 rope 曾占~40%（旁路10.3）。
   2. **投影**：NCHW trunk（-transformer-nhwc false）走 buildMatMul→ONNX Conv
      →dlc Conv2d（FC253→0）；NHWC trunk 的 projMatMulNhwc 发 MatMul→FC。
      但官方是 FC187+Conv79 混合——FC/Conv 不是决定因素（我们 FC 版6.1、Conv 版9.5、
      官方 FC 版21.9）。

   **逐层 profiling（snpe-diagview→chrometrace，linting 级，两边同条件）**：
   - 总量：官方91.9s vs 我们230.2s（2.5×）；**均匀**变慢（中位层19.8→35.6μs，
     热点不集中——不是个别算子），全 fp16 ✓，注意力核心算子计数逐项相同
     （MatMul66/Softmax33/RmsNorm66/Transpose232 全等）。
   - **#1 剩余目标：`/scores`（QKᵀ）单层 ours~2950ms vs official~470ms（6×）**，
     ×33 层 ≈ 总差距60%。**Wait 层** ours8997 vs official729ms（同步等待爆炸）。
   - transpose 形态差异：官方每注意力 `qh/transpose`+`kh/transpose`（两个），
     我们只有 `qT/transpose`（一个）；`svT/transpose` 两边相同(~230ms)。
     官方另有独有层 `InputMask/bias/reshapeExpand`(3.5s) 和
     `ffn_linear*/nhwc_post_reshape`（他们多341个 Reshape 的去处）。
   - 我们独有：`qT/transpose`、`rope_y2`、`scoresscaled`（命名差异+结构差异，
     官方-only417 名 vs 我们-only649 名）。
   - 官方 CREATE（HTP 首次编译）31.9s vs 我们103.6s（3.25×，与历史 runlist
     525K vs67K 一致——编译慢的图执行也慢）。

   下一步（按性价比）：改 scores 的操作数布局实验（对齐官方双 transpose 形态 /
   排查 Wait 来源——怀疑 qT Transpose 物化后 HTP 读取停顿），目标把 /scores
   从2950ms 拉到~470ms ≈ 直接到官方水平。
   已排除：转换器工具（qairt vs snpe-onnx-to-dlc 同为6.1）、I/O 布局、trunk
   布局、float_bitwidth、ir_optimizer 开关、5输出绑定（官方+5输出仍21.8）。
   **两个真凶**：
   1. **分解式 rope**：我们的导出用 swap-Gather 变体（上游 KataGo 写法，
      `rope_swap`×66），Qualcomm 的 FuseRotaryEmbedding pass 只认 split-half
      模式（`Split→X1*cos-X2*sin→Concat`），融合静默失败；官方 dlc 里
      Gather=0、Split=33。旁路探针证明它占~40%时间（6.1→10.3）。
   2. **投影层结构**：官方 qkv/ff = Conv2d×66（4D直算），我们 =
      flatten+FullyConnected×253（+33 Reshape、-66 Conv）——旁路 rope 后
      仍差2.1×，主要嫌疑。
   **速度攻关终局记录（2026-11-29 下午，结构路线全部证伪）**：

   rope 形态全家桶（b11, h2h11 协议, fp16, 全部 ORT 对拍等价 + 金标准=官方四点）：
   swap-Gather(原版)6.1 → 轴1-Gather9.2 → split-half9.5 → **Conv置换(官方形态)9.4** →
   rope 旁路上限10.3 → **官方21.9**。所有形态聚在9.2-9.5 ⇒ rope 已不是瓶颈。

   结构匹配到极限也没用：NHWC trunk+FC 投影+Conv-swap rope+E7 顺序（reshape→transpose→
   rope→scores 双新转置来源，与官方层名 khT/transpose 逐一对齐）= **算子直方图98%对齐**
   （14类中8类精确相等：Conv2d79/Concat2/MatMul66/RmsNorm66/Softmax33/Reduce4/
   ElementWise61/Eltwise_Unary1 全等；总1896 vs1862），速度**仍然9.2**。
   剩余差异 = 官方融合 QKV（FC187+Split33，我们 q/k/v 分开=+66FC）、Reshape -33。

   全部排除项：转换器73个 flag 逐项 diff 只差2个无关项（rope_fusion 默认/input_dim）、
   MAC 总量+5%、稳态内存341.6MiB 全同、无嵌入缓存、I/O 维度全同、复用相同
   （avg_batch1.2 vs1.2）、纯吞吐 batches/s7.5 vs18.7（2.5×，单 eval EXEC~2×，
   8线程并发故 sum(EXEC)>墙钟）、逐层均匀1.8×（中位19.8→35.6μs，热点分散）。

   **唯一存活假设 = 转换器版本**：官方 converterVersion=2.39.0.250925215840_163802，
   我们2.51.0.260929；同一个运行时 HTP 编译器（App 的2.51）对两份 dlc 的 IR 编译质量
   不同（CREATE32s vs103s、历史 runlist67K vs525K）。2.39 SDK 社区仓只有2.40+（实测
   NoSuchKey），Windows 版需高通应用中心登录——**需要高通账号下载 QAIRT2.39 才能验证**。
   次级未测项：融合 QKV（官方 Split33 形态，鉴于98%对齐无效，先验低）。


   **2.39 验证 + 融合 QKV（2026-11-29 下午第二轮）**：

   QAIRT2.39 免登录直链拿到（社区仓包名是 `2.39.0.250926` 不是 converterVersion
   串；apigwx 直链 `https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/
   software/sdks/Qualcomm_AI_Runtime_Community/All/2.39.0.250926/v2.39.0.250926.zip`）。
   **包里有 x86_64-windows-msvc 版转换器，不用 WSL**。重要坑：2.39 的 pyd 只支持
   Python3.6/3.8（`libPyQnnModelTools38.pyd`），用3.10 跑会 ABI 错位——症状是
   Reduce 轴读成随机垃圾值（每次运行都变：-1751070028/643/15…），**换 py3.8
   venv 后一切正常**（连最小模型的"垃圾轴"都是这个原因，差点误改图）。
   Windows 版缺 pandas（qnn-onnx-converter 需要），pip 被代理 TLS 拦，
   **uv 装即可**。

   决定性实验（全部证伪）：
   - **官方同版本转换器2.39 + 官方 recipe =9.2**（与2.51 完全相同）→ 版本假设死
   - 静态 batch=1（官方 input_dim=None 对齐）=9.1 → 死
   - 同检查点官方版 s12382M_dec =**21.9**（与 s12002M 的21.8 相同）→ 检查点死
   - **融合 QKV**（列拼接权重+三路 Split，ORT 逐位精确0误差）：算子直方图
     **13类中11类与官方精确相等**（FC187/Reshape474/Split33/Conv79/MatMul66/
     RmsNorm66/Softmax33/Concat2/Reduce4/Neuron61/Unary1 全等），仅剩
     Eltwise+34、Transpose-66；速度9.2→**9.8**

   最终状态：**同检查点、同转换器版本、同 flags、98%+算子直方图、同运行时——
   官方21.9 vs 我们9.8**。所有可测变量（版本/布局/rope形态/顺序/来源/检查点/
   batch/复用/形状）全部受控排除，差距在现有工具看不见的 IR 层（张量步长标注/
   节点次序/子图划分）或官方 ONNX 本身。今天全程：6.1→9.8（+61%）。


   **同结构 fp16 vs int8 受控对比 + int8±362 达标（2026-11-29 晚）**：

   同一张图（b11_fqkv：NHWC trunk + 融合QKV + Conv置换rope + 官方recipe）、同引擎、
   同 h2h11 协议：

   | 变体 | nnEval/s | v/s |
   | --- | --- | --- |
   | **int8（88新鲜样本校准）** | **41.4 /41.4（两场复测）** |54-55 |
   | fp16（同结构） |9.9 |12.3 |
   | 官方 fp16 |21.8 |25.6 |
   | folder3 int8（旧结构） |19.4 |24.0 |

   **结论翻转：图不是慢在结构，是慢在 HTP 对我们图的 fp16 代码生成**——同一张图
   int8 是 fp16 的4.2倍、官方 fp16 的1.9倍。int8 路径（HVX8bit 单元）健康。
   旧结构→新结构也把 int8 从19.4提到41.4（融合QKV大GEMM + 无Gather）。

   **int8±362 = 最初需求达标件**（`b11_fqkv_i8_362.dlc`，86MB）：
   - 速度 **41.1 nnEval /51.5 v/s = 官方1.9倍** ✓（act16±362 只有3.9）
   - komi 覆盖 [-363.4,+360.6] ✓，实测响应扫描通过、**2.84目台阶与理论逐位吻合**
     （k7.5/8/9 输出逐位相同，k10.4/11/12 相同）
   - **无塌缩**：spearman0.977、点位在中央区域（旧±362 是 row1 垃圾）
   - 校准：cal_dump.sh 现场60手自对弈→88 dump（超40地板），`--global-fill 362`
     +2条极值行，**纯 min-max 不用 enhanced**（README 老教训）
   - 旧±362 塌缩根因 =27样本旧校准集（README 已记录的"27样本塌层"问题）
   - 保留的妥协：komi 分辨率2.84目（极端场景无所谓，README 有论证）；空棋盘
     top4 与 f32 不完全一致（spearman0.977 排序完好，KL1.5 是 logit 缩放假象）
   - snpe-net-run 三个坑：输入序按各 dlc 声明（NHWC 版=mask,spatial,global）、
     golden 空间要用 spatial_nhwc、只写第一个输出需 `--set_output_tensors="图名 OutputPolicy"`

   **wFxp_actFP16（fp16激活+int8权重）路线证伪**：snpe-dlc-quant4种 flag 组合
   全部产不出（float_fallback 直接禁用量化器，dlc_quantizer.py:590；参数编码保不住），
   文档还注明运行时支持存疑——纯 int8 达标后此路线不再必要。

   另：27样本校准的 int8（同结构）也会塌（row1垃圾），88样本正常——
   校准样本地板40+ 的教训再次验证。

   **校准源/样本量对照实验（2026-11-30 凌晨，留出测试=全新一局自对弈83局面，
   所有模型均未见过）**：

   | 校准集 | KL mean | KL med | spearman | top1一致 |
   | --- | --- | --- | --- | --- |
   | 自对弈 ×68 |0.1577 |0.1238 |0.920 |52/83 |
   | 自对弈 ×88 | **0.1496** | **0.1165** | **0.924** |48/83 |
   | 自对弈 ×88 +fill362 |0.1668 |0.1397 |0.920 |45/83 |
   | 评级谱 ×150（katagoarchive）|0.2930 |0.2411 |0.892 |42/83 |
   | 评级谱 ×150 +fill362 |0.2600 |0.2376 |0.895 |44/83 |

   三个结论：
   1. **分布 > 数量**：同源自对弈68个完胜异源评级谱150个（KL差近2倍）。
      katagotraining/katagoarchive 的评级谱是高访问强棋，与引擎低访问自对弈
      的激活分布差异，盖过了样本量优势——**跑谱不适合直接做本部署的校准**。
      （同源68→88只挤出 KL-5%、top1 持平——同源已进边际递减区。）
   2. **fill362 的代价很小**（88样本下）：KL+0.017、spearman 持平、top1 -4pp
      ——±362 可以常驻携带，之前的"妥协"担忧在足量样本下不成立。
   3. 同局相邻位置会虚高（a68 同局测试 KL0.093 vs 全新局0.158）——
      **校准/测试必须跨局**，教训记录。

   管线打通记录：katagoarchive.org 官方批量源（每日 tar.bz2，最近8天7288局，
   采样24局）→ 设备端单进程 `writetrainingdata`（-max-visits1，KATAGO_DUMP_INPUTS
   直出引擎输入 dump）→ 配置三键 dataBoardLen/maxApproxRowsPerTrainFile/
   allowedBoardSizes=19-19 + -config 单文件（多 config 触发 include 绝对路径禁令）+
   -what-data-source go4go（ogs 要评分属性、rating 非法值）+ SGF 补 DT[日期] 否则
   SimpleDate 空串崩 + 训练数据写出断言会在中途崩（dump 已落盘不受影响）。
   另：su 内联命令引号会被 adb 吞，一律用脚本文件；app 目录读取需 setenforce0
   （完事 setenforce1 恢复）。

   **样本量/校准方法终局实验（2026-11-30 凌晨，同一留出集 fresh2=83局面）**：

   | 校准 | KL mean | spearman | top1 |
   | --- | --- | --- | --- |
   | 自对弈 minmax ×68 |0.1577 |0.920 |52/83 |
   | **自对弈 minmax ×88** | **0.1496** | **0.924** |48/83 |
   | 自对弈 minmax ×425（5局新样本）|0.1891 |0.900 |47/83 |
   | 自对弈 minmax ×425 +fill362 |0.2177 |0.900 |49/83 |
   | 自对弈 **percentile** ×425 |0.2095 |0.913 |50/83 |
   | 评级谱 minmax ×150 |0.2930 |0.892 |42/83 |

   **结论：样本量不是杠杆，min-max 在几十个样本就饱和、多了反而有害**——
   样本越多观测极值越宽→量化区间被撑大→常见局面分辨率变粗（425比88差26%）。
   percentile（默认分位）也没优势。**minmax×88 是该族最优点**，工程上按
   「88样本+fill362」出货（KL0.167/spear0.920/top145，±362+41速度）；
   追求极限精度用不带 fill 的88版（KL0.150）。评级谱（分布错）与超大样本
   （极值撑宽）两条路都已实验证伪。

   **fp16 之谜破解（2026-11-30 上午）——真正的原因是我们自己多做的33个逐元素乘法**：

   算子直方图对比发现官方 `Eltwise_Binary` 624 vs 我们 658（多34），正好对应我们
   33 个 `scoresscaled`（注意力 `scores × 1/sqrt(headDim)`）。这个 Mul 作用在
   `[1,12,361,361]` 全注意力矩阵上，**在 fp16 下每个层要 ~3M 单位（int8 只要
   0.34M）**——33个层就是 fp16 总时间的大头。官方没有这个 Mul（把缩放折进了权重）。

   修法（数学精确）：把 `1/sqrt(hd)` 折进 Q 投影权重（缩放与投影、RoPE 都可交换，
   Q 只被 QKᵀ 用），删掉 scores 后的 Mul。ORT 对拍 2.8e-5（float32 噪声）。

   实测（同协议 h2h11）：

   | 配置 | 改前 | 改后 | vs 官方21.8 |
   | --- | --- | --- | --- |
   | **fp16** |9.9 | **32.9**（+232%）| **1.51×** |
   | **int8 ±362** |41.1 | **42.3** | **1.94×** |

   精度（fresh2 留出83局面 vs f32）：int8±362 改前 KL0.167/spear0.920/top1 45，
   **改后 KL0.178(中位0.112↓)/spear0.935/top1 53** —— 精度反而更好（Q权重变小
   使量化区间更贴合）。f16/f32 空棋盘金标准 = 官方四点，精确命中。

   算子直方图现在 **13类里12类精确相等**，仅剩 `Eltwise_Binary +1`、
   `Transpose -66`（官方多66个转置）。**"图差距"至此关闭**：此前 2.4x 的
   fp16 差距全部来自这一处冗余算子，而非转换器/版本/布局/结构。

   出货配置更新：int8±362 = **42.3 nnEval/s（官方1.94倍）**，komi±362，
   top1 64% / spearman 0.935。

   **交付批次的两个坑（2026-11-30 上午，用户实测发现）**：

   1. **存根第1字段（模型名）不能带点**。用文件名 `xxx.bin.gz` 当 name 会让任何引擎
      在加载时报 `Model name must contain only alphanumeric characters, underscores,
      and hyphens`（KataGo 校验模型名）。必须传模型 stem（不含扩展名）。
      `make_snpe_stub.py` 已加校验直接拒绝带点名字。
   2. **存根第4字段是 `numInputGlobalChannels`（19），不是棋盘尺寸**。
      脚本参数历史名 `--spatial` 有误导性；19×19 时两值相同所以一直没暴露，
      大棋盘（50）传 50 会让引擎认为需要 50 个全局特征 → 报
      `SNPE input 'InputGlobal' has no data to run`。参数 help 已澄清。

   **komi 填充范围必须匹配棋盘**（9×9 实测）：同一 kata9x9 int8，在 171 个真实
   9 路局面上对比 f16：

   | fill | komi 覆盖 | KL | spearman | top1 |
   | --- | --- | --- | --- | --- |
   |82（9×9 clamp）|±82 |**0.058** |**0.984** |**147/171 =86%** |
   |170（13×13 clamp）|±170 |0.280 |0.969 |125/171 =73% |
   |362（19×19 clamp）|±362 |2.601 |0.773 |82/171 =48% |

   结论：komi clamp = 棋盘面积+1，填充值按目标棋盘选。9×9 权重用 fill82；
   标准 19×19 权重沿用 fill362（需求要求 ±362，代价约 -4pp top1）。

   **大棋盘（50×50）**：M2 的 50 路图在 HTP 上**单次推理正常**，但引擎多线程+
   批处理跑自对弈会崩（`QnnDsp exits ..., undefined m_mutex handle`）；
   加 `-override-config "numSearchThreads=1,nnMaxBatchSize=1"` 后稳定（可正常出 dump）。
   另：50 路 NHWC 导出会在 `blocks.0/pre/mask` 广播失败，NCHW 路径正常。

   **交付批次定稿（2026-11-30 下午）—— 回滚 BadukAI 兼容路线，走自己的方案**：

   用户决定不再兼容 BadukAI 原版引擎（其 dlc 必须 50 字节 XOR 混淆、且引擎硬编码
   5 个输出层名含 `linear_pass2`），改为把我们自己的引擎打进 BadukAI APK。因此：
   - dlc 全部恢复为**明文 ZIP**（XOR 已撤销），导出器里为兼容而加的
     `linear_pass`→`linear_pass2` 改名已回滚（`git checkout`）。
   - APK 只替换 `lib/arm64-v8a/libkatago.so`（我们 8.09MB 引擎），其余条目原样
     复制（同样顺序/压缩方式），uber-apk-signer 签名（v1+v2+v3 验签通过）。

   **folder3 交付清单**（5 模型 × f16/int8 + 存根，全部明文 dlc）：
   b11c768-s12382M、b28c512nbt-s13255194368、b18c384nbt-s9996604416、
   kata9x9-b18c384nbt（19 图支持 ≤19，校准 9路48+13路48，komi fill82）、
   M2-b28c512nbt（50×50 大棋盘，校准 9/19/30/50 各24，komi fill362）。

   **komi 填充必须按模型定标（新发现的硬约束）**：同一 b18c384nbt，int8 在 83 个
   真实局面上对比其 f16：

   | fill | KL | spearman | top1 |
   | --- | --- | --- | --- |
   |362 |3.383 |**0.435（崩）** |3/83 |
   |100 |0.312 |0.908 |51/83 |
   |**20** |**0.111** |**0.945** |**62/83** |
   |无 |0.113 |0.947 |58/83 |

   原因：b18 是 BatchNorm+Softplus 老架构，±362 的极值行把内部激活区间撑爆。
   对比 b28（同 fill362）spearman 0.959 正常，b11 0.920 正常——**只有老架构受影响**。
   故 b18 的 int8 改用 fill20（komi ±20，分辨率 0.157 目）；需要更宽 komi 时用其 f16
   （零量化误差、无窗口限制）。

   引擎内实测（我们引擎 + 明文 dlc）：b28/b18/kata9x9 的 int8 均正常加载走子；
   kata9x9 int8 在 9 路与 13 路都正常（校准含两种棋盘）。

   **两个关键修复（2026-11-30 下午，用户实测反馈后）**：

   1. **"计算不太对"= 存根通道数写错**。对比官方 dlc：`OutputValue 1,1,1,3`、
      `OutputScoreValue 1,1,1,6`、`OutputPolicy 1,19,19,2`。我们所有存根一直写着
      `value=3 score=4 policy=1` —— **score 按 4 通道解码 6 通道数据、policy 按 1
      解码 2**，症状就是满盘 `-11.0` 的分数。已按各自 dlc 的真实输出维度重新生成
      全部 5 套存根（`value=3 score=6 policy=2 own=1`）。
      踩坑：`qairt-dlc-info` 在**中文路径**上直接崩溃（返回 0xC0000005、输出为空），
      必须先复制到 ASCII 路径再读。

   2. **初始化 1-2 分钟 = 我们没落盘 HTP 缓存**。原版 App 首次编译后把编译结果存进
      模型旁的缓存记录，之后十几秒；我们因为 `ValidateCache` 在本机恒返回 0
      （明明没有缓存），干脆 `SetInitCacheMode(false)` 关掉缓存，于是每次都全量编译。
      改为按**缓存文件是否存在**决策：
      - 无 `<dlc>.cache` → `SetInitCacheMode(true)` 让 SNPE 记录编译产物，Build 后
        `DlContainer_Save` 落盘（实测 ~347MB，b11c768）；
      - 有缓存 → 直接**加载该缓存文件作为容器**（`SetInitCacheMode(false)`）。
      实测 b11c768 f16：冷启动 **19s → 热启动 7s**。
      另一坑：App 是 `chdir` 到模型目录再用**相对路径**传两个 `-config`；我们的配置
      解析器对"多个 -config + 绝对路径"会报
      `Absolute paths in the included files are not supported yet`，命令行复现时必须
      先 cd 到该目录。

   APK 重新打包签名（引擎 8,090,112 字节），已放桌面 `BadukAI_1.24_KataGoNPU.apk`。

   **量化精度问题的定量结论（2026-11-30 下午，83 个真实局面）**：

   "分析数字不对"量化后确认是 **komi 填充过宽把 value/score 头撑坏**，不是权重错：

   | b11 int8 的 fill | OutputValue（首局面） | maxΔ vs f16 |
   | --- | --- | --- |
   |362（原交付）| [2.34, -2.34, -8.24] | **2.15** |
   |**100（已改为交付）** | [1.76, -1.84, -5.96] | **0.37** |
   |20 | [2.07, -2.12, -6.98] | 0.88 |
   |f16 基准 | [1.51, -1.47, -6.09] | — |

   0.82 的 winlogit 偏差 ≈ 9 个百分点胜率，用户看到的"满盘 -11.0 分"就是这个
   放大效应叠加上 score 通道数写错（存根 score 4→6、policy 1→2，已修）。
   结论：**±362 komi 的 int8 必然以 value/score 精度为代价**；int8 用
   fill100（覆盖 komi ±100，实际对局足够），需要更宽 komi 或最高精度时用 f16。

   **速度慢的根因（已定位，未修）**：`getBatchPolicy` 返回 CpuLocal（批大小钉在
   2），且 `getOutput` 对每一行单独 `ExecuteUserBuffers` —— 8 个搜索线程在 DSP 上
   完全串行，吞吐 = 1/单次延迟 ≈ 42 nnEval/s（用户机 80 v/s，对应 24ms/次）。
   参考实现的 320 v/s 只能是批量推理（3.1ms/visit）。修法：按 batch N 编译 dlc
   （`-d InputSpatial N,19,19,22`）+ 引擎把 N 行装进同一 buffer、一次 Execute 后
   切片输出；KataGo 侧需要把 batch policy 从 CpuLocal 换成 FixedShape 并设定
   maxBatchSize。预期可达 AQ 同量级。

   **选点正确性系统验证（2026-11-30 晚，用户报"选点乱"后）—— 当前交付栈全部正确**：

   用单/多线程、GTP 复现用户局面，逐模型出子对照（局面 {黑Q16, 白D4} 黑先，8 线程 10s）：

   | 模型 | 出子 | 评价 |
   | --- | --- | --- |
   | b11 f16 | D16（星位）| = 官方 top1 反对称后的点 ✓ |
   | b11 int8 ±20 | D17（小目）| 正规开局 ✓ |
   | b28 f16 | Q3（小目）| 正规 ✓ |
   | b18 f16 | D17（小目）| 正规 ✓ |
   | kata9x9 f16（19路）| F3（挂角）| 正规 ✓ |

   单线程/8 线程同局面都出 D16（多线程推理无竞争问题）；官方 dlc 与我们的
   f16/int8 在同一 dump 上 policy 一致（top3 ~30/30/24%）。空盘出 R4 不是 bug：
   官方 dlc 自己在空盘 dump 上的 prior 就是平的（top6 全在0.083-0.088，星位仅0.04），
   KataGo 空盘选点靠 value+搜索而非尖锐 prior，R4 就在官方 top5 内。

   **dump 撞文件名的解释**：KATAGO_DUMP_INPUTS 的计数器是 per-ComputeHandle，
   8 个 server 线程各自计数 → 写同名文件 → 多线程跑出的 dump 是"不同局面的
   混合体"（看起来像凭多出的棋子），**仅诊断假象，不影响推理**（每线程独立
   buffer）。单线程 dump 干净可用。**结论：多线程跑的 dump 不要直接拿去做校准**。

   **存根实况更正**：`fix_stub_pol2.py` 的打印字符串写死 "policy=1"（误导），
   实际传给工具的是 dlc 真实 OutputPolicy 维数=2 → **交付存根 = score6/policy2**，
   上表即用此存根验证 = 正确。此前"policy=1 已修正"的说法作废。

   用户19:55 截图的乱选点在本机无法复现（同栈全部正确）→ 高度怀疑其手机上
   文件是旧拷贝（如 ±20 之前的 fill362 int8：value 头偏差2.15 会让搜索 value
   全乱、visits 均摊成13-31% 的平顶分布，正是截图形态）→ 需整套重新拷贝。

   **"胜率/选点不对"根因与修复（2026-12-01 凌晨）**：

   根因：BadukAI 的原版 libkatago.so 是作者魔改版，接受 `kata-analyze b25
   ownership true`（颜色+上报间隔**连写**）；我们的引擎 = 上游 KataGo 源码，
   parseAnalyzeCommand 只认分开的两个可选参数 → `b25` 落进 key/value 循环 →
   parseFailed → **kata-analyze 永远返回空/错误，App 拿不到任何分析数据，
   界面上显示的是回退占位值（"乱七八糟的选点、异常胜率"）**。PC 同源复现确认，
   与 DSP/量化/后端无关（genmove 一直正常）。

   修复：gtp.cpp parseAnalyzeCommand 开头新增连写 token 拆分：首字符 b/w 且
   其余全是数字/点 → 玩家=颜色、interval=数字（厘秒），消费该 token。手机实测：
   info 行41条、回调82次、空盘选点 C4/Q4/Q16 全星位、无解析错误。

   测试方法论教训（已验证的坑）：
   - analyze 是异发的，喂命令必须等 "GTP ready" 后再发（FIFO + 就绪轮询），
     否则 sleep 在模型加载期（冷启可达5分钟）耗尽，analyze 刚启动就被下一条
     命令掐死 → 表现为"零 info"（此前多次假阴性都是这个）。
   - diagE 类脚本的 sleep 在 feeder 里不延后管道中已缓冲的命令。

   **附带发现（待修）**：空盘 value 头对照（snpe-net-run 同输入）：
   官方 winrate33%、我们 f16 **32%（一致 ✓）**、我们 int8(±20) **80%（✗）**。
   即 f16 的 value 完全正常，**±20 int8 在空盘/序盘 OOD 输入上 value 头跑偏**
   （校准集全是中盘局面，零棋盘输入的激活超出 min-max 区间）。mid-game 上
   int8 仍可用（value maxΔ0.48）；修法 = 校准集补空盘/序盘局面。
   此前手机截图里空盘67%一类数值 = 解析失败期的占位显示，不代表引擎输出。

   KATAGO_SKIP_LITERT=1 环境开关（诊断用，跳过 LiteRT 全局初始化）；ANALYZE-START/
   ANALYZE-CB stderr 诊断行保留（默认日志级别下不干扰 App）。

   **校准数据集改造：评级对局 + 空盘（2026-12-01 早）**：

   针对"int8 空盘/序盘 value 头跑偏"（空盘胜率0.80 vs 官方0.33，根因=校准集
   全是中盘局面，空盘输入的激活超出 min-max 区间），按用户方案改用
   katagoarchive.org 评级对局：下载2026-10-30~11-27 共16天10547局
   （每天约1-1.5MB tar.bz2，最新存在日=2026-11-27），DT 属性修复后跑
   writetrainingdata（max-visits1，新引擎+setenforce0，trainingwrite 断言崩
   但 dump 先落盘，按3批×40局收得2730个 raw=910样本）。

   两个候选校准集（都 fill20，混合含40个空盘 dump）实测对比（fresh2 83 局：
   value maxΔ / policy KL / spearman / top1；空盘 value 胜率）：

   | 校准集 | 空盘胜率 | maxΔ | KL | spear | top1 |
   | --- | --- | --- | --- | --- | --- |
   | 旧±20（纯中盘88-500）|0.80 |0.482 |0.143 |0.942 |61/83 |
   | A=评级910+空盘40 |**0.54** |0.497 |0.234 |0.955 |66/83 |
   | B=评级350+空盘40 |0.72 |0.564 |**0.141** |**0.963** |**72/83** |

   **采用 B**（选点87% top1、KL 与旧版持平、空盘0.80→0.72）；A 的空盘更准但
   中盘 KL 退化明显。空盘 int8 仍到不了 f16 的0.315——value 头小 logit 的
   精细差（±0.3）在粗步长下损失，属 int8 固有极限；f16 空盘=官方值。
   评级对局确实自带空盘/序盘评估（dump0=空盘局面），分布对症。

   b11/b28/b18 的 int8 已用 cal_b 重量化并入 folder3（走子正常，{Q16,D4} 后
   b11/b28 共识 C3=对星位的3-3 接近）。kata9x9/M2 的 int8 仍是旧±20（需各自
   棋盘的校准 dump，待做）。f16 全部不动（无需校准）。

   备注：writetrainingdata 在测试机必须用 engine_new（App 内旧11/28 引擎在
   重启后的设备上 DSP 起不来 err4000→RmsNorm 校验失败→崩溃）；setenforce0 仍
   必需。
   **2026-12-01 定稿：放弃 int8，f16 为唯一正式交付，folder3 清空重建**：

   决策与理由（用户拍板）：
   - int8 实测仅比 f16 快 **29%**（42.3 vs 32.9 nnEval/s），却带一串校准地雷：
     ±362 komi 校准会毁 value 头（被迫缩到 ±20）、空盘/序盘 OOD（旧校准空盘
     胜率 80%、评级对局校准后仍 72%，官方 33%）、校准集分布敏感（样本变宽
     KL 0.141→0.234）。
   - 原版同为 fp16（官方 dlc 输出全部 `Float_16`），fp16 **无需校准、无 OOD、
     komi 天然无窗口**——显然原版作者算过这笔账。
   - f16 完整满足最初需求三项：**komi ±无限 ✓、速度 1.5× 官方（32.9 vs 21.8）✓、
     精度=官方（空盘 31.5% vs 33%）✓**。

   近期引擎修复（均已入桌面/手机 APK，2026-12-01 09:09 版）：
   - **stale 输出守卫**：约2% 的 SNPE Execute 成功但输出缓冲未写入（全零码→
     value 全解码为张量最小值 -8.44、lead -126），污染搜索的胜率/目差显示
     （用户截图空盘 97% 胜率的根因）。守卫检测 value 张量全零码即重 Execute：
     实测垃圾 4-6→0（retries=5），analyze 胜率 0.97→0.40、scoreLead +16.5→-0.32。
     判定为引擎侧而非权重的证据：同 dlc 同输入 snpe-net-run 永远正确。
   - `kata-analyze b25`（颜色+间隔连写）解析兼容——BadukAI 原版引擎是魔改版，
     上游源码不认此语法导致 analyze 永远返回空，App 显示回退占位乱值。
   - HTP 缓存持久化：冷启 19s→热启 7s。

   int8 实验存档（不再维护，供日后参考）：
   - 评级对局校准管线：katagoarchive.org 最新存在日 2026-11-27，取16天10547局，
     DT 修复→writetrainingdata（max-visits1，新引擎+setenforce0，trainingwrite
     断言崩但 dump 先落盘，3批×40局=910样本）+空盘40；
   - B 方案（评级350+空盘40，fill20）最好：fresh2 top1 72/83、KL 0.141、
     spear 0.963，但空盘 value 仍 0.72（int8 粗步长固有极限）；
   - f16 不需要任何校准，永远与官方一致。

   **下一步：f16 批量推理提速**（komi 已无限制，唯一目标是速度）：
   - dlc 按 batch8 重转：`-d InputSpatial 8,19,19,22 -d InputGlobal 8,19,1,1
     -d InputMask 8,1,19,19`；
   - 引擎 getOutput 从"逐行 Execute"改为"一次 Execute 装载 N 行、输出切片"，
     batch policy 从 CpuLocal 改为跟随 numSearchThreads（用户设置8→每批8行）；
   - 预期 f16 batch8 ≈ 200-300 nnEval/s（当前32.9，官方21.8）。

   **batch>1 探索最终判决（2026-12-01 中午，SNPE2.51 + Hexagon v73）—— 死路，放弃**：

   | 配置 | 转换 | 运行实测 |
   | --- | --- | --- |
   | batch1 NCHW | ✓ | ✓ ~24-30ms/行；DSP 即瓶颈，引擎开销仅几 ms |
   | batch2 NCHW | ✓ | ⚠️ 能跑通（600s 长超时下 exit0），但**首次编译 ~20 分钟**（150s 内的"挂死"全是编译超时假象），storage 复用无效，热跑100行仍1247s——**执行速度无增益甚至更差** |
   | batch4 / batch8 NCHW | ✓ | ✗ DSP invoke 失败（error0x80000414 method3；b4 卡死、b8 编译96s后 SIGABRT）= batch≥4 显存/规模硬天花板 |
   | NHWC batch>1 | ✗ | mask 广播失败（内部形状烧死 batch1；`-transformer-nhwc` 语义与预期相反，符号 batch 重导出仍为 NCHW 输入）|

   方法论教训（已入会话记录）：`adb push dir target`（target 已存在）会嵌套一层 → input_list 找不到，曾伪装成"batch 全灭"；`date +%s%N` 在 toybox 不可靠，计时用 shell `time`；DSP 首编译分钟级，短超时会把"慢编译"误判为"挂死"。

   **结论：f16 batch1 即为本路线速度上限 = 官方 1.5×（32.9 vs 21.8 nnEval/s），满足原始需求"不低于原版"**。batch 提速需换栈：
   ① 接受现状（推荐，需求已达标）；② QNN 后端直连（QNN HTP 原生 batch API = 挂起的"QNN 后端链路测试"，以天计）；③ 多流 batch1 重叠（HTP 可能内部串行，收益不确定）。

   **数据更正（2026-12-02）**：K90PM 上"原版320"是软件界面控盘计算的显示值，**不准确**；benchmark 实测原版 = **65 v/s**。我方同机80（nnEval/s 口径需对齐后再比较）。

   **QNN 直连试验（2026-12-02 上午）**：

   - **关卡1 正确性：PASSED** —— qnn-onnx-converter → 手动模型库 → qnn CPU 后端，空盘 value 与 ONNX Runtime **逐位一致** `[-0.298,0.453,-5.064]`、policy top5 与 f16 参考全同。
   - 关键坑（已实证）：
     - `qnn-net-run`（旧）与 `qairt-net-run`（新）接口不兼容：QairtHtp 导出 `QairtInterface_getInterface`，旧 runner 找 `QnnInterface_getProviders` → "Function is unavailable"；新 runner 只收 `--input_dlc` / `--input_context_binary`，**不收 model .so**。
     - **qnn-onnx-converter 强制 NHWC 输入**（cpp 内 `dims={1,19,19,22}` 无视 NCHW `-d`）——喂 NCHW 数据 = 尺寸相同、静默错位、输出全乱；必须喂 NHWC 原始 dump。
     - 模型库 Windows 路径三连坑：缺 ClangCL 工具集（生成器硬编码 `-T ClangCL`，已打补丁去掉）；转换产物 line14 硬写 `__attribute__((visibility))`（MSVC 不认，替换 `__declspec(dllexport)`）；llvm-objcopy 无 COFF 输出 → 用 SDK 自带 `object-generator.exe`。
   - **batch 经 SystemDlc 在 QNN 运行时下复测：与 SNPE 完全同构的天花板** —— b1✓(200行/40.8s) b2✓(188s/10行,编译主导) b4✗(600s超时) → **batch≥4 的墙在 HTP 层，两个封装都翻不过**；`.serialized` 原生 context binary 路线继续验证中。
   - 计划：QNN 直连 20b（b20c256x2）在测试机 benchmark，对比 BadukAI 内置 20b 原版（原版引擎+原版权重）速度；随后 TF3-b11 同样对比。

   **引擎级速度基准（2026-12-02，小米13 Pro/SM8550 测试机，kata-analyze 10 秒，bench.sh 方法）**：

   | 我们的引擎跑 | v/s | nnEval/s |
   | --- | --- | --- |
   | **b11 f16 dlc**（SNPE/HTP，`b11_cur_f16` 锚+dlc 配对、HTP cache 热载） | **34.6**（末次报告 visits 合计 381/11s） | **30.4**（gtp 日志 `processed rows`=334） |
   | **b20 tflite**（自量化：fp32 头 + int8 权重 dynamic_range，22.6MB；LiteRT + QnnTFLiteDelegate/HTP） | **1366**（合计 15030/11s） | **1382**（关 NN 缓存，visit=真实评估） |

   - 方法：`engine_new` + 156 字节锚 `.bin.gz` 与 `.dlc`/`.tflite` 兄弟文件配对（bench.sh 同款环境），v/s=末次 info 报告 visits 求和÷时长，nn/s=gtp 日志 `processed N rows`（tflite 后端无该打印时用关缓存的 v/s 代替）。
   - 交叉验证：b11 历史值 32.9 nnEval/s ≈ 今日 30.4；b20 tflite/QNN 历史 1098 ≈ 今日 1382；此前 snpe-net-run 裸跑 ~100 evals/s 为异常值（输出落盘污染），引擎级口径可信。
   - 量化产物：`onnx2tf -oiqt` 动态范围版即"fp32 头 + int8 权重"（另有 float32/float16 版）；校准数据 = dumpfresh2 真实局面83盘按通道 mean/std；全 int8（激活也量化）被 onnx2tf conv 通道 bug 挡住，且无需求。

   **量化管线复现（分发后可直接跑通）**——仓库 `scripts/`：

   1. **校准数据**：`python scripts/make_calibration.py --dumps <dump目录> --out <calib目录>`
      （输入为 `spatial_*.raw / global_*.raw / mask_*.raw` 的真实局面 dump，输出 sp/gl/mk 的 npy 与按通道 mean/std）
   2. **批量转换**：`powershell -File scripts/quantize.ps1 -Mode dlc|tflite -InDir <权重目录> -OutDir <输出目录> [-CalibDir <calib目录>] [-Board 19]`
      - `dlc` → `<名字>_f16.dlc`（fp16，`snpe-onnx-to-dlc --float_bitwidth16`）
      - `tflite` → `<名字>_i8.tflite` + `<名字>_i8.bin.gz` 存根（**全 int8**：int8 权重+int8 激活，float32 输入输出）
      - 依赖：QAIRT SDK2.51（`-QnnSdk`）、两个 python 环境（`-PySnpe` 装 onnx/onnxruntime/protobuf、`-PyTf` 装 onnx2tf+tensorflow 2.16+）、本仓库编译出的 `katago.exe`（dumponnx 导出器）
   3. tflite 模式内部四步（全部踩过坑，照做即可）：
      a. `flatten_global_input.py`：把 ONNX 的 `InputGlobal` 从 `[batch,19,1,1]` 改成 `[batch,19]`，全局投影由 Conv1x1 改成 MatMul。否则量化器的内部模型会把 NCHW 的 `[N,19,1,1]` 当 NHWC 读成 C=1，直接 `conv.cc: input_channel % filter_input_channel != 0 (1 != 0)` 失败。
      a'. 老架构（b10/b15/b40/b60，2026-12-08 重做）：`InputGlobal` 本身就是 rank2、全局投影还是 Conv1x1 时，用 `conv1x1_to_matmul.py` 把 1x1 Conv 改写成 MatMul，再把 `InputGlobal` 声明成 rank4 `[1,1,1,19]`、图内 Reshape 回 `[1,19]`。否则 onnx2tf 的校准器分别报 `conv.cc input->dims->size != 4` 和 `TRANSPOSE ... perm 4 != dims 2`。引擎按顺序写 19 个 float，输入 rank 不影响结果。
      b. `quantize_tflite_int8.py --cind-raw`：用 onnx2tf `-oiqt` 做全 int8。校准数组必须**已经是 NHWC 布局**（onnx2tf 把数组原样喂给 NHWC 模型，传 NCHW 会在 conv prepare 报 `19 % ...` 失败），且**归一化必须是单位映射（mean 0 / std 1）**——网络吃原始特征（棋子 ±1、mask 0/1），按 mean/std 归一化会把 mask（std≈1e-6）放大到 1e6，量化图里的 DIV 会被量化成 0 而 invoke 失败/输出 NaN。
      c. `reorder_tflite_outputs.py`：int8 转换会重排图输出（`PartitionedCall:*` 顺序不稳定），而引擎按位置解读，必须把输出顺序恢复成规范序 `[policyPass, policy, value, scoreValue, ownership]`（float/fp16 转换一般已是规范序，脚本用形状自动识别，`--order` 可手工指定）。
      d. `make_snpe_stub.py`：tflite 分支的 `.bin.gz` 必须用**纯元数据存根（约 86 字节）**。用 `make_stub.py`（带 ginputw + 头部权重的拆分存根）会让引擎判定为“主干+头部拆分”格式、用存根里的头部权重重算头部，与全头 tflite 冲突 → 选点全错。
   - 脚本内部先拷贝到 ASCII 临时路径再喂 katago.exe（导出器不认非 ASCII 路径）；路径全部由参数传入，调用方中文路径无碍。
   - 已验证产物：b20c256x2 全 int8 = 22.7MB，PC 端与 ORT 浮点基准对拍 policy top5 一致（量化误差 ~0.3 logit），K90 Pro Max 上 App 内选点 Q16/D16 星位、胜率 ~40%，无 NaN。

   **引擎侧两个配套修复**（同批，缺一不可）：
   - `program/setup.cpp`：编译了 Eigen 后端时，若配置显式给了 `numNNServerThreadsPerModel` 则必须优先采用（此前走 Eigen 分支按搜索线程数=8 建 8 个 NN 线程，每个线程各建一套 LiteRT+QNN delegate 并重复编译 HTP 图，表现为启动慢/推理抢占）。
   - `neuralnet/litertbackend.cpp`：QNN delegate 默认开 `cache_dir`（缓存落模型目录上一级，App 的 files 目录不会被模型导入清掉）；首次启动编译一次，之后 RESTORE 秒开。

      **int8 dlc（SNPE 量化）实验记录（2026-12-04，未定稿）**：
   - **🎯 校准布局 bug（当天定位）**：`KATAGO_DUMP_INPUTS` dump 出的 spatial 是 **NCHW**，而 SNPE dlc 输入声明为 **NHWC**（1,19,19,22）。把 dump 直接喂量化器 = 校准器看到转置特征 → 激活范围全错 → 价值头崩溃（胜率 33%→89%+、output 范围变成 ±600）。**校准集必须先把 spatial 转成 NHWC**（raw 文件转置或 npy `transpose(0,2,3,1)`）。修复后 PC 验证：int8 与 float32 的 OutputValue 差 <0.1、policy maxdiff≈1.2、胜率 0.725 vs 0.744。tflite 线此前已转置所以无此问题。
   - 正确流程：`snpe-onnx-to-dlc` 出 **float32** dlc（fp16 dlc 喂量化器会 0xC0000005 崩溃）→ `snpe-dlc-quant 或 qairt-quantizer --input_dlc <f32.dlc> --input_list <calib_nhwc.txt> --output_dlc <i8.dlc>`。
   - `calib.txt` 每行 = 一个样本的三份 raw，**顺序必须与 dlc 的输入张量序一致**（`snpe-dlc-info` 的 tensor 表：本模型 **mask → spatial → global**；顺序错会报 `populateInputTensorFromFiles failed`）。
   - **设备侧 HTP 执行仍挂起**：GPU/CPU runtime 数值正常（PC 验证 ✓），但 v73/v81 的 HTP 上在线执行 int8 dlc 时 NN 评估**挂起**（5 分钟无任何输出、不报错）；离线 `snpe-dlc-graph-prepare` 缓存方案在 v73 对 b11 有效（113 v/s）但 b18 缓存校验失败、K90（sm8850）缓存被拒。SNPE2.51 对这批 int8 dlc 的 HTP 在线支持存疑 → 需换 QAIRT 版本或改纯 QNN context binary 路线。**在此之前 dlc 交付用 fp16**（已验证），新机型用 **tflite int8**（已验证，b20 ≈2500 v/s）。
   - 参考样本：用户提供的 `Weight-Internet-28B-11165`（zip 内 = 主干-only int8 dlc + 902KB 侧车，版本 20015，原作者用 `snpe-tensorflow-to-dlc` + `qairt-quantizer act_bitwidth=8`）——主干+头部拆分的另一套引擎设计，我们的 dlc 路径要求完整网络5输出，无法直接加载（`SNPE stub parse failed`）。
   - **komi 支持**：tflite int8 输入为 float32 → komi 不受量化限制（受引擎 ±(面积+1) 限幅与模型训练分布约束）；int8 dlc 的 `InputGlobal` 量化范围是校准集决定的（实测 [0,0.5]，引擎 komi 特征 = komi/15）→ **komi ≤ 7.5 才在范围内**，更大的 komi 会被截断。
   - **tflite int8 校准集配方（2026-12-04 定稿）**：**83 个开局局面 + 313 个中盘局面**（`--min-move 10 --max-move 120`）的混合集是当前最优。全用开局（原 83 盘）→ 价值头范围偏窄但开局准、选点略偏；全用中盘/残局 → 激活范围被拉宽，空盘价值偏移（胜率 40%→62%）。混合后 PC 实测：VALUE [2.027,2.385,-4.293] vs float32 [2.024,2.444,-4.389]，胜率 **0.411 vs 0.396**，选点前二一致（D16/Q16）。生成器：`scripts/make_calib_gtp.py --min-move/--max-move`。
   - **设备验证（2026-12-04）**：混合校准版 b20（`_i8mx`）在 K90 上实测**胜率/选点正确**，与 PC 参考一致。tflite int8 主线（b10/b15/b20/b40/b60 全部混合校准）交付完成，`newfolder\\3\\` 为最终产物。
- **今天回退掉的性能实验**：给每个 NN 线程建独立 TFLite interpreter + QNN delegate 会让 delegate 创建失败（QNN 是进程级单例），失败的线程静默回退 CPU，int8 图上 CPU DIV 内核直接断言崩溃（`data[i] != zero_point`），原版 trunk 模型也从 1600 掉到个位数 evals/s。litert 后端已恢复「共享 interpreter + runMutex」（e41bdfd0）。App 的 `gtp.cfg` 里 `numNNServerThreadsPerModel = 1`，本来也没有并行度可用。
- **🎯 拆分模式的正确导出方法（2026-12-05 设备验证通过）**：截断点必须取**带 mask 的**完整图里 trunk/norm **之前**的张量，即 `b20_g2.onnx` 里的 `rconv20/281`（产出 `trunk/norm/scale` 的那个 Add）。
  - ❌ **不能用 `--require-exact-nnlen`（maskless 图）**：maskless 导出的 trunk 激活值本身就与完整模型不等价（实测 max=3.3 vs 正确的 26.6），加上 norm 后喂头算出的 value 是 [-10, 20, -10] 这种垃圾。设备表现：winrate 0.9999、scoreMean 353。
  - ✅ 正确链路：`export_trunk_onnx.py --onnx b20_g2.onnx --trunk-output rconv20/281` → `quantize_tflite_int8.py`（InputGlobal 已是 rank2，flatten 会跳过）→ int8 tflite + `make_stub.py` 存根。PC 验证 value/policy/pass 与完整模型**逐位一致**；设备实测选点 D16/Q4/D4/Q16、胜率 38.9%、目差 -0.9，全部正确。
  - 截断点的定位方法：在 ONNX 里找 p1/g1/v1 三个头的共同输入（`trunk/tip/mask/285`），再往上找它的 producer 链直到 `trunk/norm/scale` 的输入（即 norm 之前那一层）。
  - 引擎侧无需改动：`computeNNHead` 自己做 NHWC→CHW 转置 + trunk/norm(BN)+ReLU + 头部计算，实测与完整模型一致（存根权重、norm 参数 scale=1/beta 与 ONNX 初值逐位吻合）。
- **速度优化的完整 A/B 结果（2026-12-05，K90 / SM8850 / 拆分 b20 / 4 NN 线程）**：
  计时写在 `files/app/kt_timing.txt`（App 的日志界面只收 logger 输出，stderr 不落盘，
  分阶段耗时在设备上原本拿不到）。**先说口径**：App 界面上的大数字是**搜索访问数**（含
  NN 缓存复用），`kt_timing` 里的 `rate` 是**真实 NN 评估数**——两者不是一回事，
  之前"实测 2500 vs 锁上限 1538"的矛盾就是这么来的。
  | 配置 | NN eval/s | invoke 墙钟 | 备注 |
  |---|---|---|---|
  | 基线：perf=2 + 共享解释器+锁 | **1490** | 0.64ms | 持锁 0.65ms → 上限 1538，吻合 |
  | 每线程独立解释器（去锁）| 1369 | 2.34ms | DSP 自己串行，队列从 mutex 移进 DSP，无净收益 |
  | 每线程 + `htp_use_conv_hmx=1` | 1447 | 2.17ms | HMX 约 +6% |
  | `htp_performance_mode=1` / `3` | ~1143 | 2.7~2.9ms | 都比默认 2 差 |
  | NNAPI（原版的 delegate 路径）| 很慢 | — | trunk 图带 3 个 Div，NNAPI 不支持 |
  - **`AllocateTensors` 每次都调，但耗时 0.00ms** —— 跳过它毫无意义（原假设证伪）。
  - **头部不是瓶颈**：head 0.41~0.58ms，4 线程并行后容量 >6000/s。
  - **原版的图确实更瘦**：同一引擎下原版权重 invoke 0.46ms / head 0.41ms，
    我们的 trunk 0.64 / 0.58ms —— 原版把 `sqrt(sum(mask))`、`1/sum(mask)` 当**图输入**
    （引擎算好喂进去），图里没有 Div/ReduceSum/Sqrt；我们的 trunk 有 3 Div + 4 ReduceSum。
  - **同引擎同模型 1184/s vs 原版引擎 2800/s**：2.4× 差距在执行路径（多解释器流水线 /
    调度），不在模型。要追平需把图对齐原版（mask 标量化成输入）后重测。
  - 调参旋钮（App 不给环境变量，全部走 `files/app/` 下的文件，改完重启 App）：
    `kt_nn_threads`（读模型目录上一级，因为 App 每次启动重写 gtp.cfg，而 FUSE 会改写
    `/storage/emulated/0` 下文件的属主）、`kt_skip_alloc`、`kt_htp_perf`、`kt_htp_hmx`、
    `kt_exec`(qnn|nnapi|cpu)。
- **🎯 int8 trunk 在设备上输出退化的根因（2026-12-06，已修复）**：
  症状是拆分模式满屏 `50.0/0.0`、着法全是边线，而 fp16 正常、PC 上 int8 也正常。
  逐层对拍（设备 dump vs PC `snpe-net-run`）定位到**不是** HTP 执行错、也**不是**
  反量化读错，而是 **`snpe-dlc-quant` 给输出张量分配的量化范围太宽**：
  | | min | max | scale | 实际用到的码 |
  |---|---|---|---|---|
  | 默认（`min-max`、无算法）| -1433.06 | 909.44 | **9.186** | **7 / 256** |
  | `--act_quantizer_calibration mse --algorithms cle` | -71.56 | 60.67 | **0.519** | **66 / 256** |
  真实数据只有 ±27 —— 7 个码意味着每个码跨 9.2 个单位，trunk 特征直接被压成常量，
  头部随之算出无意义的 policy。修好后设备 code 与 PC 浮点的 **spearman rho 从 ≈0 升到 0.744**。
  - 校准数据本身是干净的（`spatial∈[0,1]`、`global∈[-0.5,0.5]`，无离群值），锅在量化器选项。
  - 这个 SDK 的 `--algorithms` **只认 `cle`**（`bc`/`tf`/`enhanced` 都报 Invalid optimization），
    `--use_encoding_optimizations` 已废弃；`--act_quantizer_calibration` 取值
    `min-max(默认)/sqnr/entropy/mse/percentile`。
  - **查编码**：`snpe-dlc-info -i x.dlc` 里搜输出层名，形如
    `model.blocks.17/911 encoding : bitwidth 8, min .., max .., scale .., offset ..`。
  - **设备上验证码数**：`KATAGO_SNPE_CODE_DUMP=<file>` 落盘 header `{n, stepFor0, signed}` +
    原始字节；码只落在十来个值上就说明范围又宽了。
  - **dump 必须来自同一次 eval（2026-12-07）**：`KATAGO_RAW_DUMP` 只写第一次 eval，而
    `KATAGO_HEAD_DBG` 原来每次 eval 都覆盖，拿两者对比会把「不同局面/对称」误判成
    「raw 下标布局坏了」（实测 base 与 POL 相关只有 0.715、opt 看似整体错位一格）。
    两个 dump 都加「只写一次」后，同一次 eval 里 `POL == raw base == raw opt`
    （corr 1.000000，最大差 0），说明 raw 布局本身是正确的；文件尾部每次 eval 追加
    policy 的写法也已去掉（原来一个 dump 会涨到 1.6MB）。
- **拆分 trunk-dlc 的完整重建管线（官方权重 → 可用 int8 dlc）**：
  ```
  # 1. 官方权重 → ONNX（PC 上的 onnx 后端构建才有 dumponnx）
  build-onnx/katago.exe dumponnx -model m.bin.gz -out m_full.onnx \
      -nn-x-len 19 -nn-y-len 19 -skip-scale8
  # 2. 截断到 trunk/norm 之前（不能用 --require-exact-nnlen，那是 maskless 的错图）
  python scripts/export_trunk_onnx.py --onnx m_full.onnx --trunk-output <pre-norm张量> --out m_prenorm.onnx
  # 3. 转 float32 dlc（NCHW 声明，SNPE 自己转 NHWC；nbt 的 InputGlobal 是 rank4，不用 flatten）
  snpe-onnx-to-dlc -i m_prenorm.onnx -o m_trunk_f32.dlc \
      -d InputSpatial 1,22,19,19 -d InputGlobal 1,19,1,1 -d InputMask 1,1,19,19 \
      --out_node <同上>
  # 4. int8 量化 —— 必须带 mse，否则输出范围会宽 50 倍（见上一节）
  snpe-dlc-quant --input_dlc m_trunk_f32.dlc --input_list <NHWC校准清单> \
      --output_dlc m_trunk_i8.dlc --act_quantizer_calibration mse --algorithms cle
  # 5. 存根（完整模型文件，含头部权重）与 .dlc 同名配对
  python scripts/make_stub.py <官方.bin.gz> <base>.bin.gz
  ```
  b18 参考数据：`dumponnx` 100.6MB → 截断 897 nodes → f32 dlc 100.8MB → int8 25.7MB；
  截断点是 `model.blocks.17/911`（`model.norm_trunkfinal/scale` 的第一个输入）。

- **nbt 系模型（b18/b28/kata9x9/M2，version 14）的 sidecar 与拆分（2026-12-05）**：
  这一族的官方权重文件与标准 KataGo 格式有四处不同，`loadNNHeadWeights` 和
  `make_stub.py` 都已适配（commit `4573978e` / `c72fa9a0` / `7b3dee47` / `d292c2b0`）：
  1. **没有 `ginputw` 块** —— 主干内部自己做全局投影，CPU 头也用不到它
     （拆分导出时 `gEmbedInputIdx=-1`，`computeGlobalEmbedding` 根本不会被调用）。
     解析器按**字节**扫 `ginputw` / `trunk/norm` / `model.norm_trunkfinal`，取先出现的那个；
     注意 `c.line()` 已经越过了换行，所以搜索**不能带前导 `\n`**（`7b3dee47` 修的就是这个，
     否则每个 nbt sidecar 都报"标记缺失"，拆分静默失效）。
  2. **`trunk/norm` / `trunk/actv` 叫 `model.norm_trunkfinal` / `model.act_trunkfinal`**，
     而且位于主干块**之后**（离 dims 可能有 100MB+），不能用 32 行窗口扫。
  3. **所有头部层名不同**（架构完全一致，只是名字换了）。`mapLayerName()` 里有 18 条别名：
     `model.policy_head.conv1p`→`p1/intermediate_conv/w`、`conv1g`→`g1/w`、`biasg`→`g1/norm`、
     `linear_g`→`matmulg2w`、`bias2`→`p1/norm`、`conv2p`→`p2/w`、`linear_pass`→`matmulpass`、
     `model.value_head.conv1`→`v1/w`、`bias1`→`v1/norm`、`linear2`→`v2/w`、`bias2`→`v2/b`、
     `linear_valuehead`→`v3/w`、`bias_valuehead`→`v3/b`、`linear_miscvaluehead`→`sv3/w`、
     `bias_miscvaluehead`→`sv3/b`、`conv_ownership`→`vownership/w`。
     权重形状逐一对过：`linear_g` [144,48]=cP1×3、`linear2` [144,128]=cV1×3，与标准的
     `matmulg2w`/`v2/w` 完全一致。注意 `conv2p`/`linear_pass` 是 **2 通道**（base+optimism），
     CPU 头只取 base 通道。
  4. **激活是 MISH 不是 ReLU**（sidecar 里有 `ACTIVATION_MISH` 标记行）。`bnRelu` 与 value 头
     的 `v2` 激活都会按 `NNHeadWeights::useMish` 切到 `mishScalar(x)=x*tanh(softplus(x))`。
     **这是"选点/胜率全错"的根因**：修之前空盘首着给边线，完整模型给角落。
  - 侧车产物：`make_stub.py official.bin.gz out.bin.gz`（无 ginputw 时自动省略该块）。
  - 拆分 `.dlc` 产物：`export_trunk_onnx.py --trunk-output <norm前的张量>` →
    `snpe-onnx-to-dlc`（NCHW 声明，SNPE 会转成 NHWC，实测 `1,19,19,C`）→
    `snpe-dlc-quant --input_list <NHWC校准>` → 存根与 `.dlc` 同名配对（`_dsplit` 后缀）。
  - 引擎侧：`snpebackend.cpp` 识别完整模型存根（第 5 行 `trunk`）→
    `createComputeHandle` 里 `loadNNHeadWeights` → `getOutput` 里唯一输出且元素数 =
    `area*cTrunk` 就走 `computeNNHead`（`computeNNHead` 内部会把 NHWC 转 CHW）。
  - **CLI 验证方法**（测试机，不走 App）：
    ```
    # 1) 必须把 APK 的 native lib 目录放进 LD_LIBRARY_PATH，否则 DlContainer_OpenBuffer FAIL
    APKLIB=$(ls -d /data/app/*/net.kir.baduk_ai*/lib/arm64)
    # 2) DSP 端 skel 版本要和宿主 SNPE 匹配：系统 /vendor/lib/rfsa/adsp 里的是旧版，
    #    要把 QNN SDK 的 hexagon-v73/unsigned/libSnpeHtpV73Skel.so 放进 ADSP_LIBRARY_PATH
    LD_LIBRARY_PATH="$PWD:$APKLIB:/vendor/lib64:/system/vendor/lib64" \
    ADSP_LIBRARY_PATH="$PWD:$APKLIB:/vendor/lib64" \
    KATAGO_NO_DELEGATE=1 ./katago gtp -model xxx.bin.gz -config gtp.cfg
    # 期望日志：
    #   SNPE: full-model sidecar (split mode): name=... ver=10008 ...
    #   SNPE: split model detected, head weights loaded: cTrunk=384 cP1=48 ...
    #   SNPE: split model, head computed on CPU (cTrunk=384)
    ```
  - **设备端 CLI 环境（2026-12-06 实测，K90 PM）**：App 里的引擎跑得通、CLI 却段错误，
    差别全在环境。**最可靠的办法是直接读正在运行的引擎进程**：
    ```
    # 找到引擎进程（App 跑分析时才有）
    for p in /proc/[0-9]*; do tr '\0' ' ' < $p/cmdline 2>/dev/null | grep -q katago && echo $p; done
    tr '\0' '\n' < /proc/<pid>/environ | grep -E 'LD_LIBRARY_PATH|ADSP'
    ```
    K90 PM 实测到的两行（**照抄即可**）：
    ```
    LD_LIBRARY_PATH=<APKLIB>:/data/data/net.kir.baduk_ai/files/app/hexagon:/vendor/lib64:/system/vendor/lib64
    ADSP_LIBRARY_PATH=<APKLIB>;/data/data/.../app/hexagon;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp
    ```
    两个坑：
    1. **`ADSP_LIBRARY_PATH` 用分号 `;` 分隔，`LD_LIBRARY_PATH` 用冒号 `:`** —— 混用会导致
       SNPE 找不到 skel（`Failed to load skel, error: 1002` → `QnnBackend_DeviceCreate()
       failed` → 段错误）。脚本里写 `su ... -c "A=B;C=D cmd"` 还会被 shell 当成分号断句，
       要把路径放进脚本文件的变量里。
    2. **`files/app/hexagon/` 才是 skel 目录**（191MB，`libQnnHtpV68~V81Skel.so`）。SNPE 2.51
       内部走 QNN，要的是 **Qnn**Htp skel，不是 SnpeHtp skel —— 推错文件会报
       `Undefined symbol snpe_2_51_0_skel_handle_invoke_uri`（系统 vendor 里的是旧版）。
    其它踩过的：
    - `/sdcard` 是 `noexec`，二进制要放 `/data/local/tmp` 或 app 自己的 files 目录
    - `export LD_LIBRARY_PATH` 之后，脚本里的 `printf`/`grep` 会被 vendor libc++ 弄坏
      （`cannot locate symbol _ZNSt3__113__hash_memoryEPKvm`）—— 引擎自身有
      `pinSystemLibcxx()` 兜底，shell 工具没有；要么内联设置，要么用完立刻 `unset`
    - 模型放 `/sdcard` 时 app uid 读不到，放 `/data/data/<pkg>/files/` 下并 chown
    - 早前用 `su <appuid>` 走 `/storage/emulated/0/Android/data/...` 会因 FUSE 改写属主失败
  - 中间量对拍：`KATAGO_HEAD_DBG=<file>` 会落盘 T/P1/G1/GP/V1/VP/POL（每块 = 8字节tag +
    int64 元素数 + float32 数据），用来定位是哪一层算错。

- **拆分方案（储备优化）**：`scripts/export_trunk_onnx.py` 把 ONNX 截断到 trunk 输出（p1/g1/v1 共用张量，如 `trunk/tip/mask/285`），int8 量化后与带头部权重的 `.bin.gz` 存根配对；引擎 split 路径（`litertbackend hasHead` / `computeNNHead`，`KATAGO_HEAD_DUMP` 可导出 trunk 特征调试）在 NPU 跑 trunk、C++ float32 算头——原版结构，价值头完全不经过量化。

**打包产物**：APK 见 GitHub Release 与 `newfolder\katago-npu-android\`（repack 见 `scripts/repack_apk.py`，同时替换 `libkatago.so` 与 `libkatago_without_snpe.so` 两个槽位；`libtensorflowlite.so` 保留原版——`libimgToSgf.so`/`libleelaz.so` 对它带版本节点依赖，C-API 运行时改为部署在 App 的 `files/app/libtensorflowlite.so`，litertbackend 的回退搜索会找到它）。

   剩余选项：①QNN 后端链路测试（qnn-onnx-converter→context binary→qnn-net-run，
   验证是否 SNPE 前端特有）②向 BadukAI(aki65) 索取 ONNX/导出配方（唯一能看见
   "看不见差异"的途径）③接受9.8（int8 percentile25.3 v/s 已≥官方24.5）。   下一步选项：①拿到 QAIRT2.39 重转验证（决定性）②向 BadukAI/社区要转换配方或 ONNX
   ③接受现状（fp16=9.4；int8 percentile 已25.3 v/s ≥ 官方24.5）④继续结构挖掘。

   **修复路线**（rope，数学等价可证）：interleaved rope 对 (2i,2i+1) 用角θ_i
   ⟺ 先做固定的 even-odd 置换 x'=[evens,odds] 再做 split-half rope（split 对
   (i,i+d/2) 同样用θ_i，Q/K 同置换则 QKᵀ 不变）——把置換折进 Q/K 投影权重行
   （W·Pᵀ），导出 split-half 形态 → 过融合 pass → 单个 RotaryEmbedding op。
   需要数值对拍（ORT 随机输入 allclose）后才能用。投影层 FC→Conv2d 是第二步。

   fp16 生产配方（已验证）：`snpe-onnx-to-dlc --float_bitwidth16
   --optimization_pass_mode ir_optimizer_disable --out_node <5个输出>`，
   官方元数据对照全同（`optimization_pass_mode` 是隐藏参数，help 里没有）。
1. **dlc 的 float32 I/O + int8 内部**（2026-11-29 凌晨实测，路线走通一半后卡住）：
   - 已验证可行的部分：`snpe-dlc-quant --dump_encoding_json` 导出编码 → 删8个
     I/O 张量编码 → `qairt-converter --quantization_overrides` →
     `snpe-dlc-quant --override_params --float_fallback`（不带 input_list）。
     产物 `b11_fio.dlc` 的 I/O 确实是 `Float_32`、内部4534个 `uFxp_8` ✓。
   - 卡住的点：**HTP 校验拒绝 `RmsNorm`（error1002 "Layer parameter value is
     invalid"）**，因为 float32 边界沿输入前处理链（InputMask/sum、biasshift、
     conv_spatial…）传播，RmsNorm 的输入成了 float32。
   - 尝试过且失败的映射修复：编码 dump 用量化器内部张量名（带 `/42_fc`、`/0`
     后缀），转换器按图张量名查——按节点名重命名（fio3：1910 float，更糟）、
     按张量名剥后缀（未完成验证）都对不齐；`212` 个 float 节点的张量名**精确
     命中 JSON 却仍 float**（float_fallback 的边界传播规则压过了编码）。
   - **结论倾向**：SNPE 侧没有 tflite 那种原生 float-I/O 支持
     （`--act_bitwidth32` 直接报错 only8 or16），override/fallback 路线被
     转换器的传播语义挡住。**dlc 要 ±362 komi 的现实答案是 act16**
     （uFxp_16，实测 KL0.043 / ±362 @0.011目 / 约半速）；float32 I/O 是
     tflite 路径的固有优势。若要继续攻 dlc float-I/O，下一抓手是搞清
     float_fallback 的边界传播规则（或给 RmsNorm 前插 Quantize 屏障）。
   - 产物（可复用）：`b11_ns_enc2/3/4.json`（编码各版本）、`b11_fio{,2,3}.dlc`、
     `b11_ns.dlc`（未简化 float 图）、`b11_ns_q.dlc`（未简化正常量化，**HTP 可跑**）。

2. **humanv0 第4输入 `InputMeta`**（sgf 元数据，192维）：`b18c384nbt-humanv0.bin.gz`
   的 ONNX 有 `model.sgf_metadata_encoder`，qairt-converter 报
   `Node model.sgf_metadata_encoder.mul1: 'InputMeta'`。原版引擎能直接加载该权重
   （未量化），需查反汇编确认原版如何喂第4输入（`katago_full_disasm.txt` 中
   `InputMeta`/`sgf_metadata` 字符串计数为0——可能在字符串段外或名字被裁剪，
   需换法查），再给引擎加第4输入支持。
3. **9×9 单独处理**：`kata9x9-b18c384nbt-20231025.bin.gz` → dumponnx `-nn-x-len 9
   -nn-y-len 9` → board=9 的 dlc/tflite；且9×9 运行时**不能**开
   `gtpForceMaxNNSize`（会把9×9 pad 到19×19 图），需要独立配置或自动检测。
4. **50×50 大棋盘引擎**（2026-11-29 凌晨：**引擎已编好并验证**）：
   `build-android/arm64-v8a-big/libkatago.so`（`-DUSE_BIGGER_BOARDS_EXPENSIVE=1`，
   `EXTRA_CMAKE_ARGS` 由 build-android.sh 新增支持），设备实测
   `boardsize 9/13/19/21/30/50` 全接受、51 拒绝（`MAX_LEN is 50`）✓；
   宿主导出工具 `build-onnx-big/katago.exe`（`USE_ONNX_EXPORT=ON` + 同 flag，
   需 vcvars64 + zlib.dll）也已编好。`M2-b28c512nbt` 已按50×50 导出
   （`M2_50.onnx`278MB → `M2_50_f32.dlc`279MB → stub `M2_50.bin.gz`），
   **剩余：设备自弈校准 → int8 → 空50/21路金标准 → 大棋盘引擎实测对局**。
   原版 BadukAI 的大棋盘引擎 `libkatago_large_boards_cpu.so`（7871400字节）
   在 APK lib 目录，尚无其反汇编（`katago_full_disasm.txt` 是主库的）。

5. **打包交付**：编译完引擎后，引擎 + 完整运行库放到
   `D:\DS\go\新建文件夹\katago-npu-android`，尽可能覆盖高通机型，
   **最低从骁龙888（Hexagon v68）开始**——stub 需 v68/v69/v73/v75/v79/v81/v85
   全套 + 对应 skel + libSNPE/libSnpeHtpPrepare/libcdsprpc 等 FastRPC 依赖。
6. **棋盘尺寸切换的正确性验证**（用户提出，必须实测）：加速图是固定19×19，
   小棋盘靠 `gtpForceMaxNNSize=true` 填充进图——**要验证的不是"能不能开"，而是
   "分析选点是否越界"**：显示9路棋盘时，引擎/权重是否仍按19路分析、给出的选点
   是否落在9路之外（如 D16）。验收标准三条：
   (a) `boardsize9` 被接受；(b) 每手 `genmove` 都在 A1..H9/J9 内（KataGo 跳过 I 列）；
   (c) `kata-raw-nn` 的 policy 在盘外区域概率≈0（mask 生效）。
   `boardsize>19` 直接被 `Board::MAX_LEN=19` 拒绝——超过19路必须走第4项的大棋盘引擎。
7. **小棋盘上 int8 校准退化**（第6项实测的新发现）：9路填充输入喂 int8 dlc，
   policy 内部7×7 **完全相同（bit-exact 常数）**——校准数据全是19×19 满盘，
   OOD 的填充输入让中间激活饱和。对照：同一输入 f32 dlc 有结构（distinct=42），
   但其峰值落在盘外墙区（19×19 训练的模型看到角落孤岛本身就是 OOD），
   被 mask 挡掉后盘内质量也一般。**功能正确**（genmove 全在界内、policy 打印
   就是9×9 网格、盘外≈0），**但分析质量降级**。修法：校准集掺入小棋盘填充样本
   （`boardsize9` 自弈 + `KATAGO_DUMP_INPUTS`，即 dump9 那套），让 int8 覆盖
   OOD 激活范围；f32 的盘外峰值属于模型本身 OOD，无解但被 mask 无害。
   **（用户决定：小棋盘切换先记录、暂停推进。）** 相关已知事实：
   - folder2 有9×9 专用权重 `kata9x9-b18c384nbt-20231025.bin.gz`（待办3），
     比拿19×19 权重填充更对路——9×9 专用权重的图本身就是9×9，
     不需要填充，但 `gtpForceMaxNNSize` 与它的交互未验证；
   -13×13 没有专用权重，只能走19×19 填充（同第7项的 OOD 退化问题）；
   - `gtpForceMaxNNSize` 的确切语义还没在源码里定位到
     （`grep gtpForceMaxNNSize cpp/*.cpp` 无命中，可能宏名不同）。




## 集成方需要自己负责的部分（本仓库只提供引擎）

本仓库是**引擎**，不是 App。下面这些是**宿主 App 的职责**，这里只记录契约，
不做实现——换一个 App 宿主，这些都会不同：

| 事项 | 谁负责 | 说明 |
| --- | --- | --- |
| 把 `.dlc`/`.tflite`/`.bin.gz` 放到哪 | 宿主 App | 引擎只接受一个模型路径；同名 sibling（`.dlc`/`.tflite`）决定走哪个加速后端 |
| DSP skel 与 FastRPC 库 | 宿主 App | 引擎会尝试预加载 `libcdsprpc.so` 并推导 hexagon 目录，但**不负责分发**这些库 |
| `ADSP_LIBRARY_PATH` | 宿主 App（推荐）或引擎自推 | 引擎会推导 `<模型目录>/hexagon`、`/data/data/<pkg>/files/app/hexagon`；宿主显式设置更稳 |
| 私有目录里的文件属主/SELinux 标签 | 宿主 App | 由 App 进程自己创建文件即自动正确；root/adb 推入的文件需手工改 owner + `chcon`（含 App 的 MLS categories，`restorecon` 补不了） |
| `gtpForceMaxNNSize` 等 GTP 配置 | 宿主 App | 引擎不写配置文件 |
| 首次加载的 HTP 编译耗时（1–2 分钟） | 宿主 App | 大 transformer 首次 `online prepare` 很慢，App 的超时/进度提示要留足 |
| 引擎的 stdout/stderr 消费 | 宿主 App | **必须持续读取**：管道缓冲（Linux 默认 64KB）写满会让引擎阻塞在 `pipe_write` 死锁。引擎已把日志默认降到 ERROR，但宿主不应把 stderr 接到不读的管道 |

**引擎侧的对应保障**（已实现）：模型路径决定后端；输入布局从 dlc 自身 dims 推导；
输出按张量名而非绑定顺序识别；`ADSP_LIBRARY_PATH` 在 FastRPC 初始化前后各设一次；
`libcdsprpc.so` 按名/绝对路径预加载；日志量控制在管道可承受范围内。

## 许可

上游 KataGo 为 MIT（Copyright 2025 David J Wu），见 [`LICENSE`](LICENSE) 与 [`CONTRIBUTORS`](CONTRIBUTORS)。
本仓库新增代码同样采用 MIT。

TFLite（`libtensorflowlite.so`）为 Apache-2.0，运行期 `dlopen`，仓库不分发。
高通运行库（`libSNPE.so`、`libQnn*.so`、`libhta_*`、Skel）为专有，
**不得随本仓库或构建产物再分发**，来源与获取方式见上一节。

## 硬件

| 后端 | 运行时 | 目标设备 |
| --- | --- | --- |
| TFLite + QNN | Qualcomm AI Runtime（QNN HTP） | Snapdragon 8 系（8 Elite 已列为目标） |
| SNPE | SNPE 2.x + HTP v73 Skel | SM8550 / HTP v73 |
| Eigen | 无（纯 CPU） | 全部 |

其他 SoC（MediaTek / Exynos）当前不在范围内。