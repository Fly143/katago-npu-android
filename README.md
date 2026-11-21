# katago-npu-android

在 Android 上跑 KataGo 的 NPU 引擎。一个 `libkatago.so` 同时读 `.tflite`（TFLite / QNN）和 `.dlc`（SNPE），
缺加速文件时回落 Eigen CPU。以子进程 + GTP 的方式被 App 调用。

基于 [KataGo](https://github.com/lightvector/KataGo) **v1.18.2**（MIT）。完整上游历史已保留，
`upstream` remote 可随时合并；上游原始 README 存于 [`docs/upstream/README.md`](docs/upstream/README.md)。

## 状态

**开发中，尚不可用。** 当前仓库 = 上游 v1.18.2 完整快照 + 新增后端骨架，构建链尚未在真机验证。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 0 | 环境准备（NDK / CMake / Ninja） | 完成 |
| 1 | CPU 版（Eigen）交叉编译 | 完成（arm64-v8a） |
| 2 | 原生 TFLite + QnnTFLiteDelegate（int8 `.tflite`，QNN NPU） | 已实现，真机实测跑通（不再用 LiteRT） |
| 3 | SNPE 后端（`.dlc`，HTP v73） | 自建 `snpebackend.cpp` 已按原版引擎反汇编补全为完整实现，编译链接通过；端到端推理待真机验证 |
| 4 | 性能调优 | 部分完成，仍有 3.0 倍差距，见下 |
| 5 | 模型转换流水线 | 已跑通（见「官方权重 → `.tflite` 的完整链条」）|

已完成：工具链打通（NDK r27c + CMake 4.4.5 + Ninja），上游 v1.18.2 在
`arm64-v8a` 上编译通过；原生 TFLite + QnnTFLiteDelegate 通路在真机实测跑通。
HYBRID 构建（`arm64-v8a`）132/132 通过，产物 94.5 MB，三个后端符号齐全，
`DT_NEEDED` 只含 `libz/libm/libdl/libc`（TFLite 与 SNPE 均运行期 dlopen，不链接）。
未完成：SNPE 后端端到端推理尚未在真机验证。

### 已知问题：与 BadukAI 原版仍有 3.0 倍性能差距（暂时搁置）

同机对照（小米 13 Pro / SM8550 / 20b 权重）。**CPU 频率已锁死**（`performance` governor，min=max），
每项测 3 次取中位数：

| | 我们 | BadukAI 原版 |
| --- | --- | --- |
| t=8 吞吐 | 544 evals/s | 1637 evals/s |
| 每次 eval | 1.80 ms（invoke 0.89 + head 0.88） | 0.61 ms |

**已定位并解决**：头的 `#pragma omp parallel for` 每次调用都重建线程小队，8 个搜索线程抢核时
head 从 t=1 的 0.53ms 退化到 t=8 的 3.0ms（5-6 倍）。换成常驻线程池后 head 回到 0.88ms，
吞吐 192 → 544 evals/s。另外从原版反汇编出向量内核（`libkatago_without_snpe.so` 的 `0x1248b4`，
8 oc × 8 p、16 个累加器、`prfm` 预取，全库 1079 条 `fmla .4s`），按其重写后 t=1 的 head 从
3.72ms 降到 0.53ms。

**剩余差距**：

- `invoke` 0.89ms vs 原版约 0.5ms —— 主干本身差 1.7 倍，候选原因是 QNN delegate 参数
  （`htp_performance_mode` / `htp_use_conv_hmx`）
- head 0.88ms vs 原版约 0.1ms —— 内核已同构，差在流水线与头线程数（原版进程共 27 个线程）
- 用 `simpleperf` 数过 cycles/eval：我们 47.7M、原版 5.44M，且我们 52% 的周期在 `__schedule`
  （原版 1.5%）—— 那是慢 NN 的症状（搜索线程全阻塞在 NN 队列上），不是独立问题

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

### 运行期（仓库不分发，也不进构建产物）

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
| `libtensorflowlite.so` | TFLite 运行时，`litertbackend.cpp` 用它建解释器 | Apache-2.0 | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)（取对应版本 AAR 里的 `jni/arm64-v8a/`），或从 BadukAI / 阿Q APK 的 `lib/arm64-v8a/` 直接提取 |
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
| `libtensorflowlite.so`（TFLite 运行时） | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases)，取 AAR 内 `jni/arm64-v8a/`，或从 BadukAI / 阿Q APK 提取 |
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

# 3. ONNX → float32 TFLite（自动转 NHWC）
python -m onnx2tf -i m.onnx -o m_float.tflite

# 4. int8 量化。必须提供 representative dataset，没有捷径。
aeq --model_file=m_float.tflite --output_model_path=m.tflite
```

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
| 原版 APK 内 `lib/arm64-v8a/libSNPE.so` | 27.5 MB（完整版） | 正常，31/32 符号 ✓ |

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
做 float→定点转换，输出侧反向还原。这与原版引擎反汇编 `0x11ac24–0x11ade0` 的调用序列一致。
（此前探针阶段误判"该库没有 `Snpe_UserBufferMap_*`"，实际 `llvm-nm -D libSNPE.so` 已确认全部导出，已更正。）

**这份库缺的符号**：`Snpe_SNPEBuilder_Save`（缓存落盘这条路走不通，不影响推理）。
`Snpe_SNPEBuilder_ValidateCache` 只在完整版里有。

**已打通：`.dlc` 可被 SNPE 正常加载，且推理走 DSP。**

`.dlc` 文件本身**不是** zip/gzip 等归档（头部是 `axgoJupdj905cbks...`，无 `PK` 魔码，
内容高熵），但**它确实是合法的 SNPE 容器**——之前 `DlContainer_Open` 返回 NULL 的根因
**不是文件格式，而是缺少 DSP 运行环境**。SNPE 打开容器需要与 Hexagon DSP 侧 skel 库
握手，环境不全就失败。

**关键：必须带 `hexagon` 目录的 DSP 环境**（原版 App 的 `hexagon/` 里是各版本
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

**启动方式**（与原版 App 一致，`libkatago.so` 直接当可执行文件跑）：

```sh
libkatago.so gtp -model <stub.bin.gz> -config <gtp.cfg>
```

`.bin.gz` 是**元数据存根**（解压后约 109 字节，含模型名与 `40017 / 22 / 19 / 2 / 3 / 6 / 1`），
引擎读它后按**同名**去找 `.dlc` 本体——两者必须配套、同目录同名。

> 注：以上验证用的是原版引擎（App 内 `libkatago.so`，md5 `15c7f32d...`）。
> 本仓库自建的 `snpebackend.cpp` 已按同一套调用序列（见上）补全为完整实现，
> 编译链接通过，端到端推理待真机验证。

### 图的输入输出契约有两种（**换模型前先认清楚是哪一种**）

导出器不同，产出的图契约就不同。引擎按形状 + 张量名认，认不出会**拒绝加载**而不是清零：

| 来源 | 输入 | `maskSum` 从哪来 |
| --- | --- | --- |
| KataGo 官方 `dumponnx` | `InputSpatial` + `InputGlobal` + `InputMask`（3 个） | 图内 `Sqrt`/`ReduceSum`/`Div` 自己算 |
| BadukAI 那次转换 | spatial + 全局嵌入(`cTrunk`) + 两个 1 元素标量（4 个） | 外部喂 `sqrt(Σmask)`、`1/Σmask` |

`InputMask` 等于 `InputSpatial` 第 0 通道，**不是废弃输入**（40b 上被 101 个节点消费）。
两个标量 shape 都是 `[1]`，形状分不开——引擎按**量化 scale** 区分（`sqrt(Σ)` 量级 ~19、`1/Σ` ~0.003，
标定出的 scale 差几个数量级），float32 图才退回节点名。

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