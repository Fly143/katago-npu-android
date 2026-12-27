# katago-npu-android

> **语言：** 简体中文 · [English](README.en.md)

[![upstream](https://img.shields.io/badge/upstream-KataGo%20v1.19.0-3f6b9f?style=flat-square&labelColor=2d3748)](https://github.com/lightvector/KataGo)
[![license](https://img.shields.io/badge/license-MIT-2f9e44?style=flat-square&labelColor=2d3748)](LICENSE)
[![platform](https://img.shields.io/badge/platform-android%20arm64--v8a-3ddc84?style=flat-square&labelColor=2d3748&logo=android&logoColor=1b1b1b)](docs/building.md)
[![ndk](https://img.shields.io/badge/ndk-r27c-3f6b9f?style=flat-square&labelColor=2d3748)](docs/building.md)
[![tflite](https://img.shields.io/badge/tflite%20%2F%20qnn-NPU-4c8bf5?style=flat-square&labelColor=2d3748)](cpp/neuralnet/litertbackend.cpp)
[![snpe](https://img.shields.io/badge/snpe%20%2F%20htp-v68%20%E2%80%93%20v81-6b4fbb?style=flat-square&labelColor=2d3748)](cpp/neuralnet/snpebackend.cpp)
[![eigen](https://img.shields.io/badge/eigen-CPU%20fallback-8a8a8a?style=flat-square&labelColor=2d3748)](cpp/neuralnet/hybridbackend.cpp)
[![build](https://img.shields.io/badge/build-C%2B%2B%20%2F%20CMake-f34b7d?style=flat-square&labelColor=2d3748)](docs/building.md)
[![katago-android](https://img.shields.io/badge/katago--android-NPU-2f9e44?style=flat-square&labelColor=2d3748)](https://github.com/Fly143/katago-npu-android)

在 Android 上跑 KataGo 的 NPU 引擎。一个 `libkatago.so` 同时读 `.tflite`（TFLite / QNN）和 `.dlc`（SNPE），
缺加速文件时回落 Eigen CPU。以子进程 + GTP 的方式被 App 调用。

> **本项目完全由 AI 完成。** 如有不正确之处，欢迎提交 [Issue](https://github.com/Fly143/katago-npu-android/issues) 或 [PR](https://github.com/Fly143/katago-npu-android/pulls)。

基于 [KataGo](https://github.com/lightvector/KataGo) **v1.19.0**（MIT）。完整上游历史已保留，
`upstream` remote 可随时合并；上游原始 README 存于 [`docs/upstream/README.md`](docs/upstream/README.md)。

## 目录

- [状态](#状态)
- [架构](#架构)
- [源码布局](#源码布局)
- [下载量化权重](#下载量化权重)
  - [DLC 路线（Qualcomm HTP / SNPE）](#dlc-路线qualcomm-htp--snpe)
  - [tflite 路线](#tflite-路线)
- [下载引擎与运行库](#下载引擎与运行库)
  - [引擎（滚动更新 · 直链固定）](#引擎滚动更新--直链固定)
  - [运行库（`runtime.7z`）](#运行库runtime7z)
- [快速开始](#快速开始)
- [构建](#构建)
- [与上游的关系](#与上游的关系)
- [运行库与官方来源](#运行库与官方来源)
  - [构建期（本仓库脚本已覆盖）](#构建期本仓库脚本已覆盖)
  - [运行期](#运行期)
  - [设备缺失时怎么补](#设备缺失时怎么补)
- [集成方需要自己负责的部分（本仓库只提供引擎）](#集成方需要自己负责的部分本仓库只提供引擎)
- [许可](#许可)
- [硬件](#硬件)
- [文档索引](#文档索引)

## 状态

**真机可用。** 当前仓库 = 上游 v1.19.0 完整快照 + LiteRT/QNN、SNPE、Eigen 三后端，
小米 13 Pro（SM8550）实测通过。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 0 | 环境准备（NDK / CMake / Ninja） | 完成 |
| 1 | CPU 版（Eigen）交叉编译 | 完成（arm64-v8a） |
| 2 | 原生 TFLite + QnnTFLiteDelegate（int8 `.tflite`，QNN NPU） | 完成，真机实测跑通 |
| 3 | SNPE 后端（`.dlc`，HTP v73） | 完成，真机实测跑通（5 输出齐全、reuse 健康、连跑零崩溃） |
| 4 | 性能调优 | 完成（真机实测） |
| 5 | 模型转换流水线（b18 tap-split、其余完整图、TF3 fp16、`.tflite`） | 已跑通；存根格式见 [`docs/Quantization.md`](docs/Quantization.md) 的「存根格式」一节 |

已完成：工具链打通（NDK r27c + CMake 4.4.5 + Ninja），上游 v1.19.0 在
`arm64-v8a` 上编译通过；原生 TFLite + QnnTFLiteDelegate 通路在真机实测跑通。
HYBRID 构建（`arm64-v8a`）通过，产物 8.1 MB（`llvm-strip` 后；保留调试符号的
`katago` 约 90 MB，仅用于崩溃反查），三个后端符号齐全，
`DT_NEEDED` 只含 `libz/libm/libdl/libc`（TFLite 与 SNPE 均运行期 dlopen，不链接）。
SNPE 后端端到端已在真机验证（见阶段 3 与下文各节）。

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

## 源码布局

| 路径 | 说明 |
| --- | --- |
| `cpp/` | 上游 KataGo 源码（未改动） |
| `cpp/neuralnet/litertbackend.{h,cpp}` | **新增**：TFLite + QNN 后端，读 `.tflite`（文件名与 `USE_LITERT_BACKEND` 宏为历史命名，实际走原生 `libtensorflowlite.so`，非 LiteRT） |
| `cpp/neuralnet/snpebackend.{h,cpp}` | **新增**：SNPE 后端，读 `.dlc` |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | **新增**：三后端分派层，提供 `NeuralNet::` |
| `docs/` | 设计与构建文档 |
| `docs/upstream/` | 上游原始文档快照 |
| `scripts/` | 交叉编译、模型转换/量化、校准采集与真机验证脚本（量化链路见 `docs/Quantization.md` 的「脚本清单」） |

## 下载量化权重

不想从零开始量化的，直接从 [release `0.1.0`](https://github.com/Fly143/katago-npu-android/releases/tag/0.1.0) 下载。

`.bin.gz` 是存根（元数据），**必须与同名的 `.dlc` 或 `.tflite` 放在同一目录**，引擎按同名自动选择后端。

### DLC 路线（Qualcomm HTP / SNPE）

| 模型 | 存根 | 加速文件 | 大小 | 棋盘 | 备注 |
| --- | --- | --- | --- | --- | --- |
| **b18** | [`kata1-b18c384nbt-s9996604416-d4316597426.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz) | [`kata1-b18c384nbt-s9996604416-d4316597426.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b18c384nbt-s9996604416-d4316597426.dlc) | 55.7 MB | 1–19 | 主力模型，**tap-split int8** |
| **b28** | [`kata1-b28c512nbt-s13255194368-d5935380940.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b28c512nbt-s13255194368-d5935380940.bin.gz) | [`kata1-b28c512nbt-s13255194368-d5935380940.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b28c512nbt-s13255194368-d5935380940.dlc) | 151.4 MB | 1–19 | 更强，慢约 2 倍，**tap-split int8** |
| **M2** | [`M2-b28c512nbt-s40190750-d164645490.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/M2-b28c512nbt-s40190750-d164645490.bin.gz) | [`M2-b28c512nbt-s40190750-d164645490.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/M2-b28c512nbt-s40190750-d164645490.dlc) | 152.5 MB | **1–50** | 需**大棋盘引擎** + `gtpForceMaxNNSize = true` |
| **humanv0** | [`b18c384nbt-humanv0.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/b18c384nbt-humanv0.bin.gz) | [`b18c384nbt-humanv0.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/b18c384nbt-humanv0.dlc) | 56.5 MB | 1–19 | 人谱权重，需 `humanSLProfile` |
| **kata9x9** | [`kata9x9-b18c384nbt-s6603587840-d252232394.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata9x9-b18c384nbt-s6603587840-d252232394.bin.gz) | [`kata9x9-b18c384nbt-s6603587840-d252232394.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata9x9-b18c384nbt-s6603587840-d252232394.dlc) | 55.7 MB | 1–19 | 9 路专用，按 19×19 构建 |
| **TF3 b10c512** | [`kata1-tf3-b10c512-s3203M-d5937M.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b10c512-s3203M-d5937M.bin.gz) | [`kata1-tf3-b10c512-s3203M-d5937M.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b10c512-s3203M-d5937M.dlc) | 80.6 MB | 1–19 | fp16，transformer，快 |
| **TF3 b11c768** | [`kata1-tf3-b11c768-s12652M-d6659M.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b11c768-s12652M-d6659M.bin.gz) | [`kata1-tf3-b11c768-s12652M-d6659M.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b11c768-s12652M-d6659M.dlc) | 179.0 MB | 1–19 | fp16，transformer，更强 |

**关于 tap-split**：b18 / b28 / M2 / humanv0 / kata9x9 都是 tap-split 架构 —— `.dlc` 只跑主干、
输出 3 个 tap 特征图，5 个头（policy / pass / value / score / ownership）在 CPU 上用 float 算。
这样做是因为 `outputScaleMultiplier` 对**所有图内输出**生效，完整图里 policy 与 value 无法同时
调到合适尺度。每个模型的 `.bin.gz` 里都带着对应的 tap 存根（336 KB – 836 KB）与它需要的
`POST_PROCESS` / `SNPE_OUTPUT_LAYERS` 标记，和 `.dlc` 一起下载、放在同一目录即可。

### tflite 路线

| 模型 | 存根 | 加速文件 | 大小 |
| --- | --- | --- | --- |
| **b10** | [`kata1-b10c128-s1141046784-d204142634.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b10c128-s1141046784-d204142634.bin.gz) | [`kata1-b10c128-s1141046784-d204142634.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b10c128-s1141046784-d204142634.tflite) | 3.0 MB |
| **b15** | [`kata1-b15c192-s1672170752-d466197061.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b15c192-s1672170752-d466197061.bin.gz) | [`kata1-b15c192-s1672170752-d466197061.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b15c192-s1672170752-d466197061.tflite) | 9.7 MB |
| **b20** | [`kata1-b20c256x2-s5303129600-d1228401921.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b20c256x2-s5303129600-d1228401921.bin.gz) | [`kata1-b20c256x2-s5303129600-d1228401921.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b20c256x2-s5303129600-d1228401921.tflite) | 22.7 MB |
| **b40** | [`kata1-b40c256-s12860905472-d3197353276.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b40c256-s12860905472-d3197353276.bin.gz) | [`kata1-b40c256-s12860905472-d3197353276.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b40c256-s12860905472-d3197353276.tflite) | 45.1 MB |
| **b60** | [`kata1-b60c320-s8974867712-d3726032357.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b60c320-s8974867712-d3726032357.bin.gz) | [`kata1-b60c320-s8974867712-d3726032357.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b60c320-s8974867712-d3726032357.tflite) | 104.6 MB |

> DLC 路线需要 SNPE 2.51（27 MB 的 `libSNPE.so`）。2.39 会报
> `SNPE: DlContainer_OpenBuffer -> FAIL`。整包见下面「运行库」。

## 下载引擎与运行库

权重之外还需要**引擎二进制**（`libkatago*.so`）和**运行库**（SNPE / QNN 运行时）。
两者分开下载，所以升级时互不影响。

### 引擎（滚动更新 · 直链固定）

最新引擎固定在 [`release engine-latest`](https://github.com/Fly143/katago-npu-android/releases/tag/engine-latest)，
**标签名不变、内容随版本覆盖**，所以下面两个链接永远有效：

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| [`libkatago.so`](https://github.com/Fly143/katago-npu-android/releases/download/engine-latest/libkatago.so) | 8.5 MB | **标准棋盘引擎**，`Board::MAX_LEN = 19`，≤19×19 棋盘 |
| [`libkatago_large_boards.so`](https://github.com/Fly143/katago-npu-android/releases/download/engine-latest/libkatago_large_boards.so) | 8.1 MB | **大棋盘引擎**，`Board::MAX_LEN = 50`，20–50×50 棋盘（M2 必须） |

两者由编译期常量 `Board::MAX_LEN` 决定，不能运行时切换。大棋盘版跑 19×19 也能用，
只是内存和速度略差。

> **发新引擎时只需要重新上传这两个 `.so`**，不用改本文档、也不用动权重那个 release：
>
> ```bash
> # 标准棋盘版
> gh release upload engine-latest build-android/arm64-v8a/libkatago.so --clobber
>
> # 大棋盘版：构建产物同样叫 libkatago.so，先复制改名再传
> cp build-android-big/arm64-v8a/libkatago.so libkatago_large_boards.so
> gh release upload engine-latest libkatago_large_boards.so --clobber
> rm libkatago_large_boards.so
> ```
>
> 带调试符号的版本（`katago`、`katago_large_boards`，各约 90 MB，用于
> `llvm-addr2line -e katago <地址>` 反查崩溃行）只在**有版本号**的 release 里，
> 例如 [`0.2.1`](https://github.com/Fly143/katago-npu-android/releases/tag/0.2.1)。

### 运行库（`runtime.7z`）

[`runtime.7z`](https://github.com/Fly143/katago-npu-android/releases/download/0.2.1/runtime.7z)（124 MB）
是 SNPE / QNN 运行时 + Hexagon skel 的整包，引擎运行期 `dlopen` 加载。它极少变动，
所以单独挂在有版本号的 release 上：

```
runtime/
├── lib/arm64-v8a/    52 个原生库（libkatago.so 各变体 + SNPE/QNN 运行时）
└── hexagon/
    ├── v68  SM8350 / SA8295 / QCM6490      ├── v75  SM8650
    ├── v69  SM8450 / SM8475                ├── v79  SM8750
    ├── v73  SM8550（本项目实测机型）        ├── v81  SM8850
    └── v85
```

Hexagon skel 按 SoC 版本分子目录，引擎按 `ADSP_LIBRARY_PATH` 找对应的 skel。
只装一个 SoC 的版本即可，把对应目录内容拷到引擎旁的 `hexagon/`。

先查自己的设备要哪个 HTP 版本：

```bash
adb shell getprop ro.soc.model      # 例如 SM8550
adb shell ls /vendor/lib64/libQnnHtpV*.so
```

## 快速开始

```bash
# 1. 构建引擎（需要 NDK r27c + Eigen 3.4.0）
export NDK=<NDK 根目录>
export EIGEN3_INCLUDE_DIRS=<Eigen 根目录>
scripts/build-android.sh

# 2. 量化权重（需要 QAIRT 2.51）
export QAIRT_SDK=<QAIRT 根目录>
export KATAGO_PY=$(which python3)
export KATAGO_TMP=$PWD/work
python scripts/build_full18.py full18 gpsum

# 3. 部署到设备
adb push <MODEL_NAME>.dlc <MODEL_NAME>.bin.gz /data/local/tmp/
```

详细步骤见 [`docs/building.md`](docs/building.md) 与 [`docs/Quantization.md`](docs/Quantization.md)。

## 构建

需要 Android NDK r27c、CMake 3.18.2+（实测 4.4.5）、Ninja、Eigen 3.4.0。详见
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
- 基线：`v1.19.0` = `c246917335c8537714dcbf5b07a833d1a4552c4f`
- 策略：上游代码尽量不改。改动集中在新增文件与 `cpp/CMakeLists.txt` 的 `HYBRID` 分支，合并上游时冲突面小。
- 已修改的上游文件：`cpp/CMakeLists.txt`（新增 `HYBRID` 后端分支）、`README.md`（本文件）。
  其余均为新增文件。

## 运行库与官方来源

构建期与运行期是两类不同的依赖，需分别处理。

### 构建期（本仓库脚本已覆盖）

| 组件 | 用途 | 许可 | 来源 |
| --- | --- | --- | --- |
| Android NDK r27c | 交叉编译 | 专有 | [下载页](https://developer.android.com/ndk/downloads)<br>直链：`https://dl.google.com/android/repository/android-ndk-r27c-windows.zip` |
| Eigen 3.4.0 | 纯 CPU 后端（线性代数库） | MPL2 | [下载](https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz) |

> **Eigen 不是推理引擎**，是一个 C++ 线性代数模板库（矩阵/向量运算）。KataGo 的
> `USE_BACKEND=EIGEN` 用它做 CPU 上的矩阵乘法来跑网络推理，是没有任何加速器
> 文件时的回退路径。速度远低于 NPU，但零外部运行库依赖、header-only（只需头文件，
> 不需要编译链接）。详细安装步骤见 [`docs/building.md`](docs/building.md) §1。

TFLite 与 QNN 运行库**不在构建期引入**——后端通过 `dlopen` 在运行期加载，
CMake 里没有 `LITERT_SDK_DIR` 或任何 TFLite/LiteRT 头文件依赖。

> **LiteRT 后端已移除。** 一个进程只能加载一个 TFLite 运行时；`libLiteRt.so` 通过
> `DT_NEEDED` 链入，自带 207 个全局 `TfLite*` 符号，再 `dlopen` 原生
> `libtensorflowlite.so` 会发生符号冲突并导致崩溃。bionic 不支持 `RTLD_DEEPBIND`，
> 无法隔离，故改用原生 TensorFlow Lite。完整论证见
> [`docs/building.md`](docs/building.md) §3。

### 运行期

运行库分两类：**高通专有**（设备通常预装）和 **Google / 开源**（需自行获取部署）。

**高通专有库——手机上通常已预装，不需要下载任何额外组件。** 引擎在运行时按 SoC 自动选择对应的 Stub：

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

先查自己的设备要哪个 HTP 版本（见上面「运行库」一节的两个命令），再对照下表选 skel 目录。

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

注意：QAIRT 已把 SNPE 与 QNN 合并进同一个 SDK（不再单独发 SNPE 包）。
QAIRT 提供 **Windows 原生版本**（`bin/x86_64-windows-msvc/`），本项目的量化流程
全部在 Windows 上完成，不需要 Linux 虚拟机。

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

---

## 文档索引

**本项目文档**（按主题拆分）：

| 文档 | 内容 |
| --- | --- |
| `README.md`（本文）· [`README.en.md`](README.en.md) | 项目状态、架构、构建、上游关系、运行库来源、集成与许可 |
| [`docs/Quantization.md`](docs/Quantization.md) · [`docs/Quantization.en.md`](docs/Quantization.en.md) | **量化权重**：从零开始的前置条件、int8/fp16 路线、真实局面校准、**TF 直转（精度最高）**、转换与量化工具链、**存根格式**（18 字段元数据 vs 完整模型 sidecar）、`.dlc`/`.tflite` 产出、精度与速度实测 |
| [`docs/Pitfalls.md`](docs/Pitfalls.md) · [`docs/Pitfalls.en.md`](docs/Pitfalls.en.md) | **陷阱与经验**：部署陷阱、测试口径误区、量化陷阱（mask 乘删不得、输出层名、输入顺序、缓存失效、TF 直转五个陷阱等）、实测无收益的方向 |
| [`docs/architecture.md`](docs/architecture.md) · [`docs/architecture.en.md`](docs/architecture.en.md) | 引擎与被测 App 的进程/后端架构 |
| [`docs/building.md`](docs/building.md) · [`docs/building.en.md`](docs/building.en.md) | **本项目构建指南**（Windows 主机 + NDK 交叉编译，从工具链安装到产物验证） |
| [`docs/NetworkArchitectures.md`](docs/NetworkArchitectures.md) | 各 b* 网络架构 |
| [`docs/ONNX_Model_Files.md`](docs/ONNX_Model_Files.md) | ONNX 模型文件契约 |
| [`docs/Analysis_Engine.md`](docs/Analysis_Engine.md) | 分析引擎 |
| [`docs/GTP_Extensions.md`](docs/GTP_Extensions.md) | GTP 扩展命令 |
| [`calib/conv-19x19-60/README.md`](calib/conv-19x19-60/README.md) · [`...README.en.md`](calib/conv-19x19-60/README.en.md) | 19×19 真实局面校准集（60 局）的采集与用途 |

**上游文档**（原样保留，非本项目维护）：

| 文档 | 说明 |
| --- | --- |
| [`Compiling.md`](Compiling.md) | 上游构建说明（英文，v1.19.0）。**本项目构建请用上面的 [`docs/building.md`](docs/building.md)** |
| [`SelfplayTraining.md`](SelfplayTraining.md) | 上游自对弈训练流程 |
| [`TrainingHistory.md`](TrainingHistory.md) | 上游训练历史与检查点说明 |
| [`docs/releasepackaging/README.txt`](docs/releasepackaging/README.txt) | 上游发布包说明（含各版本检查点与人类 SL 网络来源） |
| [`docs/upstream/README.md`](docs/upstream/README.md) | 上游 README 快照 |
| [`docs/upstream/Compiling.md`](docs/upstream/Compiling.md) | 上游构建说明快照 |
