# katago-npu-android

在 Android 上跑 KataGo 的 NPU 引擎。一个 `libkatago.so` 同时读 `.tflite`（LiteRT / QNN）和 `.dlc`（SNPE），
缺加速文件时回落 Eigen CPU。以子进程 + GTP 的方式被 App 调用。

基于 [KataGo](https://github.com/lightvector/KataGo) **v1.18.2**（MIT）。完整上游历史已保留，
`upstream` remote 可随时合并；上游原始 README 存于 [`docs/upstream/README.md`](docs/upstream/README.md)。

## 状态

**开发中，尚不可用。** 当前仓库 = 上游 v1.18.2 完整快照 + 新增后端骨架，构建链尚未在真机验证。

| 阶段 | 内容 | 状态 |
| --- | --- | --- |
| 0 | 环境准备（NDK / CMake / Ninja） | 完成 |
| 1 | CPU 版（Eigen）交叉编译 | 完成（arm64-v8a，91.8 MB） |
| 2 | LiteRT 后端（int8 `.tflite`，QNN NPU） | 已实现，真机未验证 |
| 3 | SNPE 后端（`.dlc`，HTP v73） | 骨架（接口完整，实现抛异常） |
| 4 | 性能调优 / int8 vs FP16 对照 | 未开始 |
| 5 | 模型转换流水线 | 未开始 |

已完成：工具链打通（NDK r27c + CMake 4.4.5 + Ninja），上游 v1.18.2 在
`arm64-v8a` 上编译通过；LiteRT C API 头文件在 NDK 下零依赖编译通过。
HYBRID 构建（`arm64-v8a`）129/129 通过，产物 92.6 MB，三个后端符号齐全，
`DT_NEEDED` 含 `libLiteRt.so`。未完成：真机未验证；SNPE 后端实现待补。

## 架构

```
App ──stdin/stdout──> libkatago.so（独立进程，PIE 可执行）
                        ├── GTP 命令解析（上游 cpp/command）
                        ├── MCTS 搜索（上游 cpp/search）
                        └── NNInterface 分派（nneval.cpp）
                             ├── 真权重 .bin.gz  → Eigen      （NeuralNetEigen）
                             ├── 存根 + .tflite  → LiteRT/QNN  （NeuralNetLiteRT）
                             └── 存根 + .dlc     → SNPE/HTP   （NeuralNetSNPE）
```

三个后端同时编进一个二进制，按模型文件形态在运行时选择。选子进程而非同进程 JNI 的理由见
[`docs/architecture.md`](docs/architecture.md)。

## 目录

| 路径 | 说明 |
| --- | --- |
| `cpp/` | 上游 KataGo 源码（未改动） |
| `cpp/neuralnet/litertbackend.{h,cpp}` | **新增**：LiteRT 后端，读 `.tflite` |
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

# 完整后端（先拉 LiteRT SDK）
bash scripts/fetch-litert-sdk.sh
scripts/build-android.sh
```

输出 `build-android/arm64-v8a/libkatago.so`。

LiteRT SDK 三件套（头文件 / `libLiteRt.so` / dispatch 库）都锁在 **v2.2.0**，
原因见 `docs/building.md` 第 3 节。

## 与上游的关系

- 上游：[`lightvector/KataGo`](https://github.com/lightvector/KataGo)，MIT
- 基线：`v1.18.2` = `fd0723fdbc0e9d82cf269c9630af8c27c57c07c4`
- 策略：上游代码尽量不改。改动集中在新增文件与 `cpp/CMakeLists.txt` 的 `HYBRID` 分支，合并上游时冲突面小。
- 已修改的上游文件：`cpp/CMakeLists.txt`（新增 `HYBRID` 后端分支）、`README.md`（本文件）。
  其余均为新增文件。

## 许可

上游 KataGo 为 MIT（Copyright 2025 David J Wu），见 [`LICENSE`](LICENSE) 与 [`CONTRIBUTORS`](CONTRIBUTORS)。
本仓库新增代码同样采用 MIT。

**高通运行库不随仓库分发**：`libSNPE.so`、`libQnn*.so`、`libhta_*`、Skel 库均为高通专有，
构建产物不包含，需使用者自行从 QAIRT SDK 获取并在运行时提供。

## 硬件

| 后端 | 运行时 | 目标设备 |
| --- | --- | --- |
| LiteRT + QNN | Qualcomm AI Runtime | Snapdragon 8 系（8 Elite 已列为目标） |
| SNPE | SNPE 2.x + HTP v73 Skel | SM8550 / HTP v73 |
| Eigen | 无（纯 CPU） | 全部 |

其他 SoC（MediaTek / Exynos）当前不在范围内。