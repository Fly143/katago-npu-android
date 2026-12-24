# 架构

> **语言：** 简体中文 · [English](architecture.en.md)

## 目录

- [为什么是子进程](#为什么是子进程)
- [一次推理的完整路径](#一次推理的完整路径)
- [模型分派规则](#模型分派规则)
- [为什么后端走 dlopen + C API 而不是静态链接](#为什么后端走-dlopen--c-api-而不是静态链接)
- [int8 与量化](#int8-与量化)
- [对称性](#对称性)
- [源码布局](#源码布局)

## 为什么是子进程

引擎跑在**独立进程**里，App 只通过 stdin/stdout 管道跟它说话（GTP 协议）。
不是在 App 进程里 JNI 调 `libkatago.so`。

| | 子进程（本方案） | 同进程 JNI |
| --- | --- | --- |
| 引擎崩溃 | 仅子进程退出，UI 不受影响 | 整个 App 崩溃 |
| 调试 | 直接 `read_file` 读管道里的 GTP 原文 | 要 logcat 捞 |
| 内存 | 引擎 OOM 不拖垮 UI | 共用一个堆 |
| 热路径开销 | 每次 eval 0 次跨边界（都在管道另一头） | 每次 eval 4 次 JNI 往返 |
| 部署 | 引擎换个文件即可，不必重编 App | 引擎是 App 的一部分 |

代价：Kotlin 侧要写一个进程管理 + GTP 客户端；数据不能靠对象传递，只能走文本。
换来的是崩溃隔离和可调试性。对围棋引擎这类长时间运行重计算的场景，这一取舍是值得的。

产物是 PIE 可执行文件，改名 `libkatago.so` 放进 `lib/arm64-v8a/`：
Android 只允许从 APK 的 lib 目录加载 native 代码，用这个名字既满足约束，
又不至于让它在运行时被当成共享库 dlopen。

## 一次推理的完整路径

```
App ──stdin──> [GTP 解析] ──> [MCTS 搜索]
                                  │
                                  ▼
                          nneval.cpp  getOutput()
                                  │
                                  ▼
                     hybridbackend.cpp  按模型形态分派
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
        NeuralNetLiteRT      NeuralNetSNPE        NeuralNetEigen
        (.tflite)            (.dlc)               (.bin.gz 真权重)
              │                   │                   │
        libtensorflowlite.so  libSNPE.so (dlopen)    Eigen 模板
              │                   │
        libQnnTFLiteDelegate.so
        libQnnHtp.so + Skel
```

## 模型分派规则

`detectBackend()` 是唯一的判定点，其他文件不得复制该顺序：

1. **`.bin.gz` 且解压后是有效 float32 真权重** → Eigen
2. 同名 `.dlc` 存在 → SNPE
3. 同名 `.tflite` 存在 → TFLite（`libtensorflowlite.so` + QNN）
4. 都没有 → Eigen

真权重优先，这是上游的语义：带真权重的 `.bin.gz` 不能被同名加速器文件顶掉。
但**不能只看文件大小**——存根文件（只有 descriptor 头）也几 MB，误判会把真权重送错后端。
真正的判据是「解压后 body 是否是 descriptor 声明长度的合法 float32 数组」，
文件大小只当快速筛。

## 为什么后端走 dlopen + C API 而不是静态链接

TFLite 后端通过 `dlopen` 加载原生 `libtensorflowlite.so`，用 `dlsym` 取 TFLite C API
（`TfLiteInterpreter_*` / `TfLiteTensor_*` 等）建解释器，再绑定 `libQnnTFLiteDelegate.so`
做 NPU 加速。SNPE 后端同理（`dlopen libSNPE.so` + `dlsym Snpe_*`）。

| | 静态链接 TFLite | dlopen + C API |
| --- | --- | --- |
| 外部依赖 | 要带 TFLite 运行时进构建产物 | 运行库外置，不进构建产物 |
| 部署 | 换模型要重编引擎 | 换运行库文件即可 |
| 符号隔离 | 与 LiteRT 冲突（见下） | 按需加载，互不干扰 |

选 dlopen + C API：高通运行库是专有的、不随仓库分发，必须外置；
且与 SNPE 后端保持同一模式（都是运行期取符号表）。
代价是自己写 buffer 管理和 pack 逻辑——那部分本来也要写，因为后端的职责就是把
上游 1094 浮点布局翻译成加速器能吃的形状。

**LiteRT 后端已移除**：`libLiteRt.so` 自带 207 个全局 `TfLite*`，与原生
`libtensorflowlite.so` 无法在同一进程共存，因此只能走 dlopen + C API。
完整论证见 [`building.md`](building.md) §3。

产物 `ELF 64-bit LSB pie executable, ARM aarch64, for Android 33`，
`DT_NEEDED` 只含 `libz/libm/libdl/libc`——TFLite 与 SNPE 运行库全部运行期加载。

## int8 与量化

**int8 是硬约束**（手机 NPU 上 int8 吞吐显著高于 FP16/FP32）。

TFLite/QNN 侧的 int8 有两种形态：

- **weight-only 量化**：权重 int8、计算 FP16。体积降到 1/4，算力提升有限。
- **全 int8**：权重和激活都 int8，NPU 走 INT8 MAC 阵列。这是我们要的。

张量接口的 element type 决定输入怎么写：

- `kTfLiteFloat32` → 直接 memcpy float
- `kTfLiteInt8` → 按该张量的 per-tensor scale/zero_point 量化后再 memcpy

**不能假设输入是 float32**。量化模型的输入张量往往就是 int8，按 float 写进去会得到
一堆垃圾而不是报错——这种错误在测试里表现为「引擎能跑但棋力为零」，极难定位。
所以后端在创建 handle 时读每个输入张量的 element type，分派到对应的写路径。

KataDroid 的张量**接口**是 FLOAT32、内核 FP16；我们要的是全 int8，这是两者的实质差异，
不是同一件事的两种说法。

## 对称性

上游 `SymmetryHelpers::copyOutputsWithSymmetry` 做 8 重对称的逆变换。
后端**不做**任何非线性激活（policy 的 softmax、value 的 tanh、ownership 的 sigmoid），
全部交给上游调用方——和 Eigen 后端的行为一致。后端只负责把加速器吐出的原始
logits 摆到 1094 布局的正确位置。

漏掉对称性不会产生崩溃，只会走出完全对称的错误着法——所以这块必须对着
`testbackendreference` 交叉验证，不能只看「能否运行」。

## 源码布局

| 路径 | 说明 |
| --- | --- |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | 分派层，提供上游要的 `NeuralNet::` 18 个函数 |
| `cpp/neuralnet/litertbackend.{h,cpp}` | TFLite 后端（`.tflite` → QNN NPU），运行期 `dlopen libtensorflowlite.so` |
| `cpp/neuralnet/snpebackend.{h,cpp}` | SNPE 后端（`.dlc` → HTP） |
| `cpp/CMakeLists.txt` | 上游文件，只加 `HYBRID` 分支和 Android 字节序定义 |
| `scripts/` | 交叉编译（构建期零 SDK 依赖） |
| `docs/upstream/` | 上游原始 README / Compiling.md 快照 |