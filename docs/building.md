# 构建

> **语言：** 简体中文 · [English](building.en.md)

Windows 主机 + NDK 交叉编译出 Android `arm64-v8a` 产物。

## 目录

- [1. 工具链（一次性）](#1-工具链一次性)
- [2. 编译](#2-编译)
- [3. TFLite / QNN / SNPE 运行库](#3-tflite--qnn--snpe-运行库)
  - [LiteRT 后端已移除](#litert-后端已移除)
- [4. 已知陷阱](#4-已知陷阱)
- [5. 验证](#5-验证)

## 1. 工具链（一次性）

> 下文 `<TOOLS_DIR>` 是工具链安装目录（如 `D:/tools`），`<TMP_DIR>` 是临时目录。
> 按实际环境替换。

```bash
# CMake + Ninja（pip 的 cmake wheel 自带 ninja）
python -m pip install cmake ninja -i https://pypi.tuna.tsinghua.edu.cn/simple

# NDK r27c（约 745 MB 压缩包，解压 2.3 GB）
mkdir -p <TOOLS_DIR> && cd <TOOLS_DIR>
curl -L --retry 3 -o android-ndk-r27c-windows.zip \
  https://dl.google.com/android/repository/android-ndk-r27c-windows.zip
unzip -q android-ndk-r27c-windows.zip -d <TOOLS_DIR>/

# Eigen3（header-only；CMake 的 find_package 在 Windows 上必失败，手动指）
curl -sL -o eigen.tar.gz https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
tar -xzf eigen.tar.gz
```

确认四项依赖均已就绪：

```bash
ls <TOOLS_DIR>/android-ndk-r27c/build/cmake/android.toolchain.cmake
ls <TOOLS_DIR>/android-ndk-r27c/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++
ls <TOOLS_DIR>/eigen-3.4.0/Eigen/Core
ls ~/AppData/Local/Programs/Python/Python311/Scripts/{cmake,ninja}.exe
```

## 2. 编译

`build-android.sh` 需要两个环境变量（脚本不再内置默认路径）：

| 变量 | 指向 | 示例 |
| --- | --- | --- |
| `NDK` | Android NDK r27c 根目录 | `/opt/android-ndk-r27c` |
| `EIGEN3_INCLUDE_DIRS` | Eigen 3.4.0 根目录（含 `Eigen/Core`） | `/opt/eigen-3.4.0` |

```bash
export NDK=<NDK 根目录>
export EIGEN3_INCLUDE_DIRS=<Eigen 根目录>

# 纯 CPU（Eigen），无任何外部依赖，用来验证工具链
BACKEND=EIGEN scripts/build-android.sh

# 完整后端（Eigen + TFLite/QNN + SNPE）
scripts/build-android.sh
```

可选变量：`ABI`（默认 `arm64-v8a`）、`BUILD_DIR`（默认 `build-android`）。

产物：`build-android/arm64-v8a/libkatago.so`（PIE 可执行文件，非共享库）。

## 3. TFLite / QNN / SNPE 运行库

**构建期不需要任何 LiteRT/TFLite SDK。** 后端在运行期通过 `dlopen` 加载运行库，
不参与编译，CMake 里没有相关头文件或链接依赖。

| 组件 | 加载方 | 加载方式 |
| --- | --- | --- |
| `libtensorflowlite.so` | `litertbackend.cpp`（TFLite 后端） | `dlopen`，优先裸名，找不到回退绝对路径 |
| `libQnnTFLiteDelegate.so` | `litertbackend.cpp`（QNN delegate） | `dlopen`，与 `libtensorflowlite.so` 同目录 |
| `libQnnHtp*.so` / `libQnnHtpV<NN>Skel.so` | QNN HTP 总入口与 Hexagon 骨架 | 高通专有，设备预装 |
| `libSNPE.so` / `libSnpeHtpV<NN>Stub.so` / `libSnpeHtpV<NN>Skel.so` | `snpebackend.cpp`（SNPE 后端） | `dlopen`，高通专有，设备预装 |

部署时把 `libtensorflowlite.so` 和 `libQnnTFLiteDelegate.so` 放进引擎同目录
（或 `lib/` 子目录），引擎启动时自动查找。高通库一般设备已预装，
缺失时从 QAIRT SDK 取，完整清单和官方下载入口见
[`README.md` §运行库与官方来源](../README.md#运行库与官方来源)。

### LiteRT 后端已移除

本仓库早期使用 Google LiteRT（`libLiteRt.so` + `libLiteRtDispatch_Qualcomm.so`），
现已移除。移除原因与当前方案的可行性如下：

1. **一个进程只能加载一个 TFLite 运行时。** `libLiteRt.so` 通过 `DT_NEEDED` 链入，
   自带 207 个全局 `TfLite*` 符号，与原生 `libtensorflowlite.so` 在同一进程内会发生
   符号冲突并导致崩溃；bionic 不支持 `RTLD_DEEPBIND`，无法隔离。
2. **dispatch/compiler 插件的 ABI 与当前 Android 不兼容。** 2.2.0 的
   `libLiteRtCompilerPlugin_Qualcomm.so` 引用已被移除的
   `android::base::MappedFile::Create`，2.3.2 引用旧设备缺失的
   `android::BBinder::setTransactionCodeMap`，两者均加载失败。
3. **当前方案无符号冲突风险。** `QnnTFLiteDelegate` 自行实现 `TfLiteDelegate` 接口，
   未定义的 `TfLite*` 符号数为 0，耦合点只有 `TfLiteDelegate` 结构体的 ABI。
   原生 TFLite 2.12.0 / 2.14.0 / 2.15.0 / 2.16.1 实测均可 `191/191` 全量委托，
   单批次 0.851–0.869 ms（SM8550 / b20）。

`fetch-litert-sdk.sh` 及相关 CMake 分支已删除，可从 git 历史回溯；
实现细节见 `cpp/neuralnet/litertbackend.{h,cpp}`。

## 4. 已知陷阱

**`BYTE_ORDER` 未定义（必踩）**。bionic 的 `<endian.h>` 不像 glibc 那样定义 `BYTE_ORDER`，
上游 `cpp/core/sha2.cpp:204` 直接 `#error`。arm64 与 x86_64 都是小端，已在 CMake 里钉死：

```cmake
if(ANDROID)
  add_compile_definitions(LITTLE_ENDIAN=1234 BYTE_ORDER=1234)
endif()
```

两个宏都要给——比较式会展开 `LITTLE_ENDIAN`，只定义前者会当成 0 继续报错。

**clang 报 `unable to make temporary file: Permission denied`**。MSYS bash 下要设 Windows
形式的 `TMP`/`TEMP`（`D:\...`），设 `TMPDIR` 无效：

```bash
export TMP='D:\DS\tools\tmp' TEMP='D:\DS\tools\tmp'
```

**不要提 C++ 标准。** 上游 KataGo 按 C++17 编译，提到 C++20 会直接打断
`cpp/core/fileutils.cpp`：C++20 下 `std::filesystem::u8string()` 返回
`std::u8string`（`char8_t`）而不是 `std::string`，4 处编译错。
（早期用 LiteRT 时因其 C API 头是纯 C、只需 C++17，本仓库后端现已改用
原生 TFLite，同样保持 C++17。）

## 5. 验证

```bash
# 产物必须是 aarch64 PIE
file build-android/arm64-v8a/libkatago.so

# 推到设备
adb push build-android/arm64-v8a/libkatago.so /data/local/tmp/katago
adb push model.bin.gz /data/local/tmp/katago/
adb shell 'chmod 755 /data/local/tmp/katago; /data/local/tmp/katago gtp'

# 期待看到 GTP 提示符，然后：
#   list_commands
#   name
#   version
#   quit
```

`version` 在部分 fork 上输出 0 字节且 rc=0——那不是失败。