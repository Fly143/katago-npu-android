# 构建

Windows 主机 + NDK 交叉编译出 Android `arm64-v8a` 产物。

## 1. 工具链（一次性）

```bash
# CMake + Ninja（pip 的 cmake wheel 自带 ninja）
python -m pip install cmake ninja -i https://pypi.tuna.tsinghua.edu.cn/simple

# NDK r27c（约 745 MB 压缩包，解压 2.3 GB）
mkdir -p D:/DS/tools && cd D:/DS/tools
curl -L --retry 3 -o android-ndk-r27c-windows.zip \
  https://dl.google.com/android/repository/android-ndk-r27c-windows.zip
unzip -q android-ndk-r27c-windows.zip -d D:/DS/tools/

# Eigen3（header-only；CMake 的 find_package 在 Windows 上必失败，手动指）
curl -sL -o eigen.tar.gz https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
tar -xzf eigen.tar.gz
```

确认四件东西都在：

```bash
ls D:/DS/tools/android-ndk-r27c/build/cmake/android.toolchain.cmake
ls D:/DS/tools/android-ndk-r27c/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++
ls D:/DS/tools/eigen-3.4.0/Eigen/Core
ls ~/AppData/Local/Programs/Python/Python311/Scripts/{cmake,ninja}.exe
```

## 2. 编译

```bash
# 纯 CPU（Eigen），无任何外部依赖，用来验证工具链
BACKEND=EIGEN scripts/build-android.sh

# 完整后端（Eigen + LiteRT + SNPE）
scripts/build-android.sh
```

产物：`build-android/arm64-v8a/libkatago.so`（PIE 可执行文件，非共享库）。

## 3. LiteRT SDK

HYBRID 需要三样东西，**版本必须一致**——LiteRT 的 dispatch API 在不同构建间不保证兼容
（见 google-ai-edge/LiteRT#6889：`litertlm-android` AAR 与公开仓库构建的 dispatch 库
`LiteRtDispatchGetApi()` 函数表不匹配）。所以下面统一取 **v2.2.0**。

| 组件 | 来源 | 用途 |
| --- | --- | --- |
| 头文件 + 源码 | `LiteRT/releases/download/v2.2.0/litert_cc_sdk.zip` | `litert/c/*.h`，本仓只用 C API |
| `libLiteRt.so` | Google Maven `com.google.ai.edge.litert:litert:2.2.0` 的 AAR，取 `jni/arm64-v8a/` | 运行时本体 |
| NPU dispatch 库 | `LiteRT/releases/download/v2.2.0/litert_npu_runtime_libraries.zip` | 按 SoC 选 v69/v73/v75/v79/v81 |

```bash
bash scripts/fetch-litert-sdk.sh
```

脚本把 `libLiteRt.so` 放进 SDK 根目录（cc_sdk 的 CMake 就是这么找的），并生成
`litert/build_common/build_config.h`。`LITERT_BUILD_CONFIG_DISABLE_NPU` 必须是 `0`，
否则高通路径会被整段编译掉。

### dispatch 库按 SoC 版本选

`litert_npu_runtime_libraries.zip`（v2.2.0）里每个版本一个目录，各有
`src/main/jni/arm64-v8a/libLiteRtDispatch_Qualcomm.so`：

| 目录 | Hexagon | 典型 SoC |
| --- | --- | --- |
| `qualcomm_runtime_v69` | v69 | 骁龙 8 Gen 1 / 8+ Gen 1（SM8450 / SM8475） |
| `qualcomm_runtime_v73` | v73 | 骁龙 8 Gen 2（SM8550）、X Elite（SC8380XP）、SM8635 |
| `qualcomm_runtime_v75` | v75 | 骁龙 8 Gen 3（SM8650） |
| `qualcomm_runtime_v79` | v79 | 骁龙 8 Elite（SM8750） |
| `qualcomm_runtime_v81` | v81 | 骁龙 8 Elite Gen 5（SM8850） |

另有 `google_tensor_runtime/libLiteRtDispatch_GoogleTensor.so`，本仓不用。
zip 里**没有 v68**，骁龙 888（SM8350）需要自行从 QAIRT SDK 取 dispatch。

部署时把对应目录里的 `libLiteRtDispatch_Qualcomm.so` 放到设备上的某个目录，并让
`LITERT_DISPATCH_LIB_DIR` 环境变量指向它。放错版本 → `LiteRtCreateCompiledModel`
返回非 OK，引擎回落到 Eigen。

### 高通 QNN 运行库

`libQnnHtp.so` / `libQnnHtpV<NN>Skel.so` 是**高通专有**，不随本仓分发，设备上
`/vendor/lib64/` 与 `/vendor/lib/rfsa/adsp/` 一般已有；缺失时从 QAIRT SDK 取，
推到设备并设 `ADSP_LIBRARY_PATH`。

完整库清单、SoC 对应表、官方下载入口见
[`README.md` §运行库与官方来源](../README.md#运行库与官方来源)。

## 4. 踩过的坑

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

**不要为 LiteRT 提 C++ 标准**。LiteRT 的 **C++** 头（`litert/cc/*.h`）要 C++20，而 **C** 头
（`litert/c/*.h`）是纯 C，C++17 即可。本仓后端只用 C API，所以保持上游的 C++17。
提标准会直接打断上游 `cpp/core/fileutils.cpp`：C++20 下 `std::filesystem::u8string()`
返回 `std::u8string`（`char8_t`）而不是 `std::string`，4 处编译错。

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