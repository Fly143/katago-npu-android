# Building

> **Language:** English · [简体中文](building.md)

Windows host + NDK cross-compilation producing an Android `arm64-v8a` artifact.

## Contents

- [1. Toolchain (one-time)](#1-toolchain-one-time)
- [2. Compilation](#2-compilation)
- [3. TFLite / QNN / SNPE runtime libraries](#3-tflite--qnn--snpe-runtime-libraries)
  - [LiteRT backend removed](#litert-backend-removed)
- [4. Known pitfalls](#4-known-pitfalls)
- [5. Verification](#5-verification)

## 1. Toolchain (one-time)

> Below, `<TOOLS_DIR>` is the toolchain install directory (e.g. `D:/tools`) and
> `<TMP_DIR>` is a temporary directory. Substitute your own paths.

```bash
# CMake + Ninja (the pip cmake wheel bundles ninja)
python -m pip install cmake ninja -i https://pypi.tuna.tsinghua.edu.cn/simple

# NDK r27c (~745 MB archive, 2.3 GB extracted)
mkdir -p <TOOLS_DIR> && cd <TOOLS_DIR>
curl -L --retry 3 -o android-ndk-r27c-windows.zip \
  https://dl.google.com/android/repository/android-ndk-r27c-windows.zip
unzip -q android-ndk-r27c-windows.zip -d <TOOLS_DIR>/

# Eigen3 (header-only; CMake's find_package always fails on Windows, point at it manually)
curl -sL -o eigen.tar.gz https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
tar -xzf eigen.tar.gz
```

Confirm all four dependencies are in place:

```bash
ls <TOOLS_DIR>/android-ndk-r27c/build/cmake/android.toolchain.cmake
ls <TOOLS_DIR>/android-ndk-r27c/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++
ls <TOOLS_DIR>/eigen-3.4.0/Eigen/Core
ls ~/AppData/Local/Programs/Python/Python311/Scripts/{cmake,ninja}.exe
```

## 2. Compilation

`build-android.sh` needs two environment variables (the script no longer hardcodes
default paths):

| Variable | Points to | Example |
| --- | --- | --- |
| `NDK` | Android NDK r27c root | `/opt/android-ndk-r27c` |
| `EIGEN3_INCLUDE_DIRS` | Eigen 3.4.0 root (containing `Eigen/Core`) | `/opt/eigen-3.4.0` |

```bash
export NDK=<NDK root>
export EIGEN3_INCLUDE_DIRS=<Eigen root>

# CPU only (Eigen), no external dependencies — use this to validate the toolchain
BACKEND=EIGEN scripts/build-android.sh

# Full backends (Eigen + TFLite/QNN + SNPE)
scripts/build-android.sh
```

Optional variables: `ABI` (default `arm64-v8a`), `BUILD_DIR` (default
`build-android`).

Artifact: `build-android/arm64-v8a/libkatago.so` (a PIE executable, not a shared
library).

## 3. TFLite / QNN / SNPE runtime libraries

**No LiteRT/TFLite SDK is needed at build time.** The backends load their runtime
libraries via `dlopen` at runtime; they do not participate in compilation, and
CMake has no related headers or link dependencies.

| Component | Loaded by | How |
| --- | --- | --- |
| `libtensorflowlite.so` | `litertbackend.cpp` (TFLite backend) | `dlopen`, bare name first, absolute path fallback |
| `libQnnTFLiteDelegate.so` | `litertbackend.cpp` (QNN delegate) | `dlopen`, same directory as `libtensorflowlite.so` |
| `libQnnHtp*.so` / `libQnnHtpV<NN>Skel.so` | QNN HTP entry point and Hexagon skeleton | Qualcomm proprietary, preinstalled on device |
| `libSNPE.so` / `libSnpeHtpV<NN>Stub.so` / `libSnpeHtpV<NN>Skel.so` | `snpebackend.cpp` (SNPE backend) | `dlopen`, Qualcomm proprietary, preinstalled on device |

At deployment, put `libtensorflowlite.so` and `libQnnTFLiteDelegate.so` in the
engine's directory (or a `lib/` subdirectory); the engine finds them at startup.
Qualcomm libraries are usually preinstalled; if missing, take them from the QAIRT
SDK. The full list and official download entry points are in
[`README.en.md` §Runtime libraries and official sources](../README.en.md#runtime-libraries-and-official-sources).

### LiteRT backend removed

This repository originally used Google LiteRT (`libLiteRt.so` +
`libLiteRtDispatch_Qualcomm.so`); it has been removed. The reasons and the
viability of the current approach:

1. **Only one TFLite runtime can be loaded per process.** `libLiteRt.so` is linked
   in via `DT_NEEDED` and carries 207 global `TfLite*` symbols; alongside the native
   `libtensorflowlite.so` in the same process this causes symbol conflicts and
   crashes. bionic does not support `RTLD_DEEPBIND`, so isolation is impossible.
2. **The dispatch/compiler plugins' ABI is incompatible with current Android.** The
   2.2.0 `libLiteRtCompilerPlugin_Qualcomm.so` references the removed
   `android::base::MappedFile::Create`; 2.3.2 references
   `android::BBinder::setTransactionCodeMap`, which old devices lack. Both fail to
   load.
3. **The current approach carries no symbol-conflict risk.** `QnnTFLiteDelegate`
   implements the `TfLiteDelegate` interface itself and has zero undefined
   `TfLite*` symbols, so the only coupling point is the `TfLiteDelegate` struct ABI.
   Native TFLite 2.12.0 / 2.14.0 / 2.15.0 / 2.16.1 all achieved `191/191` full
   delegation in testing, at 0.851–0.869 ms per batch (SM8550 / b20).

`fetch-litert-sdk.sh` and the related CMake branches were deleted and can be
recovered from git history; implementation details are in
`cpp/neuralnet/litertbackend.{h,cpp}`.

## 4. Known pitfalls

**`BYTE_ORDER` undefined (unavoidable).** bionic's `<endian.h>` does not define
`BYTE_ORDER` the way glibc does, and upstream `cpp/core/sha2.cpp:204` hits a direct
`#error`. Both arm64 and x86_64 are little-endian; this is pinned in CMake:

```cmake
if(ANDROID)
  add_compile_definitions(LITTLE_ENDIAN=1234 BYTE_ORDER=1234)
endif()
```

Both macros are required — the comparison expands `LITTLE_ENDIAN`, and defining
only the former makes it evaluate as 0 and the error persists.

**clang reports `unable to make temporary file: Permission denied`.** Under MSYS
bash you must set the Windows-style `TMP`/`TEMP` (`D:\...`); setting `TMPDIR` has no
effect:

```bash
export TMP='D:\DS\tools\tmp' TEMP='D:\DS\tools\tmp'
```

**Do not raise the C++ standard.** Upstream KataGo compiles as C++17; raising it to
C++20 breaks `cpp/core/fileutils.cpp` outright: under C++20
`std::filesystem::u8string()` returns `std::u8string` (`char8_t`) instead of
`std::string`, producing 4 compile errors. (Back when LiteRT was used, its C API
header was plain C and only needed C++17; the backend now uses native TFLite and
still stays on C++17.)

## 5. Verification

```bash
# The artifact must be an aarch64 PIE
file build-android/arm64-v8a/libkatago.so

# Push to device
adb push build-android/arm64-v8a/libkatago.so /data/local/tmp/katago
adb push model.bin.gz /data/local/tmp/katago/
adb shell 'chmod 755 /data/local/tmp/katago; /data/local/tmp/katago gtp'

# Expect the GTP prompt, then:
#   list_commands
#   name
#   version
#   quit
```

On some forks `version` outputs 0 bytes with rc=0 — that is not a failure.