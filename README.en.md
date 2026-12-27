# katago-npu-android

> **Language:** English · [简体中文](README.md)

[![upstream](https://img.shields.io/badge/upstream-KataGo%20v1.19.0-3f6b9f?style=flat-square&labelColor=2d3748)](https://github.com/lightvector/KataGo)
[![license](https://img.shields.io/badge/license-MIT-2f9e44?style=flat-square&labelColor=2d3748)](LICENSE)
[![platform](https://img.shields.io/badge/platform-android%20arm64--v8a-3ddc84?style=flat-square&labelColor=2d3748&logo=android&logoColor=1b1b1b)](docs/building.en.md)
[![ndk](https://img.shields.io/badge/ndk-r27c-3f6b9f?style=flat-square&labelColor=2d3748)](docs/building.en.md)
[![tflite](https://img.shields.io/badge/tflite%20%2F%20qnn-NPU-4c8bf5?style=flat-square&labelColor=2d3748)](cpp/neuralnet/litertbackend.cpp)
[![snpe](https://img.shields.io/badge/snpe%20%2F%20htp-v68%20%E2%80%93%20v81-6b4fbb?style=flat-square&labelColor=2d3748)](cpp/neuralnet/snpebackend.cpp)
[![eigen](https://img.shields.io/badge/eigen-CPU%20fallback-8a8a8a?style=flat-square&labelColor=2d3748)](cpp/neuralnet/hybridbackend.cpp)
[![build](https://img.shields.io/badge/build-C%2B%2B%20%2F%20CMake-f34b7d?style=flat-square&labelColor=2d3748)](docs/building.en.md)
[![katago-android](https://img.shields.io/badge/katago--android-NPU-2f9e44?style=flat-square&labelColor=2d3748)](https://github.com/Fly143/katago-npu-android)

The NPU engine for running KataGo on Android. A single `libkatago.so` reads both
`.tflite` (TFLite / QNN) and `.dlc` (SNPE), falling back to Eigen CPU when no
accelerator file is present. It is invoked by an App as a child process over GTP.

> **This project was completed entirely by AI.** If you find anything incorrect, please open an [Issue](https://github.com/Fly143/katago-npu-android/issues) or a [PR](https://github.com/Fly143/katago-npu-android/pulls).

Built on [KataGo](https://github.com/lightvector/KataGo) **v1.19.0** (MIT). The full
upstream history is preserved and the `upstream` remote can be merged at any time;
the original upstream README is kept at [`docs/upstream/README.md`](docs/upstream/README.md).

## Contents

- [Status](#status)
- [Architecture](#architecture)
- [Source layout](#source-layout)
- [Download quantized weights](#download-quantized-weights)
  - [DLC route (Qualcomm HTP / SNPE)](#dlc-route-qualcomm-htp--snpe)
  - [tflite route](#tflite-route)
- [Download the engine and runtime](#download-the-engine-and-runtime)
  - [Engine (rolling, stable links)](#engine-rolling-stable-links)
  - [Runtime (`runtime.7z`)](#runtime-runtime7z)
- [Quick start](#quick-start)
- [Building](#building)
- [Relationship to upstream](#relationship-to-upstream)
- [Runtime libraries and official sources](#runtime-libraries-and-official-sources)
  - [Build time (covered by this repository's scripts)](#build-time-covered-by-this-repositorys-scripts)
  - [Runtime](#runtime)
  - [What to do when the device is missing one](#what-to-do-when-the-device-is-missing-one)
- [What integrators are responsible for (this repository provides the engine only)](#what-integrators-are-responsible-for-this-repository-provides-the-engine-only)
- [License](#license)
- [Hardware](#hardware)
- [Documentation index](#documentation-index)

## Status

**Working on real hardware.** This repository = a complete upstream v1.19.0 snapshot
plus the LiteRT/QNN, SNPE, and Eigen backends, verified on Xiaomi 13 Pro (SM8550).

| Stage | Content | Status |
| --- | --- | --- |
| 0 | Environment setup (NDK / CMake / Ninja) | Done |
| 1 | CPU build (Eigen) cross-compiled | Done (arm64-v8a) |
| 2 | Native TFLite + QnnTFLiteDelegate (int8 `.tflite`, QNN NPU) | Done, verified on device |
| 3 | SNPE backend (`.dlc`, HTP v73) | Done, verified on device (all 5 outputs present, healthy reuse, zero crashes over repeated runs) |
| 4 | Performance tuning | Done (measured on device) |
| 5 | Model conversion pipeline (b18 tap-split, others full graph, TF3 fp16, `.tflite`) | Working; stub format in the "Stub format" section of [`docs/Quantization.en.md`](docs/Quantization.en.md) |

Completed: toolchain established (NDK r27c + CMake 4.4.5 + Ninja), upstream v1.19.0
compiles for `arm64-v8a`; the native TFLite + QnnTFLiteDelegate path is verified on
real hardware. The HYBRID build (`arm64-v8a`) passes, producing 8.1 MB after
`llvm-strip` (the unstripped `katago` is about 90 MB and exists only for crash
backtracing). All three backends' symbols are present, and `DT_NEEDED` contains only
`libz/libm/libdl/libc` (TFLite and SNPE are both `dlopen`ed at runtime, never
linked). The SNPE backend is verified end-to-end on device (see stage 3 and the
sections below).

## Architecture

```
App ──stdin/stdout──> libkatago.so (separate process, PIE executable)
                        ├── GTP command parsing (upstream cpp/command)
                        ├── MCTS search (upstream cpp/search)
                        └── NNInterface dispatch (nneval.cpp)
                             ├── real weights .bin.gz → Eigen      (NeuralNetEigen)
                             ├── stub + .tflite      → TFLite/QNN   (NeuralNetLiteRT)
                             └── stub + .dlc         → SNPE/HTP     (NeuralNetSNPE)
```

All three backends are compiled into one binary and selected at runtime by the
shape of the model file. The reasoning behind choosing a child process over
in-process JNI is in [`docs/architecture.en.md`](docs/architecture.en.md).

## Source layout

| Path | Description |
| --- | --- |
| `cpp/` | Upstream KataGo sources (unmodified) |
| `cpp/neuralnet/litertbackend.{h,cpp}` | **New**: TFLite + QNN backend, reads `.tflite` (the filename and the `USE_LITERT_BACKEND` macro are legacy naming — it uses native `libtensorflowlite.so`, not LiteRT) |
| `cpp/neuralnet/snpebackend.{h,cpp}` | **New**: SNPE backend, reads `.dlc` |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | **New**: three-backend dispatch layer providing `NeuralNet::` |
| `docs/` | Design and build documentation |
| `docs/upstream/` | Upstream original documentation snapshots |
| `scripts/` | Cross-compilation, model conversion/quantization, calibration collection, and on-device verification scripts (the quantization chain is in the "Script list" of [`docs/Quantization.en.md`](docs/Quantization.en.md)) |

## Download quantized weights

If you don't want to quantize from scratch, download from [release `0.1.0`](https://github.com/Fly143/katago-npu-android/releases/tag/0.1.0).

`.bin.gz` is the stub (metadata) and **must sit in the same directory as the same-named `.dlc` or `.tflite`**; the engine picks the backend by matching name.

### DLC route (Qualcomm HTP / SNPE)

| Model | Stub | Accelerator | Size | Board | Notes |
| --- | --- | --- | --- | --- | --- |
| **b18** | [`kata1-b18c384nbt-s9996604416-d4316597426.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz) | [`kata1-b18c384nbt-s9996604416-d4316597426.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b18c384nbt-s9996604416-d4316597426.dlc) | 55.7 MB | 1–19 | primary model, **tap-split int8** |
| **b28** | [`kata1-b28c512nbt-s13255194368-d5935380940.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b28c512nbt-s13255194368-d5935380940.bin.gz) | [`kata1-b28c512nbt-s13255194368-d5935380940.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b28c512nbt-s13255194368-d5935380940.dlc) | 151.4 MB | 1–19 | stronger, ~2× slower, **tap-split int8** |
| **M2** | [`M2-b28c512nbt-s40190750-d164645490.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/M2-b28c512nbt-s40190750-d164645490.bin.gz) | [`M2-b28c512nbt-s40190750-d164645490.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/M2-b28c512nbt-s40190750-d164645490.dlc) | 152.5 MB | **1–50** | needs the **large-board engine** and `gtpForceMaxNNSize = true` |
| **humanv0** | [`b18c384nbt-humanv0.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/b18c384nbt-humanv0.bin.gz) | [`b18c384nbt-humanv0.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/b18c384nbt-humanv0.dlc) | 56.5 MB | 1–19 | human-profile weights; needs `humanSLProfile` |
| **kata9x9** | [`kata9x9-b18c384nbt-s6603587840-d252232394.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata9x9-b18c384nbt-s6603587840-d252232394.bin.gz) | [`kata9x9-b18c384nbt-s6603587840-d252232394.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata9x9-b18c384nbt-s6603587840-d252232394.dlc) | 55.7 MB | 1–19 | 9×9 only, built for 19×19 |
| **TF3 b10c512** | [`kata1-tf3-b10c512-s3203M-d5937M.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b10c512-s3203M-d5937M.bin.gz) | [`kata1-tf3-b10c512-s3203M-d5937M.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b10c512-s3203M-d5937M.dlc) | 80.6 MB | 1–19 | fp16, transformer, fast |
| **TF3 b11c768** | [`kata1-tf3-b11c768-s12652M-d6659M.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b11c768-s12652M-d6659M.bin.gz) | [`kata1-tf3-b11c768-s12652M-d6659M.dlc`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-tf3-b11c768-s12652M-d6659M.dlc) | 179.0 MB | 1–19 | fp16, transformer, stronger |

**About tap-split**: b18 / b28 / M2 / humanv0 / kata9x9 are all tap-split — the `.dlc` runs
only the trunk and emits three tap feature maps; the five heads (policy / pass / value / score /
ownership) are computed in float on the CPU. This exists because `outputScaleMultiplier` applies to
*every* in-graph output, so in a full graph policy and value cannot both be scaled correctly. Each
model's `.bin.gz` carries its matching tap stub (336 KB – 836 KB) plus the `POST_PROCESS` /
`SNPE_OUTPUT_LAYERS` markers it needs — download it together with the `.dlc` and keep the two in
the same directory.

### tflite route

| Model | Stub | Accelerator | Size |
| --- | --- | --- | --- |
| **b10** | [`kata1-b10c128-s1141046784-d204142634.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b10c128-s1141046784-d204142634.bin.gz) | [`kata1-b10c128-s1141046784-d204142634.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b10c128-s1141046784-d204142634.tflite) | 3.0 MB |
| **b15** | [`kata1-b15c192-s1672170752-d466197061.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b15c192-s1672170752-d466197061.bin.gz) | [`kata1-b15c192-s1672170752-d466197061.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b15c192-s1672170752-d466197061.tflite) | 9.7 MB |
| **b20** | [`kata1-b20c256x2-s5303129600-d1228401921.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b20c256x2-s5303129600-d1228401921.bin.gz) | [`kata1-b20c256x2-s5303129600-d1228401921.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b20c256x2-s5303129600-d1228401921.tflite) | 22.7 MB |
| **b40** | [`kata1-b40c256-s12860905472-d3197353276.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b40c256-s12860905472-d3197353276.bin.gz) | [`kata1-b40c256-s12860905472-d3197353276.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b40c256-s12860905472-d3197353276.tflite) | 45.1 MB |
| **b60** | [`kata1-b60c320-s8974867712-d3726032357.bin.gz`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b60c320-s8974867712-d3726032357.bin.gz) | [`kata1-b60c320-s8974867712-d3726032357.tflite`](https://github.com/Fly143/katago-npu-android/releases/download/0.1.0/kata1-b60c320-s8974867712-d3726032357.tflite) | 104.6 MB |

> The DLC route needs SNPE 2.51 (the 27 MB `libSNPE.so`); 2.39 reports `SNPE: DlContainer_OpenBuffer -> FAIL`.
> The whole package is under "Download the engine and runtime" below.

## Download the engine and runtime

Besides the weights you also need the **engine binary** (`libkatago*.so`) and the **runtime**
(SNPE / QNN). They are downloaded separately so upgrades do not affect each other.

### Engine (rolling, stable links)

The latest engine lives at [`release engine-latest`](https://github.com/Fly143/katago-npu-android/releases/tag/engine-latest).
The tag never changes — its contents are overwritten by each new engine build — so both links
below stay valid forever:

| File | Size | Purpose |
| --- | --- | --- |
| [`libkatago.so`](https://github.com/Fly143/katago-npu-android/releases/download/engine-latest/libkatago.so) | 8.5 MB | **standard-board engine**, `Board::MAX_LEN = 19`, boards up to 19×19 |
| [`libkatago_large_boards.so`](https://github.com/Fly143/katago-npu-android/releases/download/engine-latest/libkatago_large_boards.so) | 8.1 MB | **large-board engine**, `Board::MAX_LEN = 50`, boards 20–50×50 (required by M2) |

The split is decided by the compile-time constant `Board::MAX_LEN` and cannot be switched at
runtime. The large-board build also runs 19×19 boards, just with slightly more memory and less speed.

> **Shipping a new engine only means re-uploading those two `.so` files** — no README edit, no
> change to the weights release:
>
> ```bash
> # standard boards
> gh release upload engine-latest build-android/arm64-v8a/libkatago.so --clobber
>
> # large boards: the build output is also called libkatago.so, copy+rename first
> cp build-android-big/arm64-v8a/libkatago.so libkatago_large_boards.so
> gh release upload engine-latest libkatago_large_boards.so --clobber
> rm libkatago_large_boards.so
> ```
>
> Builds **with debug symbols** (`katago`, `katago_large_boards`, ~90 MB each, used with
> `llvm-addr2line -e katago <address>` to resolve crash lines) are only published in
> **versioned** releases, e.g. [`0.2.1`](https://github.com/Fly143/katago-npu-android/releases/tag/0.2.1).

### Runtime (`runtime.7z`)

[`runtime.7z`](https://github.com/Fly143/katago-npu-android/releases/download/0.2.1/runtime.7z) (124 MB)
is the SNPE / QNN runtime plus the Hexagon skel libraries, `dlopen`-ed by the engine at run time.
It almost never changes, so it is kept on a versioned release instead of the rolling tag:

```
runtime/
├── lib/arm64-v8a/    52 native libraries (libkatago.so variants + SNPE/QNN runtime)
└── hexagon/
    ├── v68  SM8350 / SA8295 / QCM6490      ├── v75  SM8650
    ├── v69  SM8450 / SM8475                ├── v79  SM8750
    ├── v73  SM8550 (validated here)        ├── v81  SM8850
    └── v85
```

The Hexagon skel trees are split by SoC version; the engine looks them up through
`ADSP_LIBRARY_PATH`. Installing the one that matches your device is enough — copy that
directory's contents next to the engine as `hexagon/`.

Find out which HTP version your device needs:

```bash
adb shell getprop ro.soc.model      # e.g. SM8550
adb shell ls /vendor/lib64/libQnnHtpV*.so
```

## Quick start

```bash
# 1. Build the engine (needs NDK r27c + Eigen 3.4.0)
export NDK=<NDK root>
export EIGEN3_INCLUDE_DIRS=<Eigen root>
scripts/build-android.sh

# 2. Quantize weights (needs QAIRT 2.51)
export QAIRT_SDK=<QAIRT root>
export KATAGO_PY=$(which python3)
export KATAGO_TMP=$PWD/work
python scripts/build_full18.py full18 gpsum

# 3. Deploy to device
adb push <MODEL_NAME>.dlc <MODEL_NAME>.bin.gz /data/local/tmp/
```

Detailed steps are in [`docs/building.en.md`](docs/building.en.md) and
[`docs/Quantization.en.md`](docs/Quantization.en.md).

## Building

Requires Android NDK r27c, CMake 3.18.2+ (4.4.5 tested), Ninja, and Eigen 3.4.0.
See [`docs/building.en.md`](docs/building.en.md) for details.

```bash
# CPU only, validate the toolchain first
BACKEND=EIGEN scripts/build-android.sh

# Full backends
scripts/build-android.sh
```

Output: `build-android/arm64-v8a/libkatago.so`.

At build time only NDK + CMake + Ninja + Eigen are needed — no LiteRT/TFLite SDK.
The TFLite and QNN runtime libraries are `dlopen`ed at runtime and do not
participate in compilation.

## Relationship to upstream

- Upstream: [`lightvector/KataGo`](https://github.com/lightvector/KataGo), MIT
- Baseline: `v1.19.0` = `c246917335c8537714dcbf5b07a833d1a4552c4f`
- Policy: change upstream code as little as possible. Changes are confined to new
  files plus the `HYBRID` branch in `cpp/CMakeLists.txt`, keeping merge conflicts
  small.
- Modified upstream files: `cpp/CMakeLists.txt` (added the `HYBRID` backend branch)
  and `README.md` (this file). Everything else is new.

## Runtime libraries and official sources

Build time and runtime are two different classes of dependency; treat them
separately.

### Build time (covered by this repository's scripts)

| Component | Purpose | License | Source |
| --- | --- | --- | --- |
| Android NDK r27c | Cross-compilation | Proprietary | [Download](https://developer.android.com/ndk/downloads)<br>direct: `https://dl.google.com/android/repository/android-ndk-r27c-windows.zip` |
| Eigen 3.4.0 | Pure CPU backend (linear algebra library) | MPL2 | [Download](https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz) |

> **Eigen is not an inference engine** — it is a C++ linear algebra template library
> (matrix/vector operations). KataGo's `USE_BACKEND=EIGEN` uses it to perform matrix
> multiplication on CPU to run network inference; it is the fallback path when no
> accelerator file is present. It is far slower than an NPU, but has zero external
> runtime dependencies and is header-only (headers only, nothing to compile or link).
> Detailed installation steps are in [`docs/building.en.md`](docs/building.en.md) §1.

The TFLite and QNN runtime libraries are **not introduced at build time** — the
backends load them at runtime via `dlopen`, and CMake has no `LITERT_SDK_DIR` or any
TFLite/LiteRT header dependency.

> **The LiteRT backend has been removed.** Only one TFLite runtime can be loaded per
> process; `libLiteRt.so` is linked in via `DT_NEEDED` and carries 207 global
> `TfLite*` symbols, so `dlopen`ing the native `libtensorflowlite.so` alongside it
> causes symbol conflicts and crashes. bionic does not support `RTLD_DEEPBIND`, so
> isolation is impossible; hence the switch to native TensorFlow Lite. Full
> reasoning in [`docs/building.en.md`](docs/building.en.md) §3.

### Runtime

Runtime libraries fall into two classes: **Qualcomm proprietary** (usually
preinstalled on devices) and **Google / open source** (must be obtained and
deployed yourself).

**Qualcomm proprietary libraries — usually preinstalled, nothing extra to download.**
The engine picks the matching Stub for the SoC at runtime:

| Library | Role | Location on device |
| --- | --- | --- |
| `libQnnHtp.so` | QNN HTP entry point; loads the matching Stub by environment at runtime | `/vendor/lib64/` |
| `libQnnHtpV<NN>Stub.so` | HTP proxy library for that SoC (CPU side) | `/vendor/lib64/` |
| `libQnnHtpV<NN>Skel.so` | Skeleton library executed on Hexagon | `/vendor/lib/rfsa/adsp/` |
| `libQnnHtpPrepare.so` | Graph preparation; skippable if a valid cache exists | `/vendor/lib64/` |
| `libSNPE.so` / `libSnpeHtpV<NN>Stub.so` / `libSnpeHtpV<NN>Skel.so` | SNPE backend (`.dlc`) | `/vendor/lib64/`, `/vendor/lib/rfsa/adsp/` |

**Open-source libraries — required by the TFLite backend, not preinstalled, must be
deployed yourself.** Put them in the engine's directory or a `lib/` subdirectory:

| Library | Role | License | Where to get it |
| --- | --- | --- | --- |
| `libtensorflowlite.so` | TFLite runtime; `litertbackend.cpp` uses it to build the interpreter | Apache-2.0 | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases), from the matching AAR's `jni/arm64-v8a/` |
| `libQnnTFLiteDelegate.so` | QNN's TFLite delegate; attaches to the interpreter to run on NPU | Qualcomm proprietary (shipped with QAIRT) | [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt), same SDK as the QNN HTP libraries |

First check which HTP version your device needs:

```bash
adb shell getprop ro.soc.model      # e.g. SM8550
adb shell ls /vendor/lib64/libQnnHtpV*.so
```

HTP version to SoC mapping (sources: Qualcomm QAIRT documentation,
pytorch/executorch `qc_schema.py`):

| HTP | Representative SoCs |
| --- | --- |
| v68 | SM8350 (Snapdragon 888), SA8295, QCM6490, SC7280X / SC8280X |
| v69 | SM8450 (8 Gen 1), SM8475 (8+ Gen 1), SM7450 |
| **v73** | **SM8550 (8 Gen 2)**, SM8635, SC8380XP (X Elite), SA8255, QCS9100 |
| v75 | SM8650 (8 Gen 3), SA8620, SA7255 |
| v79 | SM8750 (8 Elite) |
| v81 | SM8850 (8 Elite Gen 5), SA8797, SC8480XP (X2 Elite) |

On-device verification for this repository was completed on **SM8550 / HTP v73**.

### What to do when the device is missing one

| What you need | Official page |
| --- | --- |
| QNN runtime (`libQnnHtp*.so`, Skel) | [Qualcomm AI Runtime SDK (QAIRT)](https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt) |
| `libQnnTFLiteDelegate.so` (QNN TFLite delegate) | Same — inside the QAIRT SDK |
| SNPE runtime (`libSNPE.so`, `libSnpeHtp*.so`) | [Qualcomm Neural Processing SDK](https://www.qualcomm.com/developer/software/neural-processing-sdk-for-ai) (now merged into QAIRT) |
| `libtensorflowlite.so` (TFLite runtime) | [TensorFlow Lite Android SDK](https://github.com/tensorflow/tensorflow/releases), from the AAR's `jni/arm64-v8a/` |
| Installation and directory layout | [QAIRT installation guide](https://docs.qualcomm.com/doc/80-70033-15B/topic/qairt-install.html) |

Note: QAIRT has merged SNPE and QNN into a single SDK (no separate SNPE package is
released any more). QAIRT provides a **native Windows build**
(`bin/x86_64-windows-msvc/`); this project's quantization pipeline runs entirely on
Windows and needs no Linux VM.

## What integrators are responsible for (this repository provides the engine only)

This repository is an **engine**, not an App. The following are the **host App's
responsibilities**; only the contract is recorded here, not implemented — swap in a
different App host and all of these change:

| Item | Responsible | Notes |
| --- | --- | --- |
| Where to put `.dlc`/`.tflite`/`.bin.gz` | Host App | The engine accepts one model path; same-named siblings (`.dlc`/`.tflite`) decide which accelerator backend is used |
| DSP skel and FastRPC libraries | Host App | The engine tries to preload `libcdsprpc.so` and derive the hexagon directory, but does **not** distribute these libraries |
| `ADSP_LIBRARY_PATH` | Host App (recommended) or engine self-derivation | The engine derives `<model dir>/hexagon` and `/data/data/<pkg>/files/app/hexagon`; explicit host setting is more reliable |
| File ownership / SELinux labels in private directories | Host App | Files created by the App process are automatically correct; files pushed by root/adb need owner + `chcon` set by hand (including the App's MLS categories, which `restorecon` cannot repair) |
| GTP configuration such as `gtpForceMaxNNSize` | Host App | The engine does not write config files |
| First-load HTP compilation time (1–2 minutes) | Host App | The first `online prepare` for a large transformer is slow; the App's timeout/progress UI must allow for it |
| Consuming the engine's stdout/stderr | Host App | **Must be read continuously**: a full pipe buffer (Linux default 64 KB) blocks the engine in `pipe_write` and deadlocks. The engine already lowers its default log level to ERROR, but the host must not attach stderr to an unread pipe |

**Corresponding guarantees on the engine side** (implemented): the model path
determines the backend; input layout is derived from the dlc's own dims; outputs are
identified by tensor name rather than binding order; `ADSP_LIBRARY_PATH` is set once
before and once after FastRPC initialization; `libcdsprpc.so` is preloaded by name or
absolute path; log volume is kept within what a pipe can absorb.

## License

Upstream KataGo is MIT (Copyright 2025 David J Wu); see [`LICENSE`](LICENSE) and
[`CONTRIBUTORS`](CONTRIBUTORS). New code in this repository is also MIT.

TFLite (`libtensorflowlite.so`) is Apache-2.0, `dlopen`ed at runtime, and not
distributed by this repository. Qualcomm runtime libraries (`libSNPE.so`,
`libQnn*.so`, `libhta_*`, Skel) are proprietary and **must not be redistributed**
with this repository or its build artifacts; sources and acquisition are in the
previous section.

## Hardware

| Backend | Runtime | Target devices |
| --- | --- | --- |
| TFLite + QNN | Qualcomm AI Runtime (QNN HTP) | Snapdragon 8 series (8 Elite is a listed target) |
| SNPE | SNPE 2.x + HTP v73 Skel | SM8550 / HTP v73 |
| Eigen | None (pure CPU) | All |

---

## Documentation index

**This repository's documentation** (split by topic):

| Document | Content |
| --- | --- |
| `README.en.md` (this file) · [简体中文](README.md) | Project status, architecture, building, upstream relationship, runtime library sources, integration, license |
| [`docs/Quantization.en.md`](docs/Quantization.en.md) · [简体中文](docs/Quantization.md) | **Quantizing weights**: prerequisites from zero, int8/fp16 routes, real-position calibration, **direct TF conversion (highest precision)**, conversion and quantization toolchain, **stub format** (18-field metadata vs full-model sidecar), `.dlc`/`.tflite` outputs, precision and speed measurements |
| [`docs/Pitfalls.en.md`](docs/Pitfalls.en.md) · [简体中文](docs/Pitfalls.md) | **Pitfalls and lessons**: deployment traps, testing-methodology misconceptions, quantization traps (the mask multiply must not be deleted, output layer names, input order, cache invalidation, the five direct-TF-conversion traps, etc.), directions measured to have no benefit |
| [`docs/architecture.en.md`](docs/architecture.en.md) · [简体中文](docs/architecture.md) | Process/backend architecture of the engine and the App under test |
| [`docs/building.en.md`](docs/building.en.md) · [简体中文](docs/building.md) | **This repository's build guide** (Windows host + NDK cross-compilation, from toolchain installation to artifact verification) |
| [`docs/NetworkArchitectures.md`](docs/NetworkArchitectures.md) | The b* network architectures |
| [`docs/ONNX_Model_Files.md`](docs/ONNX_Model_Files.md) | ONNX model file contract |
| [`docs/Analysis_Engine.md`](docs/Analysis_Engine.md) | The analysis engine |
| [`docs/GTP_Extensions.md`](docs/GTP_Extensions.md) | GTP extension commands |
| [`calib/conv-19x19-60/README.en.md`](calib/conv-19x19-60/README.en.md) · [简体中文](calib/conv-19x19-60/README.md) | The 19×19 real-position calibration set (60 positions): collection and use |

**Upstream documentation** (kept verbatim, not maintained by this repository):

| Document | Description |
| --- | --- |
| [`Compiling.md`](Compiling.md) | Upstream build instructions (English, v1.19.0). **Use [`docs/building.en.md`](docs/building.en.md) above for building this repository** |
| [`SelfplayTraining.md`](SelfplayTraining.md) | Upstream self-play training workflow |
| [`TrainingHistory.md`](TrainingHistory.md) | Upstream training history and checkpoint notes |
| [`docs/releasepackaging/README.txt`](docs/releasepackaging/README.txt) | Upstream release packaging notes (including checkpoints per version and human SL network sources) |
| [`docs/upstream/README.md`](docs/upstream/README.md) | Upstream README snapshot |
| [`docs/upstream/Compiling.md`](docs/upstream/Compiling.md) | Upstream build instructions snapshot |