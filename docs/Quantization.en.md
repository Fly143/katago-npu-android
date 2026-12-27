# Quantizing weights: routes, methods, toolchain, and measurements

> **Language:** English · [简体中文](Quantization.md)

This document covers quantization routes for int8/fp16 models, calibration data, the
conversion and quantization toolchain, `.dlc`/`.tflite` outputs, and precision and
speed measurements.

---

## Contents

- [Summary at a glance](#summary-at-a-glance)
- [0. From zero: prerequisites](#0-from-zero-prerequisites)
  - [0.1 Toolchain](#01-toolchain)
    - [0.1.1 Toolchain installation (an automation script exists)](#011-toolchain-installation-an-automation-script-exists)
    - [0.1.2 Create two Python environments (required for the DLC route)](#012-create-two-python-environments-required-for-the-dlc-route)
    - [0.1.3 The desktop KataGo engine (for `dumponnx`)](#013-the-desktop-katago-engine-for-dumponnx)
    - [0.1.4 The three dependencies of a self-built engine (install first)](#014-the-three-dependencies-of-a-self-built-engine-install-first)
  - [0.2 The correct definition of end-to-end accuracy (device side)](#02-the-correct-definition-of-end-to-end-accuracy-device-side)
  - [0.3 Source models](#03-source-models)
  - [0.4 Directory structure](#04-directory-structure)
  - [0.5 Environment variables](#05-environment-variables)
  - [0.6 Which of the three quantization routes to choose](#06-which-of-the-three-quantization-routes-to-choose)
  - [0.7 End-to-end verification record](#07-end-to-end-verification-record)
- [1. Quantization routes](#1-quantization-routes)
  - [1.1 Why int8](#11-why-int8)
  - [1.2 Calibrate with real positions](#12-calibrate-with-real-positions)
  - [1.3 Full pipeline](#13-full-pipeline)
- [2. DLC: tap-split int8](#2-dlc-tap-split-int8)
  - [2.1 The cut point decides whether pure int8 is possible](#21-the-cut-point-decides-whether-pure-int8-is-possible)
  - [2.2 Semantics of the three taps](#22-semantics-of-the-three-taps)
  - [2.3 The graph-rewrite chain (6 steps)](#23-the-graph-rewrite-chain-6-steps)
  - [2.4 Quantization recipe](#24-quantization-recipe)
  - [2.5 Calibration data](#25-calibration-data)
  - [2.6 The CPU head and tail](#26-the-cpu-head-and-tail)
  - [2.7 Verification metrics (three, all required)](#27-verification-metrics-three-all-required)
  - [2.8 Reproduction commands](#28-reproduction-commands)
  - [2.9 Environment variables](#29-environment-variables)
  - [2.10 The HTP offline cache (the easiest step to miss, with the most hidden consequences)](#210-the-htp-offline-cache-the-easiest-step-to-miss-with-the-most-hidden-consequences)
  - [2.11 Script list](#211-script-list)
  - [2.12 tap-split + 16-bit measurements](#212-tap-split--16-bit-measurements-2026-12-26-sm8550)
  - [2.13 The `dlc.cache` trap](#213-the-dlccache-trap-why-i-changed-it-but-nothing-happened)
- [3. DLC: full graph (head inside the graph)](#3-dlc-full-graph-head-inside-the-graph)
  - [3.1 Why switching from tap-split to the full graph (overturned)](#31-why-switching-from-tap-split-to-the-full-graph-overturned-see-212)
  - [3.2 Structure](#32-structure)
  - [3.3 Build method](#33-build-method)
  - [3.4 Measurements](#34-measurements)
  - [3.5 Adapting to other sizes (b28 measured)](#35-adapting-to-other-sizes-b28-measured)
  - [3.6 Full pipeline (works for b18 / b28)](#36-full-pipeline-works-for-b18--b28)
  - [3.7 Device-side acceptance (required)](#37-device-side-acceptance-required)
- [4. Direct TF conversion (the highest-precision route)](#4-direct-tf-conversion-the-highest-precision-route)
  - [4.1 Why it is needed](#41-why-it-is-needed)
  - [4.2 Pipeline](#42-pipeline)
  - [4.3 The five problems `onnx_to_tf_pb.py` solves](#43-the-five-problems-onnx_to_tf_pbpy-solves)
  - [4.4 Output node naming](#44-output-node-naming)
  - [4.5 Environment requirements](#45-environment-requirements)
- [5. tflite artifacts](#5-tflite-artifacts)
  - [5.1 One-shot build (the only entry point)](#51-one-shot-build-the-only-entry-point)
  - [5.2 Reproducibility verification](#52-reproducibility-verification)
  - [5.3 The stub (.bin.gz)](#53-the-stub-bingz)
  - [5.4 Precision measurements](#54-precision-measurements)
  - [5.5 b20 precision-gap distribution (60 positions)](#55-b20-precision-gap-distribution-60-positions)
- [6. The mask multiply: the key to both precision and speed](#6-the-mask-multiply-the-key-to-both-precision-and-speed)
  - [6.1 Three variants, three results](#61-three-variants-three-results)
  - [6.2 Why deleting the mask multiply destroys precision](#62-why-deleting-the-mask-multiply-destroys-precision)
  - [6.3 Why a per-tensor constant multiply gets both](#63-why-a-per-tensor-constant-multiply-gets-both)
  - [6.4 The InputMask input is still needed](#64-the-inputmask-input-is-still-needed)
- [7. Mixed precision: precision/speed continuously adjustable](#7-mixed-precision-precisionspeed-continuously-adjustable)
  - [7.1 Three settings (choose by use case)](#71-three-settings-choose-by-use-case)
- [8. gpsum16 (the settled approach)](#8-gpsum16-the-settled-approach)
  - [8.1 Principle](#81-principle)
  - [8.2 Steps](#82-steps)
  - [8.3 Artifacts and metrics (60-position independent validation set, seed 99)](#83-artifacts-and-metrics-60-position-independent-validation-set-seed-99)
- [9. Quantizing from scratch (b28 as the example; b18 is the same)](#9-quantizing-from-scratch-b28-as-the-example-b18-is-the-same)
  - [9.1 Full chain (raw weights → deployable dlc)](#91-full-chain-raw-weights--deployable-dlc)
  - [9.2 One-shot script](#92-one-shot-script)
  - [9.3 Reproducibility verification](#93-reproducibility-verification)
  - [9.4 Three easy-to-hit points](#94-three-easy-to-hit-points)
  - [9.5 Shortcut when you already have ONNX](#95-shortcut-when-you-already-have-onnx)
  - [9.6 Precision metrics (single position vs float ONNX, HTP)](#96-precision-metrics-single-position-vs-float-onnx-htp)
  - [9.7 The empty-board truncation problem](#97-the-empty-board-truncation-problem)
  - [9.8 Stub format](#98-stub-format)
- [10. TF3 (transformer) uses fp16, not int8](#10-tf3-transformer-uses-fp16-not-int8)
  - [10.1 Full chain](#101-full-chain)
  - [10.2 Reproducibility verification](#102-reproducibility-verification)
  - [10.3 Stub format (TF3-specific)](#103-stub-format-tf3-specific)
  - [10.4 Measurements (SM8550 / HTP, -v 60 -t 2)](#104-measurements-sm8550--htp--v-60--t-2)
  - [10.5 What not to do](#105-what-not-to-do)
- [11. Other models: M2 / humanv0 / kata9x9](#11-other-models-m2--humanv0--kata9x9)
  - [11.1 M2 (b28c512nbt, 50×50 version)](#111-m2-b28c512nbt-5050-version)
  - [11.2 humanv0 (b18c384nbt-humanv0, human-profile weights)](#112-humanv0-b18c384nbt-humanv0-human-profile-weights)
    - [humanSLProfile is required](#humanslprofile-is-required)
    - [Engine side](#engine-side)
    - [Build](#build)
  - [11.3 kata9x9 (9×9 small board)](#113-kata9x9-99-small-board)
  - [11.4 Calibration data](#114-calibration-data)
  - [11.5 A 50-board (M2) model must be calibrated on real 50-board positions](#115-a-50-board-m2-model-must-be-calibrated-on-real-50-board-positions)
  - [11.6 Artifacts for the three models](#116-artifacts-for-the-three-models)
  - [11.7 Engine selection](#117-engine-selection)
- [12. Three applicability boundaries of quantized models](#12-three-applicability-boundaries-of-quantized-models)
  - [12.1 Small boards: not quantization's fault, one missing config item](#121-small-boards-not-quantizations-fault-one-missing-config-item)
  - [12.2 Very large boards: the current build has a compile-time limit of 19](#122-very-large-boards-the-current-build-has-a-compile-time-limit-of-19)
  - [12.3 komi: not quantized separately under the tap-split approach](#123-komi-not-quantized-separately-under-the-tap-split-approach)
- [13. Directions verified to have no benefit (do not retry)](#13-directions-verified-to-have-no-benefit-do-not-retry)
- [14. Deployment](#14-deployment)
  - [14.1 Known limitations](#141-known-limitations)

## Summary at a glance

> ⚠️ **This table cannot currently be cited as "end-to-end accuracy".** All meanCorr
> values here come from PC-side ORT comparison and are **not device-measured**. The
> true end-to-end definition is in §0.2. The table is kept only as historical
> conversion-quality reference; measure new data on device per §0.2.

| Variant | Artifact | Precision (meanCorr, PC side) | Speed (nnEval/s) |
| --- | --- | --- | --- |
| tflite b10 | `.tflite` + `.bin.gz` | 0.9641 | — |
| tflite b15 | `.tflite` + `.bin.gz` | **0.9765** | — |
| tflite b20 | `.tflite` + `.bin.gz` | 0.9518 | 907 |
| tflite b40 | `.tflite` + `.bin.gz` | 0.9144 | — |
| tflite b60 | `.tflite` + `.bin.gz` | 0.8835 | — |
| **DLC b18 (full graph)** | `.dlc` + `.bin.gz` | matches float | **356.74** |
| **DLC b28 (full graph)** | `.dlc` + `.bin.gz` | 0.9076 | **180.60** |
| **DLC b18 (direct TF)** | `.dlc` + `.bin.gz` | **1.0000** | **405.10** |

**Direct TF conversion is the highest-precision route** (see §4), 0.18 above the
ONNX intermediate route.

## 0. From zero: prerequisites

Quantizing one weight set requires four prerequisites; missing any one makes it
impossible.

### 0.1 Toolchain

#### 0.1.1 Toolchain installation (an automation script exists)

```bash
# One-shot download of QAIRT + install of the Python quantizer (2.47.0 by default, version overridable)
scripts/fetch-quant-tools.sh all

# Download only QAIRT 2.51.0.260929
scripts/fetch-quant-tools.sh qairt 2.51.0.260929

# Install only the Python quantizer
scripts/fetch-quant-tools.sh quantizer
```

**Manual installation**:

| Component | Version | Download |
| --- | --- | --- |
| **QAIRT SDK** | 2.51.0.260929 | <https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt><br>or direct link: `https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/` |
| **Python** | 3.10.x | <https://www.python.org/downloads/release/python-31011/> |
| **TensorFlow** | 2.16.1 | `pip install tensorflow-cpu==2.16.1`<br>(on Windows the actual package is `tensorflow-intel`, about 476 MB) |
| **onnx2tf** | latest | `pip install onnx2tf` |
| **KataGo engine** | upstream release | <https://github.com/lightvector/KataGo/releases> |

**Python environment requirements** (important):

| Purpose | Python version | Reason |
| --- | --- | --- |
| Running quantization scripts (`build_*.py`) | 3.10 or 3.12 | QAIRT's `libPyIrGraph310/312.pyd` only support these two |
| Running `onnx2tf` | any (3.10+) | Use a separate venv to avoid dependency conflicts |

#### 0.1.2 Create two Python environments (required for the DLC route)

`fetch-quant-tools.sh` only creates `venv-quant` (for the tflite route).
**The DLC route also needs venv310 and venv312**; they do not install `qti` (that
lives in the QAIRT SDK and is referenced via `PYTHONPATH`), only `onnx`:

```bash
# venv310 — runs snpe-onnx-to-dlc (ONNX → dlc conversion)
python3.10 -m venv ../venv310
../venv310/Scripts/python.exe -m pip install --upgrade pip
../venv310/Scripts/python.exe -m pip install onnx

# venv312 — runs qairt-quantizer and snpe-dlc-info
python3.12 -m venv ../venv312
../venv312/Scripts/python.exe -m pip install --upgrade pip
../venv312/Scripts/python.exe -m pip install onnx
```

The `qti` / `snpe` packages are **not installed with pip** — they live under
`<QAIRT_SDK>/lib/python/`, and the scripts add that to `sys.path` automatically
(`scripts/conv_wrap.py` does this).

Verification:

```bash
# The conversion tool can import qti
QAIRT_SDK=<sdk> ../venv310/Scripts/python.exe -c "
import sys, os
sys.path.insert(0, os.path.join(os.environ['QAIRT_SDK'], 'lib', 'python'))
import qti; print('qti OK')"

# The quantizer runs
QAIRT_SDK=<sdk> ../venv312/Scripts/python.exe \
  "$QAIRT_SDK/bin/x86_64-windows-msvc/qairt-quantizer" --help
```

> Why not one venv: QAIRT's `libPyIrGraph310.pyd` / `libPyIrGraph312.pyd` are
> **compiled per Python version**, and a 3.10 interpreter cannot load a 312 pyd.
> So conversion (310) and quantization (312) must be separated. Mixing them
> produces `ImportError: DLL load failed` in testing.

**QAIRT supports Windows** (`bin/x86_64-windows-msvc/`); this project's entire
quantization pipeline runs on Windows and needs no Linux VM.

#### 0.1.3 The desktop KataGo engine (for `dumponnx`)

Quantization needs to run `katago dumponnx` locally to export `.bin.gz` to ONNX.
This requires the **desktop** engine. **Two routes; choose by model**:

**Route A: convnet (b18 / b28 / b20 / b40 / b60) — use the upstream release**

<https://github.com/lightvector/KataGo/releases>

**You must download the build with the ONNX backend** (`dumponnx` exists only in
ONNX/TensorRT builds):

| Platform | Download (v1.19.0 tested) | Notes |
| --- | --- | --- |
| Windows | `katago-v1.19.0-onnx-openvino2026.2.1-windows-x64.zip` | 86.9 MB, contains `katago.exe` + OpenVINO DLLs |
| Linux | `katago-v1.19.0-onnx-openvino2026.2.1-linux-x64.zip` | Contains `katago` + `libopenvino.so` |

> The naming rule is `katago-v<version>-onnx-<backend><date>-<platform>-x64.zip`.
> Older docs write `katago-windows-x64-*.zip`, which is an earlier naming scheme and
> now returns **404**. If unsure, look at the actual file names under
> `expanded_assets/<tag>` on the release page.

The pure CPU build (`Eigen`) has no `dumponnx` subcommand and reports
`unrecognized command: dumponnx`. Make sure the file name contains `onnx`.

**Route B: transformer (TF3) — must be built yourself**

The upstream release does **not** include the RoPE split-half fix
(`onnxmodelbuilder.cpp`, 2026-12-17). Exporting TF3 with the upstream exe yields
the swap-Gather variant:

| exe | ONNX structure | fp16 speed |
| --- | --- | --- |
| Upstream release / old build | Conv 13 / Gather 66 / Split 0 | **6.15** |
| Self-built (with the fix) | Conv 79 / Gather 0 / Split 33 | **32.40** |

Build:

```bash
cd <repo>
build-win.bat          # produces build-win/katago.exe + zlib.dll
```

#### 0.1.4 The three dependencies of a self-built engine (install first)

`build-win.bat` self-checks and errors when something is missing, but **it does not
install on your behalf**.

**The easiest way: run the dependency script**

```bash
bash scripts/setup-native-deps.sh          # installs to <repo>/../tools
bash scripts/setup-native-deps.sh --check  # only checks the current state
```

It will:

| Dependency | Script behaviour |
| --- | --- |
| **Eigen 3.4.0** | Downloads and extracts to `<DEST>/eigen-3.4.0` automatically (2.7 MB measured, a few seconds) |
| **zlib** | Finds an existing location automatically (`<DEST>/zlib`, `C:\Program Files (x86)\zlib`, `%VCPKG_ROOT%`); downloads and builds only if none exist |
| **protobuf** | **Not installed automatically** — compiling takes 15-25 minutes, so the script gives three explicit A/B/C instructions |

Measured output:

```
==> Eigen 3.4.0  ->  /d/DS/tools/eigen-3.4.0
  OK   eigen-3.4.0.tar.gz  2705005 bytes
  OK   Eigen/Core in place
==> zlib  ->  /c/Program Files (x86)/zlib
  OK   zlib.h in place
==> protobuf 3.21.12  ->  /d/DS/tools/protobuf/install
  OK   already present
```

**What to do about protobuf** (the script prints the same):

| Method | How |
| --- | --- |
| **A. vcpkg** (recommended, if already present) | `vcpkg install protobuf:x64-windows`<br>then `set PROTOBUF_ROOT=%VCPKG_ROOT%\installed\x64-windows` |
| **B. Build from source** | See the commands below; about 20 minutes |
| **C. Borrow an existing one** | Copy the whole `<repo>/../tools/protobuf/install` directory from any machine that has a working `build-win` |

Full commands for method B:

```bash
curl -L -o pb.tar.gz \
  https://github.com/protocolbuffers/protobuf/releases/download/v3.21.12/protobuf-cpp-3.21.12.tar.gz
tar -xzf pb.tar.gz
cmake -S protobuf-3.21.12/cmake -B pb-build \
      -DCMAKE_INSTALL_PREFIX="<repo>/../tools/protobuf/install" \
      -Dprotobuf_BUILD_TESTS=OFF
cmake --build pb-build --target install -j 8
```

Three ways to specify the location (choose one):

```bash
# A. Put them in the default locations (the script uses these automatically)
<repo>/../tools/eigen-3.4.0/Eigen/...
<repo>/../tools/protobuf/install/{include,lib}/...
<repo>/../tools/zlib/{include,lib,bin}/...   or  C:\Program Files (x86)\zlib

# B. Point elsewhere with environment variables
set EIGEN3_INCLUDE_DIRS=D:\deps\eigen-3.4.0
set PROTOBUF_ROOT=D:\deps\protobuf\install
set ZLIB_ROOT=D:\deps\zlib

# C. vcpkg users
set PROTOBUF_ROOT=%VCPKG_ROOT%\installed\x64-windows
set ZLIB_ROOT=%VCPKG_ROOT%\installed\x64-windows
```

> **The script's search order** (same as `build-win.bat`):
> `ZLIB_ROOT` environment variable → `<DEST>/zlib` → `C:\Program Files (x86)\zlib`
> → `%VCPKG_ROOT%\installed\x64-windows`. First hit wins; no repeated installs.

> **Sandbox / restricted environments**: `build-win.bat` internally calls `reg.exe`
> to find the VS path; if a security policy blocks that, set INCLUDE/LIB by hand and
> then run `ninja`:
>
> ```bash
> cd build-win
> export MSVC="C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\<ver>"
> export INC="C:\Program Files (x86)\Windows Kits\10\Include\<ver>"
> export LIBP="C:\Program Files (x86)\Windows Kits\10\Lib\<ver>"
> export INCLUDE="$MSVC\include;$INC\ucrt;$INC\um;$INC\shared;$INC\winrt"
> export LIB="$MSVC\lib\x64;$LIBP\ucrt\x64;$LIBP\um\x64"
> export PATH="$MSVC\bin\Hostx64\x64:$PATH"
> ninja
> ```

**Deployment reminder**: `katago.exe` depends on a `zlib.dll` in the same directory.
Copying only the exe reports `rc=3221225781` (DLL initialization failed); the two
files must stay together.

Verification (works for both routes):

```bash
katago.exe dumponnx -model <model>.bin.gz -out test.onnx -nn-x-len 19 -nn-y-len 19
# On success: Wrote test.onnx (... bytes)
# For TF3 also check: the Gather count after export must be 0 (scripts/build_tf3_fp16.py checks this automatically)
```

### 0.2 The correct definition of end-to-end accuracy (device side)

**End-to-end = running policy on the phone → comparing against a float32
reference.** The chain must include the device NPU; otherwise it is not end-to-end.

| | Methodology | What it proves | What it cannot prove |
| --- | --- | --- | --- |
| **PC-side comparison** (current) | ORT on PC vs the engine's `kata-raw-nn` | Cutting / folding / quantization introduced no error | Whether the device executes correctly |
| **Device-side end-to-end** (should be) | Run the engine on device → dump policy → vs ORT float32 | Conversion + HTP execution are correct as a whole | — |

**Measured counter-example (2026-12-22, b28)**: PC side `1.0000`; device side all
three tap outputs constantly the quantization zero point and winrate constantly 0.
Same dlc, two chains, opposite conclusions.

Device-side verification steps (`scripts/validate_positions.py --dumps` uses device
dumps):

```bash
# 1) Collect real-position inputs on device (root)
export KATAGO_DUMP_INPUTS=/data/local/tmp/val
./katago gtp -model m.bin.gz -config gtp.cfg < positions.gtp

# 2) Run kata-raw-nn on the same positions to get the engine's policy
./katago gtp -model m.bin.gz -config gtp.cfg < raw_nn.gtp > sweep.txt

# 3) Pull back to PC and compare with float32 ONNX
adb pull /data/local/tmp/val ./val_mid
python scripts/validate_positions.py --dumps ./val_mid \
    --sweep ./sweep.txt --onnx ./full.onnx --limit 60
```

Only then is `meanCorr` a device end-to-end accuracy. **Any precision report must
state the methodology** — write "meanCorr 0.98 (device side)" or "0.98 (PC side)";
never mix them.

---

### 0.3 Source models

Quantization input is the **officially published model file**. This project does
**not distribute weights**; you must download them yourself.

**The only source: the official KataGo training site**

```bash
# Architecture list and the latest weights per size
#   https://katagotraining.org/networks/

# Direct link (anonymous download works; HEAD returns 302, use GET)
curl -L -o <name>.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/<name>.bin.gz
```

For example b20:

```bash
curl -L -o kata1-b20c256x2-s5303129600-d1228401921.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b20c256x2-s5303129600-d1228401921.bin.gz
```

What you download is the **complete weights** (`.bin.gz`, 200-300 MB, containing the
entire trunk plus head weights). That is the complete input to quantization.

**TF3 (transformer) is also on the official site**, same path, just a different
name:

```bash
# TF3 checkpoints currently on the official site (measured 2026-12)
#   tf3-b10c512-s3203M-d5937M    <- small (10 blocks / 512 dims), 2× faster
#   tf3-b11c768-s12652M-d6659M   <- large (11 blocks / 768 dims), this document's baseline
#   tf3-b11c768-s12802M-d6703M   <- newer checkpoint

# Small model (recommended for phones)
curl -L -o kata1-tf3-b10c512-s3203M-d5937M.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b10c512-s3203M-d5937M.bin.gz

# Large model
curl -L -o kata1-tf3-b11c768-s12652M-d6659M.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12652M-d6659M.bin.gz
```

> Note that TF3's naming is `kata1-tf3-<blocks>c<dims>-s<steps>-d<data>`, not
> `kata1-b<blocks>c<dims>`. Before downloading, confirm the latest checkpoint name
> at `https://katagotraining.org/networks/` (it changes as training progresses).
>
> **The first line of a bin.gz is not the full model name** (it is an architecture
> description such as `b10c512h8nbt3tflrs-fson-silu-rsnh-swa`). `build_tf3_fp16.py`
> prefers to infer the full name **from the file name**; if the file name also lacks
> the `kata1-` prefix (e.g. you renamed it while downloading), it warns and tells
> you to specify it with the second argument.

After this: the **DLC route** uses `katago dumponnx` to export `.bin.gz` to ONNX
and then converts; the **tflite route** additionally needs the matching `.tflite`
(not published officially — convert from ONNX with onnx2tf).

### 0.4 Directory structure

```
<WORK>/
├── model.bin.gz          Official complete weights (200-300 MB)
├── model.dlc             Source model weights (DLC route) or model.tflite (tflite route)
├── calib_set/            Calibration data (generated by scripts/make_calibration.py)
│   ├── spatial_*.raw
│   ├── global_*.raw
│   ├── mask_*.raw
│   └── input_list.txt
└── out/                  Artifact directory
```

### 0.5 Environment variables

| Variable | Points to | Used by |
| --- | --- | --- |
| `QAIRT_SDK` | QAIRT 2.51 root | All quantization scripts |
| `KATAGO_PY` | Python interpreter | Same |
| `KATAGO_TMP` | Working directory | Same |
| `CALIB_IL` | Calibration list file | `build_tap_sel16.py` / `build_full18.py` |
| `BASE_ENC` | Baseline encoding JSON | Same |

### 0.6 Which of the three quantization routes to choose

| Route | Artifact | Suitable for | Entry point |
| --- | --- | --- | --- |
| **Full graph int8** | `.dlc`, head inside the graph | **Recommended for convnets** (b18/b28/b20/b40/b60) | `scripts/build_b28full16.py` |
| **Full graph fp16** | `.dlc`, head inside the graph | **Required for transformers** (TF3) | `scripts/build_tf3_fp16.py` |
| tap-split | `.dlc`, head on CPU | Needs a smaller graph / custom heads | `scripts/build_t8pc.py` + `build_tap_sel16.py` |
| tflite | `.tflite` | Non-Qualcomm platforms / LiteRT | `scripts/build_tflite.py` |

**Why TF3 cannot use int8**: after the new engine, int8 is actually faster (41.37 vs
fp16 32.40), but precision cannot be rescued — 11 trunk layers accumulate error
linearly (0.5% per layer → 0.717 final), value has only 3 logits, and a 0.5 error
causes a sign inversion. All 11 variants were tried (mixed precision, per-row
quantization, mse/percentile calibration, 16-bit weights, relaxed encodings, …) and
value was garbled in every one. **8-bit resolution × 11 layers of accumulation is a
mathematical limit, not an engineering one.** The full comparison table is in
[`Pitfalls.en.md`](Pitfalls.en.md) §3.22.1–3.22.4.

### 0.7 End-to-end verification record

This pipeline has been run end-to-end on Windows + SM8550 (Android 17 / HTP):

| Model | Size | Route | Precision (vs fp32 baseline) | Speed (nnEvals/s) |
| --- | --- | --- | --- | --- |
| b18 | 55.7 MB | tap-split int8 | policy corr 1.0000 | 530.6 |
| b28 | 151.4 MB | tap-split int8 | policy corr 1.0000 | 338.7 |
| **TF3 b11c768** | 179 MB | Full graph fp16 | policy 1.00000 / value 1.00000 / own 0.99788 | **32.40** |
| **TF3 b10c512** | 80.6 MB | Full graph fp16 | policy 0.999996 / value 0.999999 / own 0.99511 | **64.93** |

> The b18/b28 speeds were measured on the full-graph int8 build. tap-split moves the
> 5 heads to the CPU, but the trunk workload is unchanged, so the speed is in the same class.

Other models (§11):

| Model | Size | Route | Board | Notes |
| --- | --- | --- | --- | --- |
| `M2-b28c512nbt-s40190750-…` | 152.5 MB | tap-split int8 | **1–50** | Large-board model; needs the large-board engine |
| `b18c384nbt-humanv0` | 56.5 MB | tap-split int8 | 1–19 | The only model with `InputMeta` (192 channels); needs `humanSLProfile` |
| `kata9x9-…-s6603587840-…` | 55.7 MB | tap-split int8 | 1–19 | 9×9 model, built for 19×19 |

tflite route (precision is 60-position meanCorr, see §5.4):

| Model | Size | Route | meanCorr | top1 |
| --- | --- | --- | --- | --- |
| b10 | 3.1 MB | tflite int8 | 0.9641 | 49/60 |
| b15 | 10.1 MB | tflite int8 | **0.9765** | 53/60 |
| b20 | 23.8 MB | tflite int8 | 0.9518 | 44/60 |
| b40 | 47.3 MB | tflite int8 | 0.9144 | 43/60 |
| b60 | 109.7 MB | tflite int8 | 0.8835 | 40/60 |

**Comparison of the two TF3 sizes** (same device, same conditions):

| | b10c512 | b11c768 |
| --- | --- | --- |
| blocks / dim | 10 / 512 | 11 / 768 |
| dlc size | 80.6 MB | 179 MB |
| nnEvals/s | **64.93** | 32.40 |
| policy corr | 0.999996 | 1.000000 |
| value corr | 0.999999 | 1.000000 |
| ownership corr | 0.99511 | 0.99788 |
| Win-rate error (r2, 300 visits) | **0.0007** | 0.009 |

**b10 is 2× faster, 55% smaller, and at the same precision tier** — the first choice
for phones. b11 plays stronger but is half as fast, suited to high-performance
devices.

TF3 value comparison (r2 position, float32 baseline `[-0.2568, 0.4460, -9.7097]`,
b11):

```
fp16 HTP : [-0.2678, 0.4546, -9.6562]   differs by 0.01-0.05
int8 HTP : [ 1.1542, -0.9767, -9.9441]  first two values inverted (unusable)
```

Win-rate comparison: b11 fp16 `0.7013` vs fp32 `0.7102` (diff 0.009);
b10 fp16 `0.6746` vs fp32 `0.6739` (diff 0.0007).

**Environment**: Windows 11, QAIRT 2.51.0.260929, Python 3.10.21, TF 2.16.1,
SNPE 2.51, SM8550 (HTP v73).

---

## 1. Quantization routes

### 1.1 Why int8

fp16 is theoretically more accurate, but the current conversion chain compiles the
same operator graph into 7.8× the DSP instruction stream on HTP (`in_runlist` 525K
vs 67K), leaving fp16 at only 9.6 rows/s on transformers. That gap can only be
solved on the converter/compiler side; it is not a graph-structure problem.

**int8 is the production approach.**

### 1.2 Calibrate with real positions

Do not use synthetic random numbers. The engine's `KATAGO_DUMP_INPUTS` dumps the
actual inputs fed to the model on every inference, so a few games collect dozens of
real positions.

| Model | Metric | Synthetic calibration | Real calibration |
| --- | --- | --- | --- |
| 11b transformer | policy KL | 0.4541 | **0.0468** (9.7×↓) |
| 11b transformer | Score/Value relative error | ~0.27 / ~0.21 | **~0.16 / ~0.13** |
| 20b (production) | policy KL | 0.0946 | **0.0778** |
| 20b (production) | top-1 agreement | 9/12 | **11/12** |

Speed is unaffected.

**The calibration set and the test set must never overlap** — mixing them makes real
calibration look worse than synthetic calibration (measured once: policy KL
0.36→1.36), purely because the test inputs fell outside the calibration
distribution.

### 1.3 Full pipeline

```bash
# 1) Collect real positions: play a few moves; the engine dumps the exact inputs fed to the model
KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model 20b.bin.gz -config gtp.cfg
adb pull /data/local/tmp/cal ./cal

# 2) Split into calibration / holdout test
python scripts/make_calibration.py --dump ./cal --out ./calib \
    --holdout 12 --order mask,spatial,global

# 3) Quantize
python scripts/quantize_dlc.py --dlc float.dlc --out int8.dlc \
    --input-list ./calib/input_list.txt
python scripts/quantize_tflite.py float.tflite int8.tflite --rep-dir ./calib
```

`--holdout` excludes the last N samples from the calibration set to measure error on
positions "the quantizer has never seen".

---

## 2. DLC: tap-split int8

### 2.1 The cut point decides whether pure int8 is possible

The same weights cut at different places differ by two orders of magnitude in int8
range:

| Cut | int8 range | Step | Conclusion |
| --- | --- | --- | --- |
| End of trunk (`model.blocks.17/911`) | [-1243.2, 763.2] | 7.87 | Unusable |
| **After the first head convolution (this approach)** | policy [-21.4, 11.5] / g [-0.30, 19.1] / value [-0.21, 53.3] | 0.13 / 0.08 / 0.21 | Pure int8 usable |

**What makes pure int8 possible is the cut point, not the bit width.**

### 2.2 Semantics of the three taps

| tap | Node | Channels | Already done in-graph | Added on CPU |
| --- | --- | --- | --- | --- |
| policy local | `model.policy_head.conv1p/918` | 48 | Conv1x1 (pre gpbias) | MISH + mask + global bias + bnRelu + 1x1 conv |
| policy global | `model.policy_head.biasg/bias/921` | 48 | Conv1g + bias (pre norm / pre MISH) | bnRelu + MISH + mask + gpool + 1x1 projection |
| value | `model.value_head.conv1/944` | 48 | **Conv1x1 (pre norm / pre activation)** | bnRelu + mask + gpool + two fully-connected layers |

> **2026-12-26 correction**: this table used to describe the value tap as
> "conv1 + normalization + activation", which does not match reality.
> `cut_taps.py` cuts the `Conv2d` output — **both normalization and activation are
> still outside the graph**. The difference is fatal; see the `TAP_POST_ACT` trap.

**The `TAP_POST_ACT` trap (hit in practice)**

The stub line `TAP_POST_ACT=p,g,v` declares which taps are **already activated
in-graph**; once declared, the CPU side skips `bnRelu`. If the declaration does not
match the actual cut point, value collapses:

| Stub declaration | Graph cut point | Result |
| --- | --- | --- |
| `TAP_POST_ACT=v` | `conv1` (pre norm) | value outputs `[0, 0, 1]`, whiteWin **0.000000** |
| none | `conv1` (pre norm) | whiteWin **0.758894**, value normal |

The tap stub shipped in `go/newfolder/3` must **not** carry a `TAP_POST_ACT` line
(all three taps sit before their activation). Only if a cut point is later moved
past the activation should `p` / `g` / `v` be added accordingly.

### 2.3 The graph-rewrite chain (6 steps)

| # | Script | Input → Output | What it does |
| --- | --- | --- | --- |
| 1 | `katago dumponnx` | `b18.bin.gz` → `b18_ns8.onnx` | Exports the full graph; `-skip-scale8` is **required** |
| 2 | `scripts/trunk_gembed.py` | `b18_ns8.onnx` → `b18_gembed.onnx` | Deletes `model.linear_global`; renames its output `ginputresult` and makes it a graph input |
| 3 | `scripts/cut_taps.py` | `b18_gembed.onnx` + `b18_ns8.onnx` → `b18_taps.onnx` | Forward BFS from the end of the trunk to the 3 taps, grafting the first head convolution into the graph |
| 4 | `scripts/rewrite_b18_pool.py` | `b18_taps.onnx` → `b18_taps_pool.onnx` | `ReduceSum/ReduceMax(x,[2,3])` → `AveragePool/MaxPool(19x19)` |
| 5 | `scripts/rewrite_mask_fold.py` | `b18_taps_pool.onnx` → `b18_taps_pool_c.onnx` | Folds the mask scalar chain; **keeps** the mask multiply, replacing it with `Mul(x, const 1.0)` |
| 6 | `scripts/make_gembed_calib.py` | `b18_ns8.onnx` + `conv-19x19-60e` → `calib/tap-19x19` | Computes `gembed` (`global @ ginputw`) and writes `input_list_c.txt` |

Step 2 is the script added on 2026-12-26 (this step had no automation before).
Its two traps:

- **The new input must be named exactly `ginputresult`, and every downstream
  reference must be rewritten in sync.** Renaming without rewriting references
  fails with `Node input '...' is not a graph input`; keeping another name makes
  `rewrite_*` and `build_t8pc` fail to find it by name, so `has_ginputresult`
  becomes false and validation is silently skipped.
- The deleted `model.linear_global.W` is still needed by
  `make_gembed_calib.py` (read from the **full** graph), so step 6's `--onnx` must
  point at the full graph, not the trunk graph.

Two traps in step 3:

- **Output shapes must be hardcoded.** Leaving `None` lets the converter's layout
  transformation push the channel dimension to a wrong 48.
- **Nodes must be sorted by their original whole-graph index.** DFS collection order
  is arbitrary, and the converter requires producers before consumers.

#### Adapting to b28

b18 and b28 use different ONNX node ids and different tap channel counts, so both
must be overridden from the command line:

| Item | b18 | b28 |
| --- | --- | --- |
| `--trunk` | `model.blocks.17/911` | `model.blocks.27/1429` |
| `--taps` (1st) | `model.policy_head.conv1p/918` | `model.policy_head.conv1p/1436` |
| `--taps` (2nd) | `model.policy_head.biasg/bias/921` | `model.policy_head.biasg/bias/1439` |
| `--taps` (3rd) | `model.value_head.conv1/944` | `model.value_head.conv1/1467` |
| tap channels | 48 / 48 / 48 | **64 / 64 / 128** |
| `KATAGO_CTRUNK` | 384 | **512** |
| Calibration dir | `calib/tap-19x19` | `calib/tap-19x19-b28` |

```bash
python scripts/cut_taps.py \
  --base b28_gembed.onnx --full b28_ns8.onnx --out b28_taps.onnx \
  --trunk "model.blocks.27/1429" \
  --taps "model.policy_head.conv1p/1436,model.policy_head.biasg/bias/1439,model.value_head.conv1/1467"
```

**Channel counts are no longer hardcoded**: `cut_taps.py` infers them from the
producer — `Conv` takes its weight's `oc`, and `biasg` (an `Add`) walks up its first
input to the nearest weighted `Conv`. `shape_inference` cannot be used here: on the
291 MB b28 graph it does not produce shapes for intermediate tensors (it only covers
the graph outputs).

### 2.4 Quantization recipe

```bash
# ACT_BW sets the width, QUANT_CAL sets the calibration algorithm (entropy by default)
ACT_BW=8  QUANT_CAL=entropy python scripts/build_t8pc.py all   # int8, recommended
ACT_BW=16 QUANT_CAL=entropy python scripts/build_t8pc.py all   # more accurate, 2.2x slower
```

`build_t8pc.py` runs convert then quant.

#### Calibration algorithm (measured 2026-12-27, SM8550, b18 tap-split, same 6-stone position)

| Algorithm | whiteWin | whiteLead | policy corr | ownership corr | top-1 |
| --- | --- | --- | --- | --- | --- |
| **entropy** | **0.5249** | 0.257 | **0.9769** | **0.9702** | **✓ matches reference** |
| min-max | 0.7589 | 2.862 | 0.9436 | 0.7391 | ✗ |
| sqnr | **0.6390** | 1.461 | 0.8100 | 0.9562 | ✗ |
| mse | 0.6444 | 1.404 | 0.6609 | 0.9528 | ✗ |
| percentile 99.9 | 0.6387 | 1.267 | 0.6263 | 0.9365 | ✗ |
| full-precision reference | 0.6157 | 0.976 | — | — | — |

**`entropy` is the only choice whose top-1 matches full precision**, and it brings
both policy and ownership correlation to 0.97. It optimizes distribution matching
(KL divergence), which is exactly what a probability distribution like policy needs.

The cost is that the value head stays off (whiteWin 0.525 versus 0.616, −14.7%).
`sqnr` gives a better value (+3.8%) but drops policy to 0.81 — **not worth it for
playing strength**.

#### `--quantization_overrides` is not reliable

The three taps' ranges were once widened via override (`conv1p [-16,10]`,
`biasg [-12,11]`, `value [-70,60]`). **Measurement shows override cannot be relied on**:

| Usage | Result |
| --- | --- |
| Range only (all 8-bit, value narrowed to [-50,45]) | policy fine, but **whiteWin saturates to 0.99995** |
| Mixed width (policy 8-bit + value 16-bit) | also saturates to **0.99995** |
| All 16-bit | fine (but that is `--act_bitwidth 16`, not the override) |

**Root cause**: `--quantization_overrides`'s `bitwidth` only lands in the encoding
metadata; HTP forces 8-bit output for any operator whose input is 8-bit. And when
only the range is changed, the quantizer computes the scale from the override while
the actual computation uses another, so the two disagree and the result saturates.

**So do not control range via override — control it via `--act_bitwidth` and
`--act_quantizer_calibration`.** When a narrower range is genuinely needed, move the
cut point (§2.13) instead.

### 2.5 Calibration data

- **Source**: real game positions, not synthetic random numbers
- **Calibration set**: 660 positions (SGF seed 11)
- **Validation set**: 60 positions (SGF seed 99), **non-overlapping with the calibration set**
- **`--input_list` column order = DLC input order**: `InputSpatial ginputresult InputMask`
  (sorted by first use in the graph; `InputMask` comes last). A wrong column order
  makes the quantizer report `populateInputTensor FromFiles failed`

### 2.6 The CPU head and tail

`computeNNHeadTaps` (`cpp/neuralnet/nnhead.cpp`) handles the part outside the graph:

- Graph outputs are NHWC `[y][x][C]`; the head converts to CHW internally
- policy: the g branch adds MISH + mask + gpool → 1x1 projection for the global bias;
  the p branch adds MISH + mask + bnRelu + 1x1 convolution for 361 point logits;
  pass comes from the gpool projection
- value: adds mask + gpool → two fully-connected layers (v2 → v3 / sv3)
- The weight layout is decided by `weightOrderIsOCFirst()`, transposing when needed

### 2.7 Verification metrics (three, all required)

| Metric | Definition | This approach |
| --- | --- | --- |
| meanCorr | Mean Pearson correlation of the 60-position policy distribution vs ORT float | 0.9755 |
| top-1 | Number of positions where argmax matches float | 53/60 |
| L1(TV) | Total variation distance `0.5·Σ|p−q|` | 0.1106 |

**Looking only at top-1 misleads**: on the 7-position set the `mid` variant scored
best at 0.9413, but on 60 positions only 0.9547. Any "better" conclusion must first
be reproduced on 60 positions.

### 2.8 Reproduction commands

```bash
# 1) Export the full graph (-skip-scale8 is required)
katago dumponnx -model b18.bin.gz -out b18_full.onnx -nn-x-len 19 -nn-y-len 19 -skip-scale8

# 2) Cut the graph (3 taps)
python scripts/cut_taps.py

# 3) Pool rewrite + mask folding
python scripts/rewrite_b18_pool.py
python scripts/rewrite_mask_fold.py

# 4) Convert to f32 dlc + quantize (ACT_BW=16 means mixed precision)
python scripts/build_t8pc.py all
ACT_BW=8  python scripts/build_t8pc.py all     # pure int8

# 4b) Baseline + raise 10 gpsum tensors to 16-bit
python scripts/build_tap_sel16.py gpsum16 gpsum

# 4c) HTP offline cache (required; without it the device outputs all zeros, see §2.10)
#     build_tap_sel16.py includes this step; the artifact is the final i8c.dlc.
#     If calling qairt-quantizer by hand, run this after quantization:
snpe-dlc-graph-prepare.exe \
    --input_dlc exp_gpsum16_i8c.dlc --output_dlc exp_gpsum16_i8c_htp.dlc \
    --htp_socs sm8550 \
    --set_output_layers model.policy_head.conv1p/918 \
    --set_output_layers model.policy_head.biasg/bias/921 \
    --set_output_layers model.value_head.conv1/944
# --htp_socs must cover the target SoC: SM8550 -> sm8550 (HTP v73), SM8850 -> sm8850 (v81)
# The artifact grows noticeably (b28: 77 MB -> 152 MB); this is the cache record, normal

# 5) Collect real positions on device (run as root)
adb push scripts/collect_calib.sh /data/local/tmp/
adb shell su 0 sh /data/local/tmp/collect_calib.sh \
    /data/local/tmp/libkatago.so /data/local/tmp/b18.bin.gz \
    /sdcard/ktcli/calib.gtp /sdcard/calib
adb pull /sdcard/calib ./calib

# 6) 60-position validation
python scripts/validate_positions.py --dumps ./val_mid \
    --sweep ./val_mid_out.txt --onnx ./b18_full.onnx --limit 60
```

### 2.9 Environment variables

The quantization scripts **hardcode no paths**; everything is configured through
environment variables:

| Variable | Points to | Used by |
| --- | --- | --- |
| `QAIRT_SDK` | QAIRT 2.51 root | `build_t8pc.py` / `build_tap_sel16.py` / `build_full18.py` |
| `KATAGO_PY` | Python interpreter (needs onnx / tensorflow) | Same |
| `KATAGO_TMP` | Working directory (holds onnx / dlc / calibration sets) | Same |
| `CALIB_IL` | Calibration list file | `build_tap_sel16.py` / `build_full18.py` |
| `BASE_ENC` | Baseline encoding JSON | Same |
| `MODEL_NAME` | Artifact name (default inferred from the onnx name) | `build_full18.py` |
| `OUT_DIR` | Artifact directory (default `KATAGO_TMP`) | Same |
| `STUB_BASE` | Stub skeleton | Same |
| `HTP_SOCS` | Target SoC(s), comma-separated | `build_tap_sel16.py` / `build_full18.py`, default `sm8550` |
| `VTCM_OVERRIDE` | VTCM size (MB) | Same; if unset, the SoC maximum is used |

Example:

```bash
export QAIRT_SDK=/opt/qairt/2.51.0.260929
export KATAGO_PY=$(which python3)
export KATAGO_TMP=$PWD/work

python scripts/build_full18.py full18 gpsum
```

### 2.10 The HTP offline cache (the easiest step to miss, with the most hidden consequences)

A dlc produced by `qairt-quantizer` contains **only quantization parameters and no
HTP offline cache**. On device `Snpe_DlContainer_Open` opens it successfully and
`Build` returns OK, but after HTP execution the output is constantly the
quantization zero point (b28 measured: `OUTG1=128` / `OUTP1=185` / `OUTV1=135`),
appearing as **winrate constantly 0 and a uniform policy distribution**.

One step must be added:

```bash
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 --set_output_layers <each output node>
```

**How to tell whether this step was done**: the dlc roughly doubles in size (b28
77 MB → 152 MB), and `strings` finds `sm8550` / `vtcm`.

**Log signature when it was not done**:

```
SNPE: ValidateCache -> FAIL
SNPE: ErrorCodeGetLastErrorCode -> 1700 (0x6a4)
   error_message=Memory Corruption detected. Backend interface function pointer is NULL
[E/SNPE-DebugLog] [USER_ERROR:DNN_RUNTIME] QnnDsp <E> unexpected GraphHtpSettings option 66
SNPE: Build -> OK          <- note it is still OK here, extremely misleading
```

**`--htp_socs` must match the device SoC.** SM8550 uses `sm8550` (HTP v73), SM8850
uses `sm8850` (v81). A cache generated for the wrong SoC is not accepted by the
device.

See [`Pitfalls.en.md`](Pitfalls.en.md) §3.13 for details.

### 2.11 Script list

| Script | Purpose |
| --- | --- |
| `scripts/trunk_gembed.py` | Trunk rewire: deletes `linear_global`, renames its output `ginputresult` as a new input |
| `scripts/make_gembed_calib.py` | Computes `gembed` (`global @ ginputw`) to fill the calibration column |
| `scripts/cut_taps.py` | Grafts the 3 taps into the trunk graph |
| `scripts/rewrite_b18_pool.py` | `ReduceSum/Max` → `AveragePool/MaxPool` |
| `scripts/rewrite_mask_fold.py` | Folds the mask scalar chain + changes the mask multiply to a constant multiply |
| `scripts/build_t8pc.py` | f32 dlc → int8/16-bit dlc (`ACT_BW` controls activation bit width) |
| `scripts/build_tap_sel16.py` | Selects 16-bit by tensor substring |
| `scripts/build_tap_blk16.py` | Uses 16-bit activations for specified trunk blocks |
| `scripts/build_tap_exp.py` | Parameterized trial quantization |
| `scripts/make_calib_gtp.py` | SGF → GTP replay script |
| `scripts/collect_calib.sh` | Collects real positions on device (root) |
| `scripts/validate_positions.py` | 60-position validation (**PC-side ORT comparison, not device-measured**) |
| `scripts/quantize_dlc.py` | General dlc quantization (includes HTP prepare) |
| `scripts/quantize_dlc_int8.py` | End-to-end int8 pipeline (includes HTP prepare) |
| `scripts/verify_int8.py` | Spot-checks int8 vs float consistency |
| `scripts/pool_rewrite.py` | `ReduceMean/Max/Sum(x,[2,3])` → `AveragePool/MaxPool` |
| `scripts/mask_const.py` | Folds `mask_sum`'s sqrt/div into constants |

---

### 2.12 tap-split + 16-bit measurements (2026-12-26, SM8550)

tap-split only shows its value under 16-bit activations — the 8-bit value tap step
of 0.51 breaks the value head; 16-bit rescues it. Measured (b18, same 6-stone
position, `kata-raw-nn 0`):

| Variant | policy max | whiteWin | whiteLead | varTimeLeft | ownership range |
| --- | --- | --- | --- | --- | --- |
| **tap 16-bit (new)** | **0.29297** | **0.629751** | **1.183** | **47.252** | **-0.765 … 0.772** |
| Device float DLC | 0.28962 | 0.622587 | 1.196 | 47.978 | -0.766 … 0.776 |
| Desktop full precision | 0.30493 | 0.615682 | 0.976 | 48.463 | -0.769 … 0.776 |
| Full graph 16-bit (old) | 0.29932 | 0.618881 | 1.091 | 47.707 | -0.707 … 0.700 |
| Full graph int8 | 0.19394 | 0.797129 | 2.448 | 27.726 | -0.741 … 0.701 |
| tap 8-bit | 0.23462 | 0.758894 | 2.862 | 35.835 | -0.659 … 0.754 |

Correlation (361 points, against desktop full precision):

| Variant | policy corr | ownership corr |
| --- | --- | --- |
| **tap 16-bit** | **0.9984** | **0.9979** |
| Full graph 16-bit | 0.9986 | 0.9957 |
| Full graph int8 | 0.9072 | 0.6621 |

Speed (3×2000 visits, warm cache):

| Variant | Time |
| --- | --- |
| Full graph 8-bit | 10 s |
| **tap 16-bit** | **24 s** |
| Full graph 16-bit | 25 s |

**Conclusion**: tap 16-bit matches full-graph 16-bit on speed (24 vs 25 s) but has
better ownership correlation (0.9979 vs 0.9957) and a range closer to float
(0.772 vs 0.700). **b18 has been switched to tap 16-bit.**

### 2.13 The `dlc.cache` trap (why "I changed it but nothing happened")

The engine writes `xxx.dlc.cache` next to the `.dlc` (HTP offline cache). **As long
as the cache exists, replacing the `.dlc` has no effect** — the engine reads the
cache.

Hit in practice: after swapping int8 for 16-bit the output was **bit-identical**,
which looked like "16-bit didn't take effect". In fact
`taptest/kata1-b18c384nbt-*.dlc.cache` was still the int8 one.

```bash
adb shell "su -c 'rm -f /path/to/*.dlc.cache'"
```

Once cleared the output immediately became the 16-bit result (whiteWin 0.759 →
0.630). **If a swapped DLC shows unchanged output, delete the cache first.**

---

## 3. DLC: full graph (head inside the graph)

### 3.1 Why switching from tap-split to the full graph (overturned, see §2.12)

> **2026-12-26 revision**: the judgement below contradicts the measurements. It is
> kept to record how the decision was made.

**Original text**: after tap-split moves the head to CPU, the float head consumes
int8 taps that were **not co-calibrated with the trunk**, so value precision loss is
significant. The full graph lets the quantizer calibrate trunk + head together, so
errors cooperate.

**What overturns it** (60 positions seed 99, plus SM8550 same-position runs):

| Variant | policy corr | ownership corr | whiteWin | 3×2000 visits |
| --- | --- | --- | --- | --- |
| **tap 16-bit** | **0.9984** | **0.9979** | **0.6298** | **24 s** |
| Full graph 16-bit | 0.9986 | 0.9957 | 0.6189 | 25 s |
| tap int8 | 0.9755 | — | 0.7589 | — |
| Full graph int8 | 0.9072 | 0.6621 | 0.7971 | 10 s |

tap-split's **only real weakness is the value tap's wide range** ([-70, 60], 8-bit
step 0.51). At 16-bit (step 0.002) it disappears, matching full-graph 16-bit on
speed while beating it on ownership.

**Current conclusion**: default to tap-split + 16-bit; `dlc.cache` must be cleared
along with the DLC (§2.13).

### 3.2 Structure

| Item | Value |
| --- | --- |
| Inputs | `InputSpatial` (1,22,19,19) / `InputMask` (1,1,19,19) / `InputGlobal` (1,19,1,1) |
| Outputs | 5 heads (OutputPolicy / OutputValue / OutputScoreValue / OutputOwnership / OutputPolicyPass) |
| Quantization | min-max / asymmetric / CLE / per-channel / HTP |
| Bit widths | activations 8, weights 8, bias 8 |

### 3.3 Build method

```bash
# 1. Graph rewrite (QNN compatibility)
python scripts/pool_rewrite.py <b18_full.onnx> <bf1.onnx>
python scripts/mask_const.py   <bf1.onnx>      <bf2.onnx>

# 2. Quantize (gpsum 16-bit, auto-generates the stub)
CALIB_IL=<calibration list> \
PYTHONPATH=<QAIRT>/lib/python \
python scripts/build_full18.py full18 gpsum
```

`build_full18.py` automatically extracts the output node names from the DLC and
generates the matching stub (`<MODEL_NAME>.bin.gz`).

### 3.4 Measurements

| Weights | Structure | Size | nnEvals/s |
| --- | --- | --- | --- |
| b18 full graph | head inside the graph | 27.3 MB | **356.74** |
| b18 tap-split (old) | head on CPU | 27.2 MB | 348.96 |
| b28 full graph | head inside the graph | 77.2 MB | 180.60 |

b28 precision (60 positions): meanCorr **0.9076**, top1 47/60, worst 0.0410.

Precision (q000: single white stone, komi 7.5):

| Weights | whiteWin | whiteLead |
| --- | --- | --- |
| b18 full graph | 1.000000 | 34.167 |
| b18 tap-split (old) | 0.991537 | 15.599 |
| b28 full graph | 0.946962 | 9.775 |

### 3.5 Adapting to other sizes (b28 measured)

**`cut_taps_auto.py` handles size differences automatically**; no manual constant
changes are needed:

| Item | b18 | b28 | Handled automatically |
| --- | --- | --- | --- |
| Trunk output | `trunk/tip/mask/917` | `trunk/tip/mask/1435` | `--trunk` argument |
| Tap channel counts | 48 | 64 / 64 / 128 | Inferred from ONNX shapes |
| `ginputresult` dimensions | 384 | **512** | Inferred from ONNX |
| Number of gpsum tensors | 10 | 22 | Matched by name |

b28's gpsum range is more extreme (`blocks.17` reaches `[-95, 3954]`), so the benefit
of 16-bit coverage is more pronounced than for b18.

**b28 measured** (direct TF conversion): `mean 1.0000`, **205.91 nnEvals/s** (4
threads).
> Note: that `1.0000` is the result of PC-side ORT comparison (see the methodology
> note in §0.1.2) and does not mean the device can run it. On device, b28 must
> additionally do the HTP offline cache (step 10).

### 3.6 Full pipeline (works for b18 / b28)

```bash
# 1. Rewire InputGlobal -> ginputresult
python scripts/rewire_global_input.py --in <full.onnx> --out gembed.onnx

# 2. Cut the trunk (trunk output name from the ONNX)
python scripts/export_trunk_onnx.py --onnx gembed.onnx \
    --trunk-output trunk/tip/mask/1435 --out trunk.onnx

# 3. Cut taps (auto-detected, works for b18/b28)
python scripts/cut_taps_auto.py --base trunk.onnx --full gembed.onnx \
    --out taps.onnx --trunk trunk/tip/mask/1435

# 4. Pool + mask folding
python scripts/rewrite_b18_pool.py taps.onnx taps_pool.onnx
python scripts/rewrite_mask_fold.py taps_pool.onnx taps_pool_c.onnx

# 5. Direct TF conversion
ONNX2TF_PY=<venv-quant python> python scripts/onnx_to_tf_pb.py \
    --onnx taps_pool_c.onnx --out frozen.pb

# 6. TF -> DLC
snpe-tensorflow-to-dlc --input_network frozen.pb -o f32.dlc \
    -d InputSpatial 1,19,19,22 -d InputMask 1,19,19,1 -d ginputresult 1,1,1,<cTrunk> \
    --out_node PartitionedCall/OUTP1 --out_node PartitionedCall/OUTG1 --out_node PartitionedCall/OUTV1

# 7. Add ginputw to the stub (make_stub.py does not generate it for nbt; must be added by hand)
python scripts/make_stub.py <full.bin.gz> stub.bin.gz
python scripts/add_ginputw.py <full.onnx> stub.bin.gz stub_g.bin.gz

# 8. Collect calibration data (use a DLC with ginputw to dump gembed)
#    See Pitfalls.en.md §3.12

# 9. Quantize
qairt-quantizer --input_dlc f32.dlc --output_dlc i8.dlc \
    --input_list input_list.txt ... (see §2.4)

# 10. HTP offline cache (required; see §2.10)
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 \
    --set_output_layers PartitionedCall/OUTP1 \
    --set_output_layers PartitionedCall/OUTG1 \
    --set_output_layers PartitionedCall/OUTV1
mv i8_htp.dlc i8.dlc        # The engine looks for a .dlc with the same base name

# 11. The stub's tail must declare the output layers (otherwise the engine gets only 1 output)
#     SNPE_OUTPUT_LAYERS=PartitionedCall/OUTP1,PartitionedCall/OUTG1,PartitionedCall/OUTV1
#     build_full18.py's write_stub() writes this automatically; manual flows must append it
```

### 3.7 Device-side acceptance (required)

Meeting conversion precision (§0.1.2) is only a necessary condition. Before delivery
you must confirm on the target device:

```bash
# 1) This line must appear in the log (not skipped)
grep "SetOutputLayers" run.log
#    OK form:      SNPE: SetOutputLayers -> OK
#    Failure form: SNPE: SetOutputLayers -> skipped (no output layer names)

# 2) There must be 3 outputs, with non-zero values
grep "I/O layers" run.log          # expect "3 in, 3 out"
grep -A1 "STATS" run.log           # expect min/max covering a range, not all 0.0000

# 3) The runtime must be HTP (id=3), not 2
grep "RuntimeListAdd" run.log      # expect RuntimeListAdd(3) -> OK

# 4) Play a real game; winrate should be reasonable (empty board b28 ≈ 0.95)
```

If any of the four fails, troubleshoot per [`Pitfalls.en.md`](Pitfalls.en.md) §3.13.

---

## 4. Direct TF conversion (the highest-precision route)

### 4.1 Why it is needed

`snpe-onnx-to-dlc` (ONNX intermediate) is noticeably less precise than
`snpe-tensorflow-to-dlc` (direct TF):

| Route | mean (60 positions) | Mean difference vs direct TF |
| --- | --- | --- |
| **Direct TF** | **1.0000** | — |
| ONNX intermediate | 0.8198 | 0.1791 |

Speed: **405.10 nnEvals/s**.

**Root cause**: TF's Grappler optimizer performs a great deal of operator fusion (TF
route 508 nodes / 67 Conv, ONNX route 767 nodes / 122 Conv), leaving fewer
intermediate tensors and smaller quantization error.

### 4.2 Pipeline

```bash
# 1. ONNX -> TF frozen graph
ONNX2TF_PY=<venv-quant python> python scripts/onnx_to_tf_pb.py \
    --onnx taps_pool_c.onnx --out frozen.pb --cal-dir calib_set --n-calib 50

# 2. TF -> f32 DLC
snpe-tensorflow-to-dlc --input_network frozen.pb -o f32.dlc \
    -d InputSpatial 1,19,19,22 -d InputMask 1,19,19,1 -d ginputresult 1,1,1,384 \
    --out_node PartitionedCall/OUTP1 \
    --out_node PartitionedCall/OUTG1 \
    --out_node PartitionedCall/OUTV1

# 3. Quantize (note the input_list order differs from the ONNX route)
qairt-quantizer --input_dlc f32.dlc --output_dlc i8.dlc \
    --input_list input_list_tf.txt \
    --act_quantizer_calibration min-max --act_quantizer_schema asymmetric \
    --param_quantizer_calibration min-max --param_quantizer_schema asymmetric \
    --apply_algorithms cle --use_per_channel_quantization \
    --target_backend HTP --act_bitwidth 8 --weights_bitwidth 8 \
    --bias_bitwidth 8 --float_bitwidth 32
```

**The column order of `input_list_tf.txt`**: `spatial mask gembed` (the ONNX route is
`spatial gembed mask`). A wrong column order reports
`populateInputTensorFromFiles failed for input tensor with name inputmask_0`.

### 4.3 The five problems `onnx_to_tf_pb.py` solves

| # | Problem | Solution |
| --- | --- | --- |
| 1 | onnx2tf's saved_model wraps the computation in FunctionDefs, leaving `graph_def` with only 249 Placeholders. QAIRT reads only `graph_def` | `convert_variables_to_constants_v2` expands it to a flat 1656-node graph |
| 2 | QAIRT's TF converter does not support `Softplus` (Mish's standard decomposition) | Rewritten as `Log(1 + Exp(x))`, 114 nodes |
| 3 | Input node names are lowercase (`inputspatial`); the engine expects `InputSpatial` | Renamed |
| 4 | biasg's Conv is named `tf.nn.convolution_N` by onnx2tf; the engine identifies it as `conv1g` | Reverse-traced from `Identity_1` to Conv2D and renamed |
| 5 | frozen produces a `Func/` namespace prefix, breaking node references | Prefix stripped |

### 4.4 Output node naming

The engine identifies the three taps by name:

| Output | Name | Engine matching rule |
| --- | --- | --- |
| policy local | `PartitionedCall/OUTP1` | contains `conv1p` |
| policy global | `PartitionedCall/OUTG1` | contains `conv1g` |
| value | `PartitionedCall/OUTV1` | contains `value_head` |

`--out_node` must point at the **actual compute node** (Conv2D), not `Identity` or
`output/_24x` — QAIRT fuses `biasg`'s Add into the preceding Conv2D, and the output
name comes from the Conv2D.

### 4.5 Environment requirements

| Component | Version | Purpose |
| --- | --- | --- |
| Python 3.10 or 3.12 | — | QAIRT's `libPyIrGraph310/312.pyd` only support these two |
| TensorFlow | 2.16.1 | Required by `snpe-tensorflow-to-dlc` |
| onnx2tf | — | ONNX → saved_model (use a separate environment, e.g. venv-quant) |

The `ONNX2TF_PY` environment variable specifies the Python used by onnx2tf (defaults
to the current interpreter).

---

## 5. tflite artifacts

The unified pipeline is: `fold_norm → pool_rewrite → mask_const → onnx2tf → quantize → reorder`.

### 5.1 One-shot build (the only entry point)

```bash
# b10 / b15 / b40 / b60: InputGlobal is rank4, do not flatten
python scripts/build_tflite.py \
    --onnx  work/b10/kata1-b10c128-s1141046784-d204142634.onnx \
    --out   out/kata1-b10c128-s1141046784-d204142634.tflite \
    --cal-dir calib/cal_rep

# b40 additionally needs --keep-shape-input: preserve InputGlobal's [1,19,1,1]
python scripts/build_tflite.py \
    --onnx  work/b40/kata1-b40c256-s12860905472-d3197353276.onnx \
    --out   out/kata1-b40c256-s12860905472-d3197353276.tflite \
    --cal-dir calib/cal_rep --keep-shape-input InputGlobal

# b20: InputGlobal is rank4 and must first be flattened to rank2
# --flatten-gemm is for byte-identical reproduction (Gemm has one more RESHAPE than MatMul)
python scripts/build_tflite.py \
    --onnx  work/b20/kata1-b20c256x2-s5303129600-d1228401921.onnx \
    --out   out/kata1-b20c256x2-s5303129600-d1228401921.tflite \
    --cal-dir calib/cal_rep --flatten --flatten-gemm
```

Add `--stub <official model>` when a `.bin.gz` stub is needed:

```bash
python scripts/build_tflite.py ... \
    --stub work/kata1-b10c128-s1141046784-d204142634.txt.gz
```

Internally the script calls these in order (each step can be run separately for
easier troubleshooting):

| Step | Script | Effect |
| --- | --- | --- |
| -1 | `katago dumponnx` | Official `.bin.gz`/`.txt.gz` → ONNX (`-nn-x-len 19 -nn-y-len 19 -skip-scale8`) |
| 0 | `flatten_global_input.py` | `InputGlobal` rank4 → rank2 (**b20 only**, add `--gemm`) |
| 1 | `fold_norm.py` | `Conv → Mul(scale) → Add(bias)` combined into a biased Conv |
| 2 | `pool_rewrite.py` | `ReduceMean/Max/Sum(axes=[2,3])` → `AveragePool/MaxPool` |
| 3 | `mask_const.py` | `Sqrt(mask_sum)`/`Div(mask_sum)` folded to constants 19 / 1/361 |
| 4 | `onnx2tf -osd` | ONNX → SavedModel (NHWC) |
| 5 | `quantize_tflite_rep.py` | SavedModel + representative dataset → int8 tflite |
| 6 | `reorder_tflite_outputs.py` | Output order changed to `3,1,4,2,0` |
| 7 | `make_stub.py` | Official model → `.bin.gz` stub (optional) |

### 5.2 Reproducibility verification

**Starting from the official model files** (`go/newfolder/1/*.bin.gz` / `*.txt.gz`)
→ `dumponnx` → `build_tflite.py`, the artifacts are **byte-identical** to
`go/newfolder/3/` (same md5):

| Model | md5 | Status |
| --- | --- | --- |
| b10 | `aba889827eb8e9fa665048b045187b24` | ✅ byte-identical |
| b15 | `d75082fb59544cdafc1854c5cb36b127` | ✅ byte-identical |
| b20 | `6439ec590f9125c548950cd64526999e` | ✅ byte-identical |
| b40 | `6dfa3cb3562f722fe6e7e80aa87da570` | ✅ byte-identical |
| b60 | `973e56a4f3035ded81ca23866b65f128` | ✅ byte-identical |

Reproduction notes:

1. **The source ONNX is exported by `katago dumponnx` from the official model.**
   Convnets must **not** add `-transformer-nhwc` (that is TF3-specific), but **must**
   include `-skip-scale8`:

   ```bash
   gunzip -c kata1-b10c128-s1141046784-d204142634.txt.gz > b10.txt
   katago dumponnx -model b10.txt -out b10.onnx \
       -nn-x-len 19 -nn-y-len 19 -skip-scale8
   ```

   Without `-skip-scale8` an extra activation rescale layer is added and the graph
   structure changes. Different export parameters change every later step.

   > The re-exported ONNX's **file md5 may differ from the historical file**: ONNX
   > stores `katago.info.sourceSha256` (the hash of the source model file), and
   > changing the container format (`.txt.gz` vs `.bin.gz`) changes the hash. **The
   > graph structure and weights are completely identical**, and the final tflite is
   > unaffected — measured with b10/b20 re-exported ONNX, the artifact md5 matches
   > `3/`.
2. **b20 must use `--flatten --flatten-gemm`.** Its `InputGlobal` is rank4
   `[1,19,1,1]`; without flattening, `ginputw`'s 1x1 Conv is read as NHWC (`Cin=1`)
   and reports `input_channel % filter_input_channel != 0`. `--flatten-gemm`
   expresses the `ginputw` projection with Gemm instead of MatMul — Gemm is
   converted by onnx2tf to `FULLY_CONNECTED` plus an extra `RESHAPE`; without this
   argument the artifact is 664 bytes smaller and does not match `3/`.
3. **Do not manually convert b20's `ginputw` Gemm to Conv.** onnx2tf does it itself;
   doing it by hand costs 0.026 precision (0.9518 → 0.9257).
4. **b40 must use `--keep-shape-input InputGlobal`.** Without it onnx2tf converts
   `InputGlobal` from `[1,19,1,1]` to `[1,1,1,19]`, making the artifact 352 bytes
   larger and not matching `3/`. b10/b15/b60 do not need this argument.
5. **Quantization must use a representative dataset** (`quantize_tflite_rep.py`);
   never hand-fill min/max. The calibration set is `calib/cal_rep` (300 games, NCHW);
   the script converts to NHWC as needed.
6. **Do not add `_experimental_disable_per_channel`.** Keep the TF default; adding it
   makes the artifact disagree with `3/`.

### 5.3 The stub (.bin.gz)

`make_stub.py` generates a stub from the official complete model: it keeps the header
+ `ginputw` + `trunk/norm` up to EOF and drops the ~93 MB trunk convolution blocks.

```bash
python scripts/make_stub.py --name=<full model name> <official model> <output.bin.gz>
```

- `--name` aligns with `3/`'s artifacts: katagotraining.org's `.txt.gz` first line is
  only `b10c128-...`, while the engine expects `kata1-b10c128-...`.
- The stub's **decompressed content** is byte-identical to `3/` (all five of
  b10/b15/b20/b40/b60 verified); the compressed bytes differ because of gzip's
  `mtime`/`level` (`3/` used level 9 + the timestamp at the time; the script uses
  level 6 + `mtime=0` for reproducibility). The engine only reads the decompressed
  content, so loading is unaffected.

### 5.4 Precision measurements

| Source model | Size | meanCorr | top1 | L1(TV) | Worst position | FC |
| --- | --- | --- | --- | --- | --- | --- |
| `kata1-b10c128-...d204142634` | 3.1 MB | 0.9641 | 49/60 | 0.1232 | 0.7631 | 0 |
| `kata1-b15c192-...d466197061` | 10.1 MB | **0.9765** | 53/60 | **0.1020** | 0.7621 | 0 |
| `kata1-b20c256x2-...d1228401921` | 23.8 MB | 0.9518 | 44/60 | 0.1368 | 0.5871 | 1 |
| `kata1-b40c256-...d3197353276` | 47.3 MB | 0.9144 | 43/60 | 0.1950 | 0.4541 | 0 |
| `kata1-b60c320-...d3726032357` | 109.7 MB | 0.8835 | 40/60 | 0.2208 | 0.4114 | 0 |

**b20 keeps 1 `FULLY_CONNECTED`**: onnx2tf converted `ginputw`'s Gemm itself, giving
0.026 more precision than a manual Conv conversion, with no speed change.

### 5.5 b20 precision-gap distribution (60 positions)

| Moves | meanCorr |
| --- | --- |
| 0-8 | 0.8822 |
| 9-30 | 0.9174 |
| 31-60 | 0.9735 |
| 61-100 | 0.9747 |
| 101-200 | 0.9876 |

The gap is concentrated in the **middle game, moves 9-60**, dominated by a few
positions.

---

## 6. The mask multiply: the key to both precision and speed

The graph has 114 `Mul(x, InputMask)` nodes (mask multiplies), numerically always
equal to 1 (the 19×19 full-board mask is all 1s), so they look freely deletable.
**Deleting them destroys both precision and speed**, while a suitable variant gets
both.

### 6.1 Three variants, three results

| Version | How the mask multiply is written | meanCorr | top1 | L1(TV) | nnEval/s |
| --- | --- | --- | --- | --- | --- |
| v3 | Deleted (replaced with Identity) | **0.8105** | 3/7 | — | 455.3 |
| v4 | Kept `Mul(x, InputMask[1,1,19,19])` | 0.9746 | 3/7 | — | 356.5 |
| **v6** | **`Mul(x, const 1.0)` (per-tensor constant)** | **0.9755** | 3/7 | **0.1106** | **420.6** |

### 6.2 Why deleting the mask multiply destroys precision

The mask multiply's output tensor carries **its own int8 encoding**, i.e. a
**quantization/materialization boundary**. After deletion the SNPE converter
eliminates the `Identity` directly, feeds the mish output tensor to the following
Conv, the mish tensor loses its calibrated encoding, and HTP fuses the two — and the
fused path is noticeably less precise.

### 6.3 Why a per-tensor constant multiply gets both

`Mul(x, const 1.0)` also produces a quantization boundary (preserving precision) but
without the `[1,1,19,19]` broadcast overhead (saving 16% of the time).

```python
# Mul(x, InputMask)  ->  Mul(x, const 1.0)
new_nodes.append(helper.make_node("Mul", [other, "fold/one_c"], n.output,
                                  name=n.name + "/cmul"))
```

### 6.4 The InputMask input is still needed

After the mask multiply becomes a constant multiply, `InputMask` is still referenced
by 10 `Add(x, InputMask)` nodes (gpmaskshift, the in-graph normalization bias), so it
**cannot** be removed from the graph inputs. The DLC still has 3 inputs, ordered
**`[InputSpatial, ginputresult, InputMask]`** (by first use in the graph;
`InputMask` is used by gpmaskshift's `Add` and comes last). The quantizer's
`--input_list` column order must align with this.

---

## 7. Mixed precision: precision/speed continuously adjustable

16-bit activations are applied only to the **first N trunk blocks**, allowing a
continuous trade-off between precision and speed.

| Model | meanCorr | top1 | L1(TV) | nnEval/s |
| --- | --- | --- | --- | --- |
| int8 v6 (all 8-bit) | 0.9755 | 53/60 | 0.1106 | **420.6** |
| b0_4 (first 5 blocks 16-bit) | 0.9838 | 52/60 | 0.0840 | 240.1 |
| b0_6 (first 7) | 0.9894 | 55/60 | 0.0742 | 213.5 |
| first9 (first 9) | 0.9894 | 53/60 | 0.0681 | 192.4 |
| **b0_11 (first 12)** | **0.9927** | **57/60** | 0.0613 | 167.9 |
| act16 (all 16-bit) | 0.9955 | 57/60 | 0.0473 | 132.7 |

**Error accumulates mainly in the shallow layers**: giving only the last 3 blocks
16-bit has no effect at all (0.9738); the first 5 blocks gain +0.8 points; the first
12 reach 0.9927.

### 7.1 Three settings (choose by use case)

| Setting | Configuration | meanCorr | nnEval/s | Suitable for |
| --- | --- | --- | --- | --- |
| **Speed first (settled)** | **gpsum16** | **0.9767** | **420.6** | Real-time play |
| Balanced | mix12 (first 12 blocks 16-bit) | 0.9927 | 167.9 | Handicap games / analysis |
| Precision first | act16 (all 16-bit) | 0.9955 | 132.7 | Handicap games / analysis |

Measured speed of `gpsum16` (same-machine benchmark, nnEvals/s):

| Threads | v6 | gpsum16 | Difference |
| --- | --- | --- | --- |
| 1 | 211.4 | 206.3 | -2.4% |
| 2 | 401.1 | 402.8 | +0.4% |
| 3 | 404.0 | 404.0 | 0 |
| 5 | 395.6 | 400.3 | +1.2% |

The 16-bit encoding cost for 10 tensors is within measurement noise and **can be
considered free**.

---

## 8. gpsum16 (the settled approach)

### 8.1 Principle

`gpsum` is the output of `AveragePool(19x19) * 361` (global pooled sum), with an
extremely wide range (block 11 reaches [-97, 3079]) and an 8-bit step of 12.45. After
the in-graph `/361` the error falls to 0.0173, the same order as the gpool output's
own 8-bit step (0.0345) — gpsum's quantization noise dominates the gpool path.
Raised to 16-bit, the error drops to 6.7e-5 (514× smaller than the gpool step).

### 8.2 Steps

```bash
# Prerequisite: the baseline must already have generated the encoding json
ACT_BW=8 python scripts/build_t8pc.py all      # produces b18_taps_c_i8c_encoding.json

# Settled: raise tensors whose names contain gpsum to 16-bit, leave the rest at 8-bit, requantize
python scripts/build_tap_sel16.py gpsum16 gpsum
```

What `build_tap_sel16.py` does:

1. Reads `b18_taps_c_i8c_encoding.json` (the per-tensor encodings dumped by the
   previous step)
2. Changes `bitwidth` to 16 for tensors whose names contain `gpsum`, leaving the rest
3. Requantizes with the same calibration set and outputs `<tag>.dlc`

**Note**: the tap RANGES override forces `bitwidth=8`, so you **cannot** pass
`gpsum,tap` together — raising taps to 16-bit measured bit-identical to gpsum16.

### 8.3 Artifacts and metrics (60-position independent validation set, seed 99)

| Metric | gpsum16 | v6 | Difference |
| --- | --- | --- | --- |
| meanCorr | **0.9767** | 0.9755 | +0.12 |
| top1 | 51/60 | 53/60 | -2 (noise with 60 samples) |
| L1(TV) | **0.1084** | 0.1106 | -2.0% |
| Worst position | **0.8808** | 0.8369 | +0.044 |
| nnEvals/s | 420.6 | 420.6 | 0 |

**Deployment**: `<name>.dlc` and `<name>.bin.gz` must be a same-named pair in the
same directory; deploying only one falls back to Eigen CPU.

---

## 9. Quantizing from scratch (b28 as the example; b18 is the same)

**Why only the full graph works, and why 16-bit is not done — the argument is in
[`Pitfalls.en.md`](Pitfalls.en.md) §3.16 / §3.17; only the recipe is given here.**
Conclusion: all 8-bit, 60 calibration positions.

### 9.1 Full chain (raw weights → deployable dlc)

```bash
# 0) Decompress the raw .bin.gz (the export tool does not accept gzip)
gunzip -c kata1-b28c512nbt-xxx.bin.gz > kata1-b28c512nbt-xxx.bin

# 1) Model file → ONNX
#    Only the engine's built-in dumponnx works. export_model_pytorch.py is for torch
#    checkpoints; feeding it a KataGo model file reports invalid load key, 'k'
#    (see Pitfalls.en.md §3.18)
./build-win/katago.exe dumponnx \
  -model kata1-b28c512nbt-xxx.bin -out b28_orig.onnx -nn-x-len 19 -nn-y-len 19

# 2) ONNX → f32 dlc
python scripts/conv_wrap.py --input_network b28_orig.onnx --output_path b28_f32.dlc \
  -d InputSpatial 1,22,19,19 -d InputMask 1,1,19,19 -d InputGlobal 1,19,1,1 \
  --out_name OutputPolicy --out_name OutputValue --out_name OutputScoreValue \
  --out_name OutputOwnership --out_name OutputPolicyPass

# 3) Quantize (60 calibration positions)
#    Activation calibration MUST use entropy, not min-max:
#    min-max saturates int8 whiteWin to 0.9999; entropy brings it back to a usable range (§13).
qairt-quantizer --input_dlc b28_f32.dlc --output_dlc b28_i8.dlc \
  --input_list <calib.txt> --act_quantizer_calibration entropy \
  --act_quantizer_schema asymmetric --param_quantizer_calibration min-max \
  --param_quantizer_schema asymmetric --apply_algorithms cle \
  --use_per_channel_quantization --target_backend HTP \
  --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 8 --float_bitwidth 32

# 4) Query the model's actual output layer names (varies by model; do not copy b28, see Pitfalls.en.md §3.19)
snpe-dlc-info -i b28_i8.dlc | grep APP_READ | awk -F'|' '{print $3}'

# 5) Write the stub using the queried names (18 fields: structure + layer names + postProcessParams, see §9.8)
```

- Step 3's `--input_list` uses `calib/conv-19x19-60/input_list.txt`. Relative paths
  are resolved against the **process CWD**, so for local runs generate an
  absolute-path version ([`Pitfalls.en.md`](Pitfalls.en.md) §3.20).
- Step 4 is mandatory: b18's pass layer is `linear_pass`, b28's is `linear_pass2`;
  writing it wrong reports `error_code=204` ([`Pitfalls.en.md`](Pitfalls.en.md) §3.19).

### 9.2 One-shot script

```bash
# Works for b18 / b28 (all 8-bit)
FULL_ONNX=<onnx exported by dumponnx> \
MODEL_NAME=<full model name> \
OUT_DIR=<output directory> \
python scripts/build_full18.py plain
```

The script does, in order: `conv_wrap.py` → `qairt-quantizer` → query output layer
names → write the stub. `BASE_ENC` (the mixed-precision baseline encoding) and
`STUB_BASE` (the old stub skeleton) are **not needed** — the stub is now derived
directly from the DLC itself.

When mixed precision is needed, pass a second argument (comma-separated substrings)
and set `BASE_ENC`:

```bash
BASE_ENC=<encoding.json> python scripts/build_full18.py mix "value_head"
```

### 9.3 Reproducibility verification

**Starting from the official `.bin.gz`** (gunzip → `dumponnx` → `build_full18.py`),
compared byte-for-byte with `go/newfolder/3/`:

| Model | ONNX | f32 dlc | i8 dlc (network data) | Stub |
| --- | --- | --- | --- | --- |
| b18 | ✅ same md5 | ✅ same size | ✅ first 26.4 MB identical | ✅ **same md5** |
| b28 | ✅ same md5 | ✅ same size | ✅ first 73.0 MB identical | ✅ **same md5** |

**The DLC's md5 will not be identical, and that is normal**: the tail of a DLC has a
`dlc.metadata` JSON containing a `timestamp` and the absolute `input_list` path,
which differ every run. All differences fall in the metadata region after 92%/94% of
the file, and **the network weights and quantization encodings are byte-identical**.
To judge whether reproduction succeeded, look at the position of the first differing
byte rather than the md5: b18 at 26422936/28712536 (92.0%), b28 at 73026380/77315744
(94.5%), both in the metadata region.

### 9.4 Three easy-to-hit points

1. **Do not add `-skip-scale8` to convnet `dumponnx`.** The official `.bin.gz` for
   b18/b28 has `scale8Applied=true`, and adding it produces a different graph (b18
   105514063 vs 105548950 bytes). `-skip-scale8` is only needed for the tflite route
   (§5).
2. **No HTP offline cache is needed.** The b18/b28 in `go/newfolder/3/` never had
   `snpe-dlc-graph-prepare` run; the engine compiles on the spot at first start
   (about 20 seconds) and then uses the cache. The script skips this step by default;
   set `HTP_PREPARE=1` when needed (it nearly doubles the dlc and requires a
   `hexagon/` skel directory).
3. **`input_list` must use absolute paths.** The quantizer resolves relative paths
   against the process CWD, and calling from another directory reports
   `Netrun failure while generating activations!`. `build_full18.py` now converts to
   absolute paths automatically.

### 9.5 Shortcut when you already have ONNX

```bash
python scripts/build_b28full16.py plain      # no subs argument = all 8-bit
```

### 9.6 Precision metrics (single position vs float ONNX, HTP)

| Variant | policy | ownership | value | score | nnEvals/s |
| --- | --- | --- | --- | --- | --- |
| **All 8-bit (settled)** | 0.9848 | −0.0551 | 0.9973 | 0.9885 | 181.3 |

The comparison table for the 16-bit variants is in [`Pitfalls.en.md`](Pitfalls.en.md)
§3.17 (conclusion: ownership can be fixed to 0.72, but win rate drops 16%, which is
not worth it).

### 9.7 The empty-board truncation problem

`OutputValue`'s encoding ceiling of 3.178 is below the 3.240 measured on the empty
board, so 8-bit truncates the win logit on the empty board. The 60 calibration
positions (including empty board / opening) stretch the range to cover the empty
board, but the output head's range measured unchanged — because the extreme values in
the calibration set did not exceed the original range. Detailed analysis at the end
of [`Pitfalls.en.md`](Pitfalls.en.md) §3.17.

### 9.8 Stub format

The full graph uses a metadata stub (line 5 is **not** `trunk`). It has **18
fields**, one value per line:

```
kata1-b28c512nbt-s13255194368-d5935380940
10008
22
19
3
6
1
1
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
0
20
20
20
20
40
0.25
150
8
```

| Field | Meaning |
| --- | --- |
| 0 | model name (same as the `.dlc`) |
| 1 | modelVersion (10008 for sidecar) |
| 2-7 | channel counts: input / global / value / score / policy / ownership |
| 8 | the 5 output **node** names (not tensor names) |
| 9 | `metaEncoderVersion` (write **0** when there is no InputMeta) |
| 10-17 | `ModelPostProcessParams`: tdScore / scoreMean / scoreStdev / lead / varianceTime / shorttermValueError / shorttermScoreError / outputScaleMultiplier |

**Field 9 must be present** (write `0` even without InputMeta). Omitting it makes
the engine read the post-process parameters starting at field 10 as
`metaEncoderVersion`, and it fails with `model failed to parse
varianceTimeMultiplier`.

**Fields 10-17 must not be omitted.** These values come from the model file and
are written into the ONNX metadata as `katago.postProcess.*` at export time. If
the SNPE backend cannot read them from the stub it falls back to ModelDesc's
defaults (all 1.0), which means:

* `outputScaleMultiplier` should be 8 (the compensation for the scale8 activation
  rescaling, `desc.cpp:2886`); with 1 the policy logits come out 8× too small and
  the softmax is nearly uniform (peak 0.007 instead of 0.30)
* `noResult` rises from 0.0001 to 0.12
* score / lead are off by 20-40×

`scripts/build_full18.py` reads these from the ONNX and writes them into the stub
automatically; for existing stubs use `scripts/stub_add_postprocess.py`.

**Naming**: `<model-name>.dlc` + `<model-name>.bin.gz` as a same-named pair, using
the model's own name, not an invented short name
([`Pitfalls.en.md`](Pitfalls.en.md) §3.21). Distinguish multiple variants with
subdirectories.

---

## 10. TF3 (transformer) uses fp16, not int8

TF3 is a transformer architecture (`kata1-tf3-b11c768`, 11 blocks / 768 dims) and different from the convnet quantization route: **int8 precision is insufficient, so fp16 must be used**.

The reasons and measurements are in [`Pitfalls.en.md`](Pitfalls.en.md) §3.22. Only
the recipe is given here.

### 10.1 Full chain

```bash
# 0) Prerequisite: katago.exe must be a build after the RoPE split-half fix
#    (onnxmodelbuilder.cpp, 2026-12-17). An old exe exports a graph giving only
#    6 nnEvals/s in fp16.
cd <repo> && build-win.bat

# 1) One-shot build (decompress → dumponnx → fp16 dlc → query layer names → write stub)
python scripts/build_tf3_fp16.py /path/to/kata1-tf3-b11c768-xxx.bin.gz
```

The script will:

1. Decompress the `.bin.gz` (`dumponnx` does not accept gzip)
2. `katago.exe dumponnx -transformer-nhwc true` to export ONNX
3. **Count Gather/Split to verify the RoPE fix** (correct values for b11c768:
   Conv 79 / Gather 0 / Split 33; b10c512 has 10 layers, so Conv 73 / Split 30.
   **Gather must be 0**)
4. `snpe-onnx-to-dlc --float_bitwidth 16` to convert to an fp16 dlc
5. Query the 5 output layer names from the dlc (automatically dropping the
   intermediate `linear_pass`, keeping only `linear_pass2`)
6. Write an 8-field stub

### 10.2 Reproducibility verification

**Starting from the official `.bin.gz`** (gunzip → `dumponnx -transformer-nhwc true`
→ `build_tf3_fp16.py`), compared byte-for-byte with
`katago-npu-android/build-tf3/`:

| Model | ONNX | Conv/Gather/Split | dlc | Stub |
| --- | --- | --- | --- | --- |
| b10c512 | 159,105,815 B | 73 / 0 / 30 | same size, **only 13 bytes differ** (at 98.47%) | ✅ **same md5** `ce726d46…` |
| b11c768 | 355,597,311 B | 79 / 0 / 33 | same size, **only 18 bytes differ** (at 99.25%) | ✅ **same md5** `6479901c…` |

All dlc differences fall in the `dlc.metadata` JSON at the end of the file
(timestamp), and **the network weights and fp16 encodings are byte-identical**. Judge
reproduction by the position of the first differing byte, not by md5.

The stub is written with `gzip(mtime=0)`, so the md5 can be exactly identical.

### 10.3 Stub format (TF3-specific)

```
kata1-tf3-b11c768-s12652M-d6659M
8            <- modelVersion (must be < 13)
22           <- numInputChannels
19           <- numInputGlobalChannels
3            <- numValueChannels
6            <- numScoreValueChannels
2            <- numPolicyChannels
1            <- numOwnershipChannels
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

**Two traps**:

1. `modelVersion` must be `< 13`. At `>= 13` the engine tries to read 7
   `postProcessParams`, while a 9-field stub has only 4 channel counts, reporting
   `failed to parse varianceTimeMultiplier`. A stub carrying a native version
   number such as `40017` fails the same way on our engine.
2. The field order is `numValue / numScore / numPolicy / numOwnership`. Another
   common order is `policy / value / score / ownership` (`2 3 6 1`) — the opposite,
   so **do not copy it**.

### 10.4 Measurements (SM8550 / HTP, -v 60 -t 2)

| Version | Conv2d | nnEvals/s | policy corr | value |
| --- | --- | --- | --- | --- |
| **fp16 (after the RoPE fix, settled)** | **79** | **32.40** | **1.00000** | ✅ differs from float by 0.01–0.05 |
| int8 (new engine, per-channel) | 79 | 41.37 | 0.9095 | ❌ garbled |
| int8 (new engine, per-row) | 79 | 41.52 | 0.9614 | ❌ garbled |
| int8 (old engine) | 13 | 18.99 | — | ❌ garbled |
| fp16 (before the RoPE fix) | 13 | 6.15 | 1.00000 | ✅ correct but 5× slower |

**int8 is faster (41.37, +28%) but unusable in precision**: value has only 3 logits,
and a 0.5 error causes a sign inversion. All 11 rescue variants were tried; see
[`Pitfalls.en.md`](Pitfalls.en.md) §3.22.1.

Value comparison (r2 position, float32 baseline `[-0.2568, 0.4460, -9.7097]`):

```
fp16 HTP : [-0.2678, 0.4546, -9.6562]   differs by 0.01-0.05
int8 HTP : [ 1.1542, -0.9767, -9.9441]  first two values inverted
int8 CPU : [-0.2664, 0.4439, -9.9441]   quantization itself is correct
```

Win-rate comparison (r2 position, 300 visits): fp16 HTP `0.7013` vs CPU float
`0.7017`, error **0.0004**.

### 10.5 What not to do

- **Do not use int8 for TF3** — trunk corr 0.698, value completely garbled (§3.22)
- **Do not use an old `katago.exe`** — it exports swap-Gather and fp16 is 5× slower
- **Do not write 40017 as the stub's modelVersion** — the engine fails to parse it
- **Do not copy that other field order** — the two orders are opposite

---

## 11. Other models: M2 / humanv0 / kata9x9

Besides b18/b28/tf3, `go/newfolder/2/` contains three more models. They are
isomorphic to b18/b28 (nbt architecture) but each has its own caveats.

### 11.1 M2 (b28c512nbt, 50×50 version)

`M2-b28c512nbt-s40190750-d164645490.bin.gz`, internal name `Model1-M2-…` (not
starting with `kata1-`). 28 blocks / 512 channels, isomorphic to kata1-b28.

**Key point: a 50×50 DLC supports all boards from 1 to 50**, not just 19–50.

| Layer | Behaviour |
| --- | --- |
| DLC input | Fixed `[1,22,50,50]`; all internal reshapes are 2500 |
| `gtpForceMaxNNSize = true` | `nnXLen = nnYLen = Board::MAX_LEN` (large-board engine = 50) |
| Small boards | Padded into 50×50, with `InputMask` marking the actual board |

Measured (SM8550, large-board engine):

```
Loaded neural net with nnXLen 50 nnYLen 50
= AZ50    (50×50)
= N12     (13×13)
= A5      (9×9)
```

Build:

```bash
# 1) You must export with the large-board exe (build-win is capped at 19×19)
./build-onnx-big/katago.exe dumponnx -model m2.bin -out m2_50.onnx \
    -nn-x-len 50 -nn-y-len 50

# 2) Calibration data must be 50×50: pad the 19×19 data to 50×50 (centred, offset 15)
#    See §11.4 below

# 3) Build the DLC
BOARD=50 CALIB_IL=<50x50 input_list> \
FULL_ONNX=m2_50.onnx OUT_DIR=out MODEL_NAME=M2-b28c512nbt-s40190750-d164645490 \
    python scripts/build_full18.py plain
```

`build_full18.py`'s `BOARD` environment variable controls the input size (default
19).

**Deployment note**: a 50×50 graph needs the **large-board engine**
(`libkatago_large_boards.so`); the standard engine's `Board::MAX_LEN = 19` rejects
it.

### 11.2 humanv0 (b18c384nbt-humanv0, human-profile weights)

`b18c384nbt-humanv0.bin.gz`, version 15 + `metaEncoderVersion = 1`.

**This is the only model with `InputMeta`**: the ONNX has an extra
`InputMeta [1,192,1,1]`, which after three Conv+Softplus+Tanh layers in
`model.sgf_metadata_encoder` is added to `trunk/initmetabias`.

#### humanSLProfile is required

`NNEvaluator::fillRowBufs` (`nneval.cpp:545`):

```cpp
const int rowMetaLen = numInputMetaChannels;
if(rowMetaLen > 0) {
  if(sgfMeta == NULL)
    Global::fatalError("SGFMetadata is required for " + modelName + " but was not provided");
  if(!sgfMeta->initialized)
    Global::fatalError("... Did you specify humanSLProfile=... in katago's config?");
  SGFMetadata::fillMetadataRow(sgfMeta, buf.rowMetaBuf.data(), ...);
  buf.hasRowMeta = true;
}
```

Tiers supported by `SGFMetadata::getProfile()` (`sgfmetadata.cpp:265`):

| Format | Range | Meaning |
| --- | --- | --- |
| `proyear_YYYY` | 1800 – 2023 | Historical / modern professional |
| `rank_Xd` / `rank_Xk` | 9d – 20k | Dan / kyu ranks |
| `preaz_Xd` | 9d – 20k | Pre-AlphaGo |
| `rank_5d_3k` | any two tiers | Different tiers for black and white |

```ini
# gtp.cfg
humanSLProfile = proyear_2020
```

Without it `fillRowBufs` calls `fatalError` directly and model loading fails.

#### Engine side

The SNPE backend originally did not recognise `InputMeta` and failed with
`does not match a KataGo export input`. Now (`snpebackend.cpp`):

- Stage 1 copies meta from `inputBufs[row]->rowMetaBuf` (NNEvaluator has already
  computed it per profile)
- Input binding matches by name `"Meta"`, with the channel count read from the DLC's
  own dims

```cpp
auto& meta = computeHandle->metaBuf;
meta.clear();
if (in->hasRowMeta && !in->rowMetaBuf.empty()) {
    meta.assign(in->rowMetaBuf.begin(), in->rowMetaBuf.end());
}
```

#### Build

```bash
# humanv0 has InputMeta, so calibration data needs 4 columns (mask spatial global meta)
# the meta column must hold the REAL distribution, not all zeros -- see §11.4
python scripts/make_calib_meta.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta
FULL_ONNX=hv0.onnx CALIB_IL=calib/conv-19x19-60-meta/input_list.txt \
OUT_DIR=out MODEL_NAME=b18c384nbt-humanv0 \
    python scripts/build_full18.py plain
```

`build_full18.py` automatically detects `InputMeta` in the ONNX, reads the channel
count (not hardcoded to 192), and writes the 10th stub field
`metaEncoderVersion=1` accordingly.

**Do not fold away the meta encoder** — folding it is equivalent to disabling
metadata conditioning, and the model degrades into an ordinary b18.

### 11.3 kata9x9 (9×9 small board)

`kata9x9-b18c384nbt-20231025.bin.gz`, version 12, 18 blocks / 384 channels.

**Build it for 19×19**, not 9×9.

Reason: the DLC input shape is fixed, and one DLC corresponds to one size. Building
for 19×19 plus `gtpForceMaxNNSize` lets 9/13/17/19 share one graph (padded into
19×19). Building for 9×9 makes it usable only on 9×9.

```bash
./build-win/katago.exe dumponnx -model k9.bin -out k9_19.onnx \
    -nn-x-len 19 -nn-y-len 19
FULL_ONNX=k9_19.onnx OUT_DIR=out MODEL_NAME=kata9x9-b18c384nbt-s6603587840-d252232394 \
    python scripts/build_full18.py plain
```

### 11.4 Calibration data

`calib/conv-19x19-60/` only has the three 19×19 columns (`mask spatial global`).
Two scripts generate what is needed:

**50×50 (M2, etc.)**:

```bash
python scripts/make_calib_board.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-50x50-62 --board 50
```

Pads the 19×19 spatial/mask to 50×50 (**centred**, offset `(50-19)//2 = 15`, matching
the engine's `NNPos::getLoc`), copying global unchanged.

> **Important limitation**: this set is only equivalent to feeding a **small board** into a
> 50×50 DLC (the mask has 361 ones and 2122 zeros). A real 50×50 game is completely
> different — 2500 ones in the mask, stones anywhere — so the activation distribution is off
> by an order of magnitude. Quantising M2 with it leaves `whiteWin` off by 0.4 and
> `whiteLead` off by +18 points. For real 50-board play use `calib/tap-50x50-m2/` (61 real
> positions), see §11.5.

**4 columns (humanv0 and other models with InputMeta)**:

```bash
python scripts/make_calib_meta.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta --channels 192
```

Adds a column of `meta_NNNN.raw` (`[192]` float32). **This column must not be all
zeros.**

`InputMeta` is the only entry point for the human-SL prior: the engine encodes the
`humanSLProfile` rank, time control, date and source into these 192 values, which
`model.sgf_metadata_encoder` then adds into `trunk/initmetabias`. Calibrating on
all zeros collapses that branch's activation range to a degenerate value:

| Calibration data | `InputMeta` encoding range | scale | Consequence |
| --- | --- | --- | --- |
| all zeros (old) | [0, 0.0001] | 3.92e-7 | real values {0,1} clip to the top code at inference; the meta branch outputs a constant |
| real distribution (new) | [-0.996, 1.004] | 7.84e-3 | covers {0,1} and the ±1 cos/sin terms |

The symptom is that **rank has no effect at all**: `kata-raw-human-nn` under
`kata-set-param humanSLProfile rank_9d` and `rank_15k` returns identical values
(measured: the top-5 merely reshuffled by noise).

`make_calib_meta.py` replicates `SGFMetadata::fillMetadataRow`
(`sgfmetadata.cpp:135`) field by field. By default it sweeps 23 profiles covering
9d–20k, `preaz_*` and `proyear_*`, alternating black/white so both the
"player/opponent" encodings are exercised.

The layout is bit-aligned with the engine; a single off-by-one here feeds the meta
branch shifted data:

| Channel | Meaning |
| --- | --- |
| 0 / 1 | player / opponent is human |
| 2 / 3 | player / opponent unranked |
| 4 / 5 | player / opponent rank unknown |
| 6..39 / 40..73 | player / opponent rank prefix one-hot (length = inverse rank) |
| 74 | game unrated (0.5 = unknown) |
| 75..81 | time control one-hot (unknown/none/absolute/simple/byoyomi/canadian/fischer) |
| 82..85 | time constants (0.4·log(main+60)−6.5 and three more) |
| 86 | 0.5·log(boardArea/361) |
| 87..150 | date cos/sin (32 frequencies) |
| 151..166 | source one-hot (16 classes) |
| 167..191 | always 0 |

The script was checked field by field against the engine source. If
`fillMetadataRow` ever changes on the engine side, this table and the script must
be updated together.

**Both at once (50×50 + meta)**: pad first then add meta, or vice versa; the column
order of `input_list.txt` is always `mask spatial global [meta]`.

The column order of `input_list.txt` **cannot be changed** — the quantizer binds
inputs by column order.

### 11.5 A 50-board (M2) model must be calibrated on real 50-board positions

**Bottom line**: a calibration set made by padding 19×19 data to 50×50 only reflects
"small board downcast into a 50×50 DLC". In a real 50-board game `InputMask` is 2500 ones and
any point may hold a stone — a completely different distribution. Measured with the padded
set, the M2 tap model was off by 0.4 in `whiteWin`.

**Collection** (on device, with the *original* model; `KATAGO_DUMP_INPUTS` writes the exact
bytes handed to the DLC, which is what the quantiser needs). Two scripts cover the whole flow:

```bash
# 1) replay script; --random when no 50-board SGF is available
python scripts/make_calib_gtp.py --random 60 --board 50 --out cal50.gtp
#    with SGF records: --sgf-dir ./sgfs50 --board 50 --every 12

# 2) push
adb push cal50.gtp /data/local/tmp/
adb push scripts/collect_calib.sh /data/local/tmp/

# 3) run as root. NN_MAX=1 turns on gtpForceMaxNNSize — without it a 50-board DLC
#    fails with "InputMask expects 2500 elements, engine has 361"
adb shell su -c 'KATAGO_APP=/data/data/com.wenqiugo.app/files/app \
    MODEL_DIR=/data/local/tmp/mm2 \
    MODEL_NAME=M2-b28c512nbt-s40190750-d164645490 NN_MAX=1 \
    sh /data/local/tmp/collect_calib.sh \
    /data/local/tmp/libkatago_large_boards.so /data/local/tmp/cal50.gtp \
    /data/local/tmp/dump'

# 4) pull
adb pull /data/local/tmp/dump/ calib/tap-50x50-m2/
```

Each eval writes `spatial_NNNN.raw` (55000 = 22×50×50), `mask_NNNN.raw` (2500),
`global_NNNN.raw` (19); the tap branch additionally writes `gembed_NNNN.raw`.

> **`dumpCounter` is capped**: one run yields a limited number of positions (about 14 at
> 19×19). To reach ~60, rerun with a different `--seed` and renumber/merge the dump folders.

**The tap-mode `ginputresult` column is `W @ global`** (cTrunk wide), not the 19-wide global.
The tap engine writes `gembed_NNNN.raw` automatically; to derive it from `global_*.raw`:

```bash
python scripts/make_gembed_calib.py \
    --onnx m2_50_ns8.onnx --cal-dir calib/tap-50x50-m2 --out calib/tap-50x50-m2
```

`input_list_c.txt` columns follow the DLC input names, i.e. `mask spatial gembed`.
`calib/tap-50x50-m2/` in this repo is exactly this pipeline's output (61 positions).

**Patch the stub** (`POST_PROCESS` trailing marker, see Pitfalls §3.35):

```bash
python scripts/stub_add_postprocess.py --tap --stub go/newfolder/3/M2-....bin.gz
```

Measured, M2, `boardsize 50`:

| Calibration | whiteWin | whiteLead | scoreSelfplay | policyPass |
| --- | --- | --- | --- | --- |
| 19×19 padded (62) | 0.179 | +9.30 | +75.6 | 0.000716 |
| real 50-board (14) | 0.393 | −1.23 | −4.26 | 0.000005 |
| real 50-board (61) | **0.478** | **−2.86** | −5.08 | 0.000005 |
| original 16-bit full graph (reference) | 0.575 | −8.74 | −3.32 | 0.000459 |

Tap correlation against ORT float (`KATAGO_HEAD_DBG`):

| tap | padded | real 50-board (61) |
| --- | --- | --- |
| conv1p | 0.441 | **0.982** |
| biasg | 0.657 | **0.960** |
| conv1 (value) | 0.905 | **0.981** |

### 11.6 Artifacts for the three models

| Model | dlc | Stub | Inputs |
| --- | --- | --- | --- |
| `M2-b28c512nbt-s40190750-d164645490` | 152,471,576 | 836,206 | 3 (50×50, tap-split) |
| `b18c384nbt-humanv0` | 56,535,752 | 473,799 | 4 (including InputMeta) |
| `kata9x9-b18c384nbt-s6603587840-d252232394` | 55,684,424 | 338,606 | 3 (19×19) |

### 11.7 Engine selection

| Board | Which engine |
| --- | --- |
| ≤19×19 | `libkatago.so` (standard, `Board::MAX_LEN = 19`) |
| 20–50×50 | `libkatago_large_boards.so` (large board, `Board::MAX_LEN = 50`) |

Each release ships 4 files (2 stripped production builds + 2 debug builds):

| File | Size | Purpose |
| --- | --- | --- |
| `libkatago.so` | 8,523,400 | Standard boards (HYBRID: Eigen + LiteRT + SNPE), stripped |
| `libkatago_large_boards.so` | 8,513,848 | 20–50×50 (HYBRID), stripped |
| `katago` | 98,979,792 | Standard boards, **debug build** (symbols kept, for crash backtraces) |
| `katago_large_boards` | 94,495,328 | 20–50×50, **debug build** |

HYBRID already includes the Eigen backend, so a separate CPU-only build is not needed.

M2's 50×50 DLC is used with `libkatago_large_boards.so`; measured correct on
50/13/9×9 boards.

**Where to download**: the engine ships with each versioned release, for example
[`0.3.0`](https://github.com/Fly143/katago-npu-android/releases/tag/0.3.0).
The runtime `runtime.7z` (SNPE/QNN + Hexagon skel) is in the same releases.

For 50-board you additionally need `gtpForceMaxNNSize = true` — otherwise the engine feeds
`nnXLen = 19` and reports `SNPE input 'InputMask' expects 2500 elements, engine has 361`.

---

## 12. Three applicability boundaries of quantized models

Fixed shapes plus fixed-range quantization inevitably bring some "this model is only
valid within this range" limitations.

### 12.1 Small boards: not quantization's fault, one missing config item

A `.dlc` / `.tflite` is a **fixed 19×19 graph** (input `[1,22,19,19]`, all internal
reshapes 361). GTP defaults to `nnXLen = boardXSize`, so with `boardsize 13` the
engine prepares a 13×13=169 input, colliding with the graph's 361:

```
Neural net: SNPE input 'InputMask' expects 361 elements, engine has 169
```

**The fix is an upstream config item**:

```ini
gtpForceMaxNNSize = true    # nnXLen/nnYLen fixed to Board::MAX_LEN, small boards padded to 19×19
```

Measured: after adding it, 13×13 plays normally; `requireExactNNLen` is also set to
false. KataGo expresses board size with the spatial mask (points outside the board
set to 0), and there is **no** board-size field in the global features, so serving
small boards from a 19×19 graph is by-design behaviour.

### 12.2 Very large boards: the current build has a compile-time limit of 19

`COMPILE_MAX_BOARD_LEN` in `cpp/game/board.h` defaults to 19, `Board::MAX_LEN` takes
it, and `NNPos::MAX_BOARD_LEN` and `MAX_NN_POLICY_SIZE` (= area+1) all derive from
it — **all are compile-time constants that cannot be changed at runtime**.

```
? unacceptable size (Board::MAX_LEN is 19, consider increasing and recompiling)
```

Upstream provides two settings for this (`cpp/CMakeLists.txt`):

| Option | Limit | Notes |
| --- | --- | --- |
| default | 19 | — |
| `-DUSE_BIGGER_BOARDS_EXPENSIVE=1` | **50** | 19×19 also becomes slower and uses more memory |
| `-DCOMPILE_MAX_BOARD_LEN=N` | N | Hand-written value |

**So the cost of "supporting 50×50" is that 19×19 also becomes slower and uses more
memory.** In practice you should **compile two engines** (a standard 19×19 version
and a 50×50 large-board version) and choose per scenario.

And engine support ≠ usability: large boards also need a **matching-size accelerator
graph** (a fixed 19×19 dlc cannot hold a 25×25 buffer), plus a **model trained for
large boards**.

**Measured board-size matrix** (fixed 19×19 int8 graph + `20b`):

| boardsize | Without `gtpForceMaxNNSize` | With it |
| --- | --- | --- |
| 9 | ✗ `expects 361, engine has 81` | ✓ plays normally |
| 13 | ✗ `expects 361, engine has 169` | ✓ |
| 17 | ✗ `expects 361, engine has 289` | ✓ |
| 19 | ✓ | ✓ |
| **20 / 21** | ✗ `unacceptable size (MAX_LEN is 19)` | ✗ also rejected (compile-time) |

That is: **any ≤19×19 shares one model** (padded into 19×19); only >19 needs a
recompiled engine and a re-exported graph.

### 12.3 komi: not quantized separately under the tap-split approach

komi is a normalised input: `rowGlobal[5] = selfKomi/20` (`fillRowV7`, /20 from
version 40017; V3-V6 use /15), and `selfKomi` is first clamped to `±(board area+1)`.

**The key difference is in the input contract**:

| Variant | Graph input | komi's quantization path |
| --- | --- | --- |
| Old (full graph) | `InputGlobal[19]` | Quantized directly → the InputGlobal range = the usable komi range |
| **New (tap-split)** | `ginputresult[384]` | Fused via `ginputw` into 384 dimensions → quantized together with the other global channels |

tap-split has **no `InputGlobal` input**, so the old approach's "InputGlobal range =
komi range" and the `--global-fill` fix do not apply.

Measured (current deployed `ginputresult` range `[-1.4628, 1.4514]`, 10 real games ×
4 komi values):

| komi | gIR range | Truncated components | Truncation rate | meanCorr | L1(TV) |
| --- | --- | --- | --- | --- | --- |
| 0.5 | `[-0.35, 0.56]` | 0 | 0% | 0.9621 | 0.1429 |
| 6.5 | `[-1.27, 1.18]` | 0 | 0% | **0.9713** | **0.1219** |
| **7.5** | `[-1.46, 1.36]` | **0** | **0%** | 0.9663 | 0.1276 |
| 8.0 | `[-1.55, 1.46]` | 2/384 | 0.5% | — | — |
| 20.5 | `[-3.91, 3.76]` | 7/384 | 1.8% | 0.9610 | 0.2216 |
| 50.0 | `[-9.60, 9.14]` | 10/384 | 2.6% | — | — |

**komi ≤ 7.5 has zero truncation**; above 8 truncation begins but grows slowly (only
2.6% at komi 50), because `W[:,5]`'s distribution is highly concentrated — only a few
components have a large `|W[:,5]|` (max 3.83, median 0.04), and extreme komi only
affects those few components.

Precision impact: komi 20.5's meanCorr 0.9610 vs 7.5's 0.9663, a difference of 0.005,
matching the 1.8% truncation rate. **No calibration-side compensation is needed.**

**The actual komi resolution** (back-solving from the projection
`k' = (w·(x_q − W·g_other))/(w·w) × 20`):

| Input komi | Equivalent after quantization | Error |
| --- | --- | --- |
| 7.5 | 7.4938 | 0.006 points |
| 7.0 | 6.9928 | 0.007 points |
| 6.5 | 6.4997 | 0.0003 points |

The quantization step is 0.011428, and the most sensitive component has
`|W[:,5]| = 3.83` → **1 step = 0.0596 points**. Komi resolution is about 0.06 points,
an order of magnitude finer than the input side's 0.5 points (the half-integer
constraint).

**A note on the spatial side**: the quantization ranges of InputSpatial/InputMask are
`0..1` (the features are already normalised to this range) and are unaffected by
board size or komi; small-board differences only show up as more zeros in the mask,
still within range.

---

## 13. Directions verified to have no benefit (do not retry)

| Direction | Result |
| --- | --- |
| CLE on/off | **Byte-identical** (0.9755), no effect on this graph |
| Symmetric activation schema | The quantizer fails directly |
| Per-channel tap encoding | The quantizer reports `Invalid bitwidth: 0`; the override format is unsupported |
| bias_bitwidth 32 | Worse (0.8966) |
| weights_bitwidth 16 | HTP reports 3110 for `conv_spatial`; still worse after avoiding it (0.9849) |
| act calibration mse / percentile | Worse (0.8729 / 0.8152) |
| act calibration sqnr / entropy | Worse (0.9462 / 0.9388) |
| Tap output 16-bit | Bit-identical to gpsum16, no measurable effect |
| Single trunk block 16-bit | Block 11 gains only +0.09 points (0.9764) |
| Enlarging the calibration set (660 / 1761 positions) | Worse (0.9547 / 0.9414); under min-max the range is widened |
| In-graph mish (post-mish tap) | SNPE resolves the output name to that layer's **input**, so the post-activation tensor cannot be obtained |
| Deleting gpsum's ×361 / ÷361 | Graph rewrite is numerically equivalent (max\|diff\| 7.6e-6), but worse after quantization (0.9518 → 0.9216) |
| Single-output trunk + engine computes heads on CPU | +0.022 in local verification, but all three cut points on device were below the full graph (0.887 / 0.877 / 0.836 vs 0.910) |
| b60's gpsum normalization | gpsum step fell from 26.4 to 1.42 (18×), but accuracy fell from 0.8835 to 0.8771 |
| b60's DLC route | b60 is the old architecture (Relu version), uses tflite, no DLC |

---

## 14. Deployment

```sh
adb push <name>.tflite  /data/data/<pkg>/files/app/
adb push <name>.bin.gz  /data/data/<pkg>/files/app/
adb shell su 0 chown <uid>:<uid> /data/data/<pkg>/files/app/<name>.*
```

`-model` points at the `.bin.gz`, and the engine automatically finds the same-named
`.tflite` or `.dlc`.

### 14.1 Known limitations

- **Only valid for a full 19×19 board** (mask_sum was folded into the constant 361)
- b40/b60 precision (0.9144/0.8835) is lower than b20; larger models lose more to
  int8 quantization. For higher precision you can use float16 (lossless but about 30%
  slower)
- **16-bit activations run on HTP** but are about 3× slower (`act16` 132.7 vs int8
  420.6); the settled choice is `gpsum16` (raising only the 10 gpsum tensors, with no
  speed change)
- **16-bit weights do not work** (HTP reports 3110 for `conv_spatial`)
- **b60 is the old architecture (Relu version)** — it uses the tflite route, not DLC