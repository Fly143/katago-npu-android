# Architecture

> **Language:** English · [简体中文](architecture.md)

## Contents

- [Why a child process](#why-a-child-process)
- [Full path of one inference](#full-path-of-one-inference)
- [Model dispatch rules](#model-dispatch-rules)
- [Why dlopen + C API instead of static linking](#why-dlopen--c-api-instead-of-static-linking)
- [int8 and quantization](#int8-and-quantization)
- [Symmetry](#symmetry)
- [Source layout](#source-layout)

## Why a child process

The engine runs in a **separate process**; the App talks to it only through
stdin/stdout pipes (GTP protocol). It does not call `libkatago.so` via JNI inside
the App process.

| | Child process (this design) | In-process JNI |
| --- | --- | --- |
| Engine crash | Only the child exits; the UI is unaffected | The whole App crashes |
| Debugging | Read the raw GTP stream straight from the pipe | Dig through logcat |
| Memory | Engine OOM does not drag down the UI | Shares one heap |
| Hot-path cost | 0 cross-boundary calls per eval (all on the far side of the pipe) | 4 JNI round trips per eval |
| Deployment | Swap the engine file; no App rebuild | The engine is part of the App |

The cost: the Kotlin side needs a process manager and a GTP client, and data cannot
be passed as objects — only as text. In return you get crash isolation and
debuggability. For a Go engine that runs heavy computation for a long time, the
trade-off is worth it.

The artifact is a PIE executable renamed to `libkatago.so` and placed in
`lib/arm64-v8a/`: Android only loads native code from the APK's lib directory, and
this name satisfies that constraint without making the runtime treat it as a shared
library to `dlopen`.

## Full path of one inference

```
App ──stdin──> [GTP parse] ──> [MCTS search]
                                  │
                                  ▼
                          nneval.cpp  getOutput()
                                  │
                                  ▼
                     hybridbackend.cpp  dispatch by model shape
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
        NeuralNetLiteRT      NeuralNetSNPE        NeuralNetEigen
        (.tflite)            (.dlc)               (.bin.gz real weights)
              │                   │                   │
        libtensorflowlite.so  libSNPE.so (dlopen)    Eigen templates
              │                   │
        libQnnTFLiteDelegate.so
        libQnnHtp.so + Skel
```

## Model dispatch rules

`detectBackend()` is the single decision point; no other file may duplicate this
ordering:

1. **`.bin.gz` whose decompressed body is valid float32 real weights** → Eigen
2. Same-named `.dlc` exists → SNPE
3. Same-named `.tflite` exists → TFLite (`libtensorflowlite.so` + QNN)
4. None of the above → Eigen

Real weights win — that is upstream semantics: a `.bin.gz` carrying real weights
must not be overridden by a same-named accelerator file. But **file size alone is
not enough** — a stub file (descriptor header only) is also a few MB, and a
misjudgement sends real weights to the wrong backend. The real criterion is
"is the decompressed body a valid float32 array of the length the descriptor
declares"; file size is only a fast filter.

## Why dlopen + C API instead of static linking

The TFLite backend loads the native `libtensorflowlite.so` via `dlopen`, resolves
the TFLite C API with `dlsym` (`TfLiteInterpreter_*` / `TfLiteTensor_*`, etc.) to
build an interpreter, then binds `libQnnTFLiteDelegate.so` for NPU acceleration.
The SNPE backend works the same way (`dlopen libSNPE.so` + `dlsym Snpe_*`).

| | Static link TFLite | dlopen + C API |
| --- | --- | --- |
| External deps | Must ship the TFLite runtime in the build artifact | Runtime libraries stay outside the build artifact |
| Deployment | Changing the model requires recompiling the engine | Swap the runtime library file |
| Symbol isolation | Conflicts with LiteRT (see below) | Loaded on demand, no interference |

dlopen + C API was chosen because Qualcomm's runtime libraries are proprietary and
not distributed with the repository, so they must stay external; and it keeps the
same pattern as the SNPE backend (both resolve their symbol tables at runtime).
The cost is writing buffer management and packing logic yourself — but that had to
be written anyway, since the backend's job is translating upstream's 1094-float
layout into a shape the accelerator accepts.

**The LiteRT backend has been removed**: `libLiteRt.so` carries 207 global
`TfLite*` symbols and cannot coexist with the native `libtensorflowlite.so` in one
process, so only dlopen + C API remains. Full reasoning in
[`building.en.md`](building.en.md) §3.

The artifact is `ELF 64-bit LSB pie executable, ARM aarch64, for Android 33`, and
its `DT_NEEDED` contains only `libz/libm/libdl/libc` — the TFLite and SNPE runtime
libraries are all loaded at runtime.

## int8 and quantization

**int8 is a hard constraint** (int8 throughput on mobile NPUs is significantly
higher than FP16/FP32).

On the TFLite/QNN side there are two forms of int8:

- **Weight-only quantization**: weights int8, compute FP16. Size drops to 1/4,
  compute gain is limited.
- **Full int8**: both weights and activations int8, NPU uses the INT8 MAC array.
  This is what we want.

The tensor interface's element type decides how inputs are written:

- `kTfLiteFloat32` → `memcpy` floats directly
- `kTfLiteInt8` → quantize with that tensor's per-tensor scale/zero_point, then
  `memcpy`

**Never assume inputs are float32.** On a quantized model the input tensors are
often int8, and writing floats produces garbage rather than an error — such a bug
shows up in testing as "the engine runs but plays at zero strength", which is
extremely hard to locate. So the backend reads each input tensor's element type
when creating the handle and dispatches to the matching write path.

KataDroid's tensor **interface** is FLOAT32 with an FP16 kernel; what we need is
full int8. That is a substantive difference, not two ways of saying the same thing.

## Symmetry

Upstream's `SymmetryHelpers::copyOutputsWithSymmetry` applies the inverse of the
8-fold symmetry. The backend performs **no** non-linear activation (policy softmax,
value tanh, ownership sigmoid) — all of it is left to the upstream caller, matching
the Eigen backend's behaviour. The backend only places the raw logits emitted by
the accelerator into the correct positions of the 1094 layout.

Missing symmetry does not crash; it just produces perfectly symmetric wrong moves.
So this part must be cross-validated against `testbackendreference`, not merely
checked for "does it run".

## Source layout

| Path | Description |
| --- | --- |
| `cpp/neuralnet/hybridbackend.{h,cpp}` | Dispatch layer, provides the 18 `NeuralNet::` functions upstream expects |
| `cpp/neuralnet/litertbackend.{h,cpp}` | TFLite backend (`.tflite` → QNN NPU), `dlopen libtensorflowlite.so` at runtime |
| `cpp/neuralnet/snpebackend.{h,cpp}` | SNPE backend (`.dlc` → HTP) |
| `cpp/CMakeLists.txt` | Upstream file, only the `HYBRID` branch and Android byte-order definitions added |
| `scripts/` | Cross-compilation (zero SDK dependency at build time) |
| `docs/upstream/` | Upstream README / Compiling.md snapshots |