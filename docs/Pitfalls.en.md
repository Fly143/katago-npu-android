# Pitfalls and Lessons Learned

> **Language:** English · [简体中文](Pitfalls.md)

Deployment traps, testing-methodology misconceptions, and quantization traps,
ordered by rework cost from highest to lowest.

---

## Contents

- [1. Deployment traps](#1-deployment-traps)
  - [1.1 Reinstalling the App silently breaks three things](#11-reinstalling-the-app-silently-breaks-three-things)
  - [1.2 ADSP_LIBRARY_PATH gets reset](#12-adsp_library_path-gets-reset)
  - [1.3 The working directory must contain a hexagon/ subdirectory](#13-the-working-directory-must-contain-a-hexagon-subdirectory)
  - [1.4 SELinux labels on new directories under files/](#14-selinux-labels-on-new-directories-under-files)
  - [1.5 Release acceptance testing](#15-release-acceptance-testing)
- [2. Testing-methodology misconceptions](#2-testing-methodology-misconceptions)
  - [2.1 Testing with `su <uid>` ≠ the App's real environment](#21-testing-with-su-uid--the-apps-real-environment)
  - [2.2 v/s and nnEval/s are two different metrics](#22-vs-and-nnevals-are-two-different-metrics)
  - [2.3 Looking only at top-1 misleads](#23-looking-only-at-top-1-misleads)
  - [2.4 "Accuracy 1.0000" — always ask which methodology](#24-accuracy-10000--always-ask-which-methodology)
- [3. Quantization traps](#3-quantization-traps)
  - [3.1 Deleting the mask multiply: accuracy drops straight to 0.81 (the costliest trap)](#31-deleting-the-mask-multiply-accuracy-drops-straight-to-081-the-costliest-trap)
  - [3.2 `SetOutputLayers` takes op names, not tensor names](#32-setoutputlayers-takes-op-names-not-tensor-names)
  - [3.3 DLC input order follows "first use in the graph"](#33-dlc-input-order-follows-first-use-in-the-graph)
  - [3.4 Preserved inputs must declare their shapes explicitly](#34-preserved-inputs-must-declare-their-shapes-explicitly)
  - [3.5 The DLC cache is bound to the HTP firmware version](#35-the-dlc-cache-is-bound-to-the-htp-firmware-version)
  - [3.6 The HTP skel path breaks after a reboot](#36-the-htp-skel-path-breaks-after-a-reboot)
  - [3.7 The official stub format is incompatible](#37-the-official-stub-format-is-incompatible)
  - [3.8 The SNPE library version must match](#38-the-snpe-library-version-must-match)
  - [3.9 The exact boundary of 16-bit (do not extrapolate)](#39-the-exact-boundary-of-16-bit-do-not-extrapolate)
  - [3.10 The five traps of direct TF conversion](#310-the-five-traps-of-direct-tf-conversion)
  - [3.11 The direct TF conversion's input_list column order differs](#311-the-direct-tf-conversions-input_list-column-order-differs)
  - [3.12 Collecting calibration data (ginputresult)](#312-collecting-calibration-data-ginputresult)
  - [3.13 A dlc missing the HTP offline cache → device outputs are always the quantization zero point (the costliest trap)](#313-a-dlc-missing-the-htp-offline-cache--device-outputs-are-always-the-quantization-zero-point-the-costliest-trap)
  - [3.14 SNPE runtime id: 2 and 3 must not be mixed](#314-snpe-runtime-id-2-and-3-must-not-be-mixed)
  - [3.15 A stub missing `SNPE_OUTPUT_LAYERS` → only 1 output](#315-a-stub-missing-snpe_output_layers--only-1-output)
  - [3.16 A tap-split graph always outputs zero on HTP (only the full graph works)](#316-a-tap-split-graph-always-outputs-zero-on-htp-only-the-full-graph-works)
  - [3.17 value/ownership precision loss under int8; partial 16-bit collapses, full 16-bit works](#317-valueownership-precision-loss-under-int8-partial-16-bit-collapses-full-16-bit-works)
  - [3.18 Quantizing from scratch: raw weights → ONNX only via `katago dumponnx`](#318-quantizing-from-scratch-raw-weights--onnx-only-via-katago-dumponnx)
  - [3.19 The pass head's layer name varies by model](#319-the-pass-heads-layer-name-varies-by-model)
  - [3.20 `qairt-quantizer --input_list` resolves relative paths against the CWD](#320-qairt-quantizer---input_list-resolves-relative-paths-against-the-cwd)
  - [3.21 Artifact naming must match the model's own name](#321-artifact-naming-must-match-the-models-own-name)
  - [3.22 TF3 (transformer) must use fp16 — int8 precision is insufficient](#322-tf3-transformer-must-use-fp16--int8-precision-is-insufficient)
    - [3.22.1 Why mixed precision / calibration cannot rescue int8](#3221-why-mixed-precision--calibration-cannot-rescue-int8)
    - [3.22.2 Locating by block: error accumulates linearly](#3222-locating-by-block-error-accumulates-linearly)
    - [3.22.3 The mathematical limit: dynamic range vs 8-bit resolution](#3223-the-mathematical-limit-dynamic-range-vs-8-bit-resolution)
    - [3.22.4 Why convnets work and transformers don't](#3224-why-convnets-work-and-transformers-dont)
    - [3.22.5 Conclusion](#3225-conclusion)
  - [3.23 Traps on the tflite route (b10/b15/b20/b40/b60)](#323-traps-on-the-tflite-route-b10b15b20b40b60)
    - [3.23.1 b20's InputGlobal must be flattened first](#3231-b20s-inputglobal-must-be-flattened-first)
    - [3.23.2 Do not manually convert ginputw's Gemm to Conv](#3232-do-not-manually-convert-ginputws-gemm-to-conv)
    - [3.23.3 Quantization must use a representative dataset](#3233-quantization-must-use-a-representative-dataset)
    - [3.23.4 Do not add `_experimental_disable_per_channel`](#3234-do-not-add-_experimental_disable_per_channel)
    - [3.23.5 The output order must be 3,1,4,2,0](#3235-the-output-order-must-be-31420)
    - [3.23.6 onnx2tf must be given `-osd`](#3236-onnx2tf-must-be-given--osd)
    - [3.23.7 Dead nodes left by fold_norm are harmless](#3237-dead-nodes-left-by-fold_norm-are-harmless)
    - [3.23.8 The stub's gzip bytes not matching is normal](#3238-the-stubs-gzip-bytes-not-matching-is-normal)
  - [3.24 Traps for special models (M2 / humanv0 / kata9x9)](#324-traps-for-special-models-m2--humanv0--kata9x9)
  - [3.25 A stub without ModelPostProcessParams → flat policy, inflated noResult](#325-a-stub-without-modelpostprocessparams--flat-policy-inflated-noresult)
  - [3.26 TAP_POST_ACT disagrees with the cut point → value outputs [0,0,1]](#326-tap_post_act-disagrees-with-the-cut-point--value-outputs-001)
  - [3.27 Replaced the .dlc but output is bit-identical — dlc.cache](#327-replaced-the-dlc-but-output-is-bit-identical--dlccache)
    - [3.24.1 A 50×50 DLC needs the large-board engine](#3241-a-5050-dlc-needs-the-large-board-engine)
    - [3.24.2 A 50×50 DLC supports all boards from 1 to 50](#3242-a-5050-dlc-supports-all-boards-from-1-to-50)
    - [3.24.3 50×50 calibration data must be built separately](#3243-5050-calibration-data-must-be-built-separately)
    - [3.24.4 humanv0 requires humanSLProfile](#3244-humanv0-requires-humanslprofile)
    - [3.24.5 Do not fold away humanv0's meta encoder](#3245-do-not-fold-away-humanv0s-meta-encoder)
    - [3.24.6 kata9x9 must be built for 19×19](#3246-kata9x9-must-be-built-for-1919)
    - [3.24.7 Match the large-board DLC with the large-board engine](#3247-match-the-large-board-dlc-with-the-large-board-engine)
- [4. Directions measured to have no benefit (do not retry)](#4-directions-measured-to-have-no-benefit-do-not-retry)
- [5. Breakdown of precision loss](#5-breakdown-of-precision-loss)
- [6. fp16 speed work log (transformer family)](#6-fp16-speed-work-log-transformer-family)
  - [6.1 Variable elimination](#61-variable-elimination)
  - [6.2 Two structural fixes](#62-two-structural-fixes)
  - [6.3 Per-layer profiling](#63-per-layer-profiling)
  - [6.4 Next steps](#64-next-steps)

## 1. Deployment traps

### 1.1 Reinstalling the App silently breaks three things

After reinstalling the App the engine suddenly cannot use SNPE/QNN. Investigation
shows **three independent problems stacked together**, and the first two both
report "skel load failed", which makes misdiagnosis easy:

| Change | Symptom | Fix |
| --- | --- | --- |
| UID changed | Files pushed under `files/` have the wrong owner; the App cannot read them | The script must **look up** `stat -c %u:%g <appdir>` dynamically; never hardcode the UID |
| `files/app/hexagon/` only has the QNN skel left | `libSnpeHtpV73Skel.so` is gone | Restore the SNPE skel |
| `gtp.cfg` was reset | `gtpForceMaxNNSize` is lost; small boards crash again | Rewrite it after reinstalling |

### 1.2 ADSP_LIBRARY_PATH gets reset

In the HYBRID build `ADSP_LIBRARY_PATH` gets **reset**. Observed log order (same
process):

```
line 2  HYBRID: ADSP_LIBRARY_PATH = /data/data/<pkg>/files/app/hexagon  (set by us)
line 5  SNPE: incoming ADSP_LIBRARY_PATH = ;/system/lib/rfsa/adsp;...    (reverted two lines later)
```

The cause: LiteRT/QNN's `globalInitialize()` triggers a **one-time FastRPC
initialization** when it is `dlopen`ed. That initialization reads
`ADSP_LIBRARY_PATH` and then **rewrites the variable to the platform default**.
After that, the SNPE backend setting it again is too late — the DSP can never find
the skel (`loadRemoteSymbols failed with err 4000`).

**Handling** (`hybridbackend.cpp`):
- `resolveHexagonDir()` derives the App's hexagon directory **from its own library
  path first** (`/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so` →
  `/data/data/<pkg>/files/app/hexagon`)
- A `__attribute__((constructor))` sets it once **before main**
- `globalInitialize()` **restores it once more** after LiteRT and before SNPE

### 1.3 The working directory must contain a hexagon/ subdirectory

**Symptom**:
```
No backend could validate Op=model.conv_spatial Type=Conv2d error code=3110
SNPE: Build -> FAIL
```

**Root cause**: the engine does not only look at `ADSP_LIBRARY_PATH` — it **also
looks for a `hexagon/` subdirectory under the cwd (current working directory)**.
Without `hexagon/` in that directory, skel loading fails.

| Directory | hexagon/ under cwd | Result |
| --- | --- | --- |
| `/data/local/tmp/bench/` | yes | `Build -> OK` |
| `/data/local/tmp/n1/` | no | `Build -> FAIL` |

**This is neither a model problem nor an environment problem** — the same DLC and
the same bin.gz give different results in different directories.

**Solution**:
```sh
ln -s /data/local/tmp/bench/hexagon <working dir>/hexagon
```

### 1.4 SELinux labels on new directories under files/

New directories created under `files/` lack the App's MLS categories (the App's own
are `app_data_file:s0:c134,c257,c512,c768`; new ones get `s0`), and `restorecon`
cannot repair them.

**Such files should be created by the App itself**, or use `chcon` to copy the
App's full context.

### 1.5 Release acceptance testing

The engine must be **self-contained** or **fully provided for by the App**; it must
not depend on "some skel happening to exist on the user's device".

**Acceptance testing that must be done before release**: run the full regression on
a **clean-install** device (reinstall → deploy → actual games), because an
environment that "looks fine" on a development machine has usually been modified by
hand.

---

## 2. Testing-methodology misconceptions

### 2.1 Testing with `su <uid>` ≠ the App's real environment

When investigating "why can't the dlc load", an engine started with
`su <AppUid>` reports thousands of
`library "libcdsprpc.so" not found ... in namespace (default)` plus skel err4000.
**These failures are caused by the testing method itself**:

- `libcdsprpc.so` (the FastRPC client) **is already** in
  `/vendor/etc/public.libraries.txt`, and a real App's linker namespace can access
  it by name
- A process spawned by `su <uid>` does not use the App's classloader namespace: it
  cannot find vendor public libraries by name, and even the absolute path
  `/vendor/lib64/...` is rejected
- The same binary and the same model produce a screen full of errors under `su`
  while running perfectly in the App

**Testing protocol**:
- To verify "will the App break", you must **operate inside the App**; `su <uid>`
  can only verify the engine's own logic
- First load needs 1–2 minutes reserved for HTP compilation; avoid misjudging
  "compiling" as "hung"
- The App's lib directory (`/data/app/...`) is writable by root but **lost on
  reinstall**

### 2.2 v/s and nnEval/s are two different metrics

- **`v/s` includes cache reuse**, so `visits ÷ NN rows` for the same move varies
  with the position (1.88 → 5.43). So v/s fluctuation **is not a speed change** —
  it is a cache-hit-rate change.
- **`NN evals/s` is the hardware metric** and stably reflects NPU throughput.

Comparisons must use the same metric.

### 2.3 Looking only at top-1 misleads

On the 7-position set the `mid` variant scored best at 0.9413; on 60 positions it
scored only 0.9547. **Any "better" conclusion must first be reproduced on 60
positions.**

### 2.4 "Accuracy 1.0000" — always ask which methodology

The meanCorr values in [`Quantization.en.md`](Quantization.en.md) have **two
completely different sources**, and mixing them yields opposite conclusions:

| Methodology | How it is measured | What it proves |
| --- | --- | --- |
| **PC side** | ORT on PC vs the engine's `kata-raw-nn` | The conversion chain (cutting / folding / quantization) introduced no error |
| **Device side** | Engine on device dumps policy vs ORT float32 | Conversion + HTP execution are correct as a whole |

**Counter-example (2026-12-22, b28)**: the same dlc scored `meanCorr 1.0000` on the
PC side, while on the device all three tap outputs were constantly the quantization
zero point and winrate was constantly 0 (root cause in §3.13).

**Rule**: any accuracy report must state "(PC side)" or "(device side)". When you
see "end-to-end 1.0000", first confirm it was measured on device — much historical
data is actually PC-side comparison that was simply called end-to-end.

---

## 3. Quantization traps

### 3.1 Deleting the mask multiply: accuracy drops straight to 0.81 (the costliest trap)

All 114 `Mul(x, InputMask)` nodes in the graph were deleted on the reasoning that
"the mask is always 1, so multiplying is pointless". The 60-position meanCorr fell
from **0.9746 to 0.8105**.

**Root cause**: the `Mul` output tensor is an **independently encoded materialized
boundary** in the quantized graph. After deleting it, SNPE eliminates the
`Identity`, the mish tensor loses its own int8 encoding and gets fused by HTP into
the neighbouring op, and the activation range is recalibrated — accuracy drops with
it. **It is not redundant computation; it is a quantization boundary.**

The correct fix is not deletion but replacing the broadcast with a per-tensor
constant:

```python
# Mul(x, InputMask) -> Mul(x, const 1.0)
# Keep the quantization boundary, remove the [1,1,19,19] broadcast
if n.op_type == "Mul" and (n.input[0] == "InputMask" or n.input[1] == "InputMask"):
    other = n.input[1] if n.input[0] == "InputMask" else n.input[0]
    new_nodes.append(helper.make_node("Mul", [other, "fold/one_c"], n.output,
                                      name=n.name + "/cmul"))
```

Three variants measured:

| Variant | meanCorr | nnEval/s |
| --- | --- | --- |
| Delete the mask multiply | 0.8105 | 455.3 |
| Keep the broadcast mask multiply | 0.9755 | 361.6 |
| **Replace with `Mul(x, const 1.0)`** | **0.9755** | **420.6** |

Note that `InputMask` **cannot** be removed from the graph inputs — another 10
`Add(x, InputMask)` nodes (gpmaskshift) still reference it.

### 3.2 `SetOutputLayers` takes op names, not tensor names

Passing a tensor name (e.g. `OutputPolicy`) to SNPE's `SetOutputLayers` does not
error — it **silently returns that tensor's input**, so what you read is the value
before mish, and accuracy drops by several points for no apparent reason. You must
pass **op names**.

How to find op names:

```bash
qairt-dlc-info -i model.dlc
# Look for the APP_READ lines; column 2 is the op name
```

### 3.3 DLC input order follows "first use in the graph"

`snpe-onnx-to-dlc` reorders the inputs. The column order of `--input_list` must
match the DLC's actual order, otherwise data is fed to the wrong channels and
accuracy drops inexplicably. Print the actual order with `qairt-dlc-info` and align
to it.

### 3.4 Preserved inputs must declare their shapes explicitly

If the folding script preserves an input without giving its shape, the converter
infers a default shape, causing the later `Add(x, InputMask)` broadcast to be
misaligned. Preserve as many inputs as you declare shapes for.

### 3.5 The DLC cache is bound to the HTP firmware version

After a device reboot **all** models suddenly report error 3110, including ones
that previously worked. The cause: `<dlc>.cache` is a product of the previous
firmware compilation. Fix:

```bash
rm -f <model>.dlc.cache
```

### 3.6 The HTP skel path breaks after a reboot

After a reboot the App's bundled hexagon skel no longer matches the firmware, so
`ADSP_LIBRARY_PATH` must include the system paths:

```
ADSP_LIBRARY_PATH = nativeLib ; HOME/hexagon ; /system/lib/rfsa/adsp ; /system/vendor/lib/rfsa/adsp ; /dsp
```

### 3.7 The official stub format is incompatible

The official release `.bin.gz` is a full model file, but its line structure differs
from this engine's:

| Line | Official | This engine |
| --- | --- | --- |
| 0-3 | name / version / inCh / globCh | same |
| 4-10 | postProcessParams (7 float lines) | **trunk** |
| 11 | trunk | 18 (block count) |
| 18 | `model.linear_global` | `ginputw` |

**Three-step correction**:
1. Delete lines 4-10 (7 postProcessParams lines)
2. `model.linear_global` → `ginputw` (same format)
3. Append `SNPE_OUTPUT_LAYERS=<node names,...>` at the end

`build_full18.py` automates all three steps.

### 3.8 The SNPE library version must match

**Symptom**: `SNPE: DlContainer_OpenBuffer -> FAIL` → `SNPE load failed` → falls
back to Eigen.

**Root cause**: the `libSNPE.so` version does not match the converter version that
produced the DLC.

| Library | Size | Result |
| --- | --- | --- |
| SNPE 2.39 | 18.5 MB | FAIL |
| **SNPE 2.51** | 27.5 MB | OK |

`14001: Failed to parse platform config` has the same root cause.

### 3.9 The exact boundary of 16-bit (do not extrapolate)

**Precise statement**:

1. **16-bit activations run on HTP** — they are just slow (`act16` measured 132.7
   nnEvals/s, 0.32× the int8 figure of 420.6)
2. **16-bit weights do not work** — HTP reports 3110 for `conv_spatial`
3. **b60 is the old architecture (Relu version) and uses the tflite route** — no
   DLC. b60's 16-bit attempt is rejected (`UFIXED_POINT_16` input validation
   failure), but that is a 16-bit problem, not a problem with b60's DLC itself
4. **The settled choice is `gpsum16`** — only the 10 `gpsum` tensors are raised to
   16-bit; speed 420.6 is within noise of int8, accuracy 0.9755 → 0.9767

**Measured record**:

| Attempt | Result |
| --- | --- |
| `--act_bitwidth 16` (b18) | Runs, 132.7 nnEvals/s |
| `--weights_bitwidth 16` | Fails: `No backend could validate Op=conv_spatial` |
| b60 (Relu architecture) | Uses tflite, no DLC |

**Do not write "16-bit only runs on CPU"** — that is a conclusion from the single
b60 scenario.

---

### 3.10 The five traps of direct TF conversion

ONNX → TF → DLC is 0.18 more accurate than ONNX → DLC, but there are five traps in
between.

**Trap 1: saved_model's graph_def is empty**

The saved_model generated by onnx2tf wraps the computation in `FunctionDef`s, so
`graph_def` is left with only 249 `Placeholder`s. QAIRT reads only `graph_def` and
cannot see the compute nodes.

```python
# Wrong: graph_def has only Placeholders
gd = sig.graph.as_graph_def()          # 249 nodes, 245 Placeholders

# Right: expand FunctionDef
frozen = convert_to_constants.convert_variables_to_constants_v2(sig)
gd = frozen.graph.as_graph_def()       # 1656 nodes, all computation present
```

**Trap 2: QAIRT does not support Softplus**

The standard decomposition of Mish is `Softplus(x) -> Tanh`, but QAIRT's TF
converter does not recognise `Softplus`:

```
ERROR_TF_LAYER_NO_INPUT_FOUND: Tanh layer .../Tanh requires at least one input layer
```

Rewrite it as `Log(1 + Exp(x))` (114 nodes).

**Trap 3: input node name casing**

onnx2tf generates lowercase (`inputspatial`), while the engine expects
`InputSpatial`/`InputMask`:

```
Neural net: SNPE input layer 'inputmask:0' does not match a KataGo export input
```

**Trap 4: biasg's Conv name is lost**

onnx2tf names `biasg`'s Conv `tf.nn.convolution_N`, while the engine identifies it
by `conv1g`:

```
SNPE: cannot identify the three tap outputs by name
```

**Key point**: `--out_node` must point at the **actual compute node** (Conv2D), not
`Identity` or `output/_24x` — QAIRT fuses `biasg`'s Add into the preceding Conv2D,
and the output name comes from the Conv2D.

Reverse lookup: `Identity_1` -> `biasg/bias/921/Add` -> `multiply_541/Mul` -> `convolution_120`.

**Trap 5: the Func/ namespace prefix**

Nodes produced by `convert_variables_to_constants_v2` carry a `Func/` prefix,
breaking references:

```
ValueError: Node 'PartitionedCall/model/tf.math.tanh/Tanh': Unknown input node
```

Stripping the prefix fixes it.

### 3.11 The direct TF conversion's input_list column order differs

ONNX route: `spatial gembed mask`
**TF route: `spatial mask gembed`**

A wrong column order reports:

```
populateInputTensorFromFiles failed for input tensor with name inputmask_0
```

### 3.12 Collecting calibration data (ginputresult)

**Problem**: `KATAGO_DUMP_INPUTS` dumps `global` (19 dimensions) by default, but the
DLC's `ginputresult` input needs `cTrunk` dimensions (b18=384, b28=512).

**Fix**: the engine detects the `cTrunk` input when dumping, computes
`computeGlobalEmbedding` directly, and dumps `gembed` (in `cTrunk` dimensions).

**Collection steps**:

```bash
# 1. The device has the DLC + stub (the stub must contain the ginputw block)
# 2. Run self-play and dump inputs
export KATAGO_DUMP_INPUTS=/data/local/tmp/cal
export KATAGO_SNPE_OUTPUT_LAYERS="<three output layer names>"
./katago gtp -model m.bin.gz -config gtp.cfg < gtp.txt

# 3. Pull
adb pull /data/local/tmp/cal ./calib

# 4. Generate input_list (order: spatial mask gembed)
```

**Key point**: the stub must have a `ginputw` block (`19 × cTrunk`). `make_stub.py`
does **not** generate `ginputw` for the nbt format (b18/b28); it must be added by
hand (extracted from the ONNX's `model.linear_global.W`).

**Verification**: `cTrunk` must match (b18=384, b28=512), otherwise the engine takes
the `Global` branch (feeding 19 dimensions) and the DLC receives wrong data.

### 3.13 A dlc missing the HTP offline cache → device outputs are always the quantization zero point (the costliest trap)

**Symptom**: the model loads, `Build -> OK`, `I/O layers: 3 in, 3 out` all normal,
but **all three tap outputs are the quantization zero point**:

```
SNPE-DUMP layer=PartitionedCall/OUTG1:0 rawbytes=128,128,128,... converted=0.0000
  STATS n=23104 min=0.0000 max=0.0000 mean=0.0000 std=0.0000
SNPE-DUMP layer=PartitionedCall/OUTP1:0 rawbytes=185,185,185,...
SNPE-DUMP layer=PartitionedCall/OUTV1:0 rawbytes=135,135,135,...
```

`winrate` is constantly `0.000000`, and `policy` is uniform (0.00277 per point).
128 / 185 / 135 are the quantization zero points of the three outputs
(`stepFor0`), i.e. "the computation is literally 0".

**Root cause**: a dlc produced by `qairt-quantizer` contains only quantization
parameters and **no HTP offline cache**. `Snpe_DlContainer_Open` succeeds and
`Build` returns OK, but at HTP execution the graph has no corresponding offline
compilation product, and the results are written back as zero points.

**Log signature** (two lines; missing either one makes misdiagnosis easy):

```
SNPE: ValidateCache -> FAIL
SNPE: ErrorCodeGetLastErrorCode -> 1700 (0x6a4)
   error_message=Memory Corruption detected. Backend interface function pointer is NULL
[E/SNPE-DebugLog] [USER_ERROR:DNN_RUNTIME] QnnDsp <E> unexpected GraphHtpSettings option 66
SNPE: Build -> OK          <- still OK, extremely misleading
```

**Fix**: add one step after quantization

```bash
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 --set_output_layers <each output node>
```

`--htp_socs` must match the device SoC (SM8550→`sm8550`/v73, SM8850→`sm8850`/v81).
The artifact roughly doubles in size (b28: 77 MB → 152 MB), and `strings` finds
`sm8550` / `vtcm`.

**Misdiagnosis lessons (actually hit this time)**:

1. **Seeing `Build -> OK` first and assuming all is well** — it really is OK, but
   the output is zero. You must look at `STATS` min/max.
2. **Only checking quantization accuracy** — PC-side ORT comparison gave `1.0000`,
   which says nothing about whether the device can run it (see the methodology note
   in [`Quantization.en.md`](Quantization.en.md) §0.1.2).
3. **Suspecting the model/weights are broken** — the same dlc run with the CPU
   runtime (`KATAGO_SNPE_CPU=1`) gives completely normal values, proving both the
   graph and the weights are fine; it is purely a missing HTP cache.
4. **Suspecting the skel version** — swapping v73/v81 skels changes nothing.

**A/B comparison method** (most useful when locating):

```bash
# CPU runtime: values normal -> graph and weights are fine
export KATAGO_SNPE_CPU=1

# HTP only: values zero -> the problem is in the HTP path
export KATA_SNPE_RUNTIMES=3
```

### 3.14 SNPE runtime id: 2 is HTP, 3 is GPU16

`RuntimeListAdd(n)` takes an SNPE runtime id. Measured on this device with
SNPE 2.51:

| `RuntimeListAdd(n)` | Actual target |
| --- | --- |
| `0` | CPU |
| `1` | GPU |
| **`2`** | **`HTP_V73_SM8550_8MB` (the real HTP)** |
| `3` | `GPU16_A740` (GPU fp16, **not** HTP) |

**A misdiagnosis on 2026-12-22 set this to 3**: b28 tap-split output all zeros on 2,
and switching to 3 fixed it. But 3 produced correct values because it ran on the
**GPU**, not because 3 is HTP. The real cause of the zeros on 2 was a **dlc missing
the HTP offline cache** (see §3.13); after running `snpe-dlc-graph-prepare`, 2 works
normally.

**Conclusion**: `kRtDsp = 2` (`snpebackend.cpp:113`). The `kRuntimeDsp=3` in
`snpeapi.h` does not hold for SNPE 2.51 on this device — trust the logs.
Diagnostic: the log shows `RuntimeListAdd(2)` or `(3)`, which is directly
distinguishable.

### 3.15 A stub missing `SNPE_OUTPUT_LAYERS` → only 1 output

**Symptom**:

```
SNPE: SetOutputLayers -> skipped (no output layer names)
SNPE: I/O layers: 3 in, 1 out
ERROR: no policy tensor among 1 output(s) (sizes: 46208)
```

**Root cause**: the `.bin.gz` has no `SNPE_OUTPUT_LAYERS=` line at the end. The
engine therefore skips `SetOutputLayers` in `snpebackend.cpp`, and SNPE exposes only
the graph's first output (`PartitionedCall/OUTV1:0`, 128 channels = 46208
elements). The engine cannot find the policy tensor by element count (it expects
`area*cTrunk = 361*512 = 184832`) and throws.

**Fix**: append to the end of the stub (must be **node names**, not tensor names,
otherwise error 204)

```
SNPE_OUTPUT_LAYERS=PartitionedCall/OUTP1,PartitionedCall/OUTG1,PartitionedCall/OUTV1
```

**Note**: `write_stub()` in `make_stub.py` / `build_full18.py` writes this line
automatically; stubs copied from elsewhere must be checked by hand.

---

### 3.16 A tap-split graph always outputs zero on HTP (only the full graph works)

**Symptom**: b28's tap-split dlc (3 outputs: `OUTP1`/`OUTG1` with 23104 elements
each, `OUTV1` with 46208) outputs correctly on GPU, but after switching to HTP
(runtime=2):

```
SNPE: Build -> OK
QnnHtpGraph_execute done. status 0x0     <- the graph really did execute
STATS n=23104 min=0.0000 max=0.0000 mean=0.0000
```

All three outputs are the quantization zero point. Running the same dlc directly on
device with `snpe-net-run --use_dsp` gives the same result (`uniq 3`, not a valid
distribution), so it is not an engine problem.

**With the same quantization data, the same device, and the same runtime**, switching
to the full graph (head inside the graph, 5 outputs: 361/722/2/6/3 elements) works
perfectly.

**Conclusion**: HTP has a problem with **multi-channel outputs with large element
counts** (23104 = 361×64, 46208 = 361×128). The full graph's largest output is only
722 elements, and all are fine. So b28 must use the full graph, not tap-split.

**Dead ends walked down during investigation** (all verified ineffective; do not
retry):

| Attempt | Result |
| --- | --- |
| Delete `.cache` and let the device compile at runtime | Still all zero |
| `--htp_socs sm8550` / `--htp_archs v73` / `--vtcm_override 8` | Still all zero |
| Swap `libhta_hexagon_runtime_snpe.so` (aqeng version) | Still all zero |
| Complete `/vendor/lib/rfsa/adsp` in `ADSP_LIBRARY_PATH` | Still all zero |
| Add hexagon to `LD_LIBRARY_PATH` (fixes skel symbols) | skel loads, output still all zero |

---

### 3.17 value/ownership precision loss under int8; partial 16-bit collapses, full 16-bit works

**Symptom**: on HTP the full graph's policy / value / score are all correct (corr
0.985 / 0.997 / 0.989), but **ownership is completely uncorrelated** (corr
−0.055). Comparing against float ONNX:

| Tensor | float mean/std | HTP | CPU runtime |
| --- | --- | --- | --- |
| ownership | 0.032 / 0.060 | **0.135 / 0.082** | 0.039 / 0.057 |

HTP's ownership is uniformly +0.10 too high, with only 19 discrete values
(quantization step 0.0307), forming blocky noise spatially.

**Root cause**: the value head's v1 branch has too large a dynamic range, and the
int8 step size eats ownership's significant bits. Measured (`snpe-dlc-info`):

| Tensor | 8-bit encoding range | Step |
| --- | --- | --- |
| `model.value_head.bias1/bias/1469` (conv1 fused BN output) | −48.77 … 50.73 | **0.390** |
| `model.value_head.act1/1472` | −0.399 … 50.47 | **0.199** |
| `model.value_head/v1/mask/1473` | −0.399 … 50.47 | **0.199** |

`conv1`'s output **measured** ±50 on the calibration set (p99.9 ≈ 28…33, not
outliers), so min-max calibration gives a 0.39 step. Ownership is a 128-channel
1×1 convolution whose 8 largest weight channels are ±0.2…±1.0; a 0.39 input error
amplifies directly into a 0.1…0.3 output error.

**Why the value head looks fine**: value goes `v1/mask → gpsum → gpmean`, which is a
**spatial average**, and per-element errors cancel in the average. Ownership does
not average, so only it deviates.

**But "correlation" is a metric that lies** — see the win-rate comparison below.

**Fix attempt**: raise the v1 branch to 16-bit (give these tensors `bitwidth: 16` in
`--quantization_overrides`). Correlation did go up:

| Variant | policy | ownership | value | score | nnEvals/s |
| --- | --- | --- | --- | --- | --- |
| All 8-bit | 0.9848 | −0.0551 | 0.9973 | 0.9885 | 181.3 |
| v1 branch 16-bit (4) | 0.9841 | 0.7191 | 0.9993 | 0.9339 | 180.1 |
| v1 + gp branches 16-bit (10) | 0.9841 | 0.7191 | 0.9935 | 0.9661 | 180.1 |
| Entire value head 16-bit (14) | 0.9841 | 0.7191 | 0.8432 | 0.6440 | — |

**But the win-rate comparison broke it** (empty board, komi 7.5, Chinese rules, 800
visits, `analysis` command):

| Variant | winrate (black) | scoreLead (black) | Baseline = CPU runtime |
| --- | --- | --- | --- |
| CPU runtime (float) | **0.3403** | −0.840 | — |
| All 8-bit | **0.3385** | −1.164 | winrate error −0.2% |
| v1 branch 16-bit (4) | 0.1714 | −3.376 | winrate error **−17%** |
| v1 + gp branches 16-bit (10) | 0.1773 | −1.416 | winrate error **−16%** |

**Conclusion: do not use 16-bit to fix ownership.** A correlation of 0.72 masks a
−16% win rate — the value head's logit is systematically suppressed (empty-board
win logit: float 2.467, 8-bit 3.178, 16-bit 1.408), and winrate is a non-linear
function of the logit, so a 0.5 logit error is a ten-plus percentage-point win-rate
error.

**Every attempt above has one thing in common: partial 16-bit, and all of them fail.**

The reason is that HTP forces 8-bit output on any operator whose **input** is 8-bit —
`bitwidth: 16` in `--quantization_overrides` is encoding metadata only, and the actual
computation is still bounded by the upstream input width. So mixed precision gives the
value head no precision gain, and the intermediate requantization adds extra error.
That is also why "correlation went up while win rate collapsed".

**Full 16-bit activations are a different matter** (`--act_bitwidth 16`, everything up
at once). SM8550, b18, same 6-stone position, `kata-raw-nn 0`:

| Variant | whiteWin | whiteLead | varTimeLeft | policy max |
| --- | --- | --- | --- | --- |
| Device float DLC | 0.6226 | 1.196 | 47.978 | 0.2896 |
| Full 16-bit | **0.6189** | **1.091** | **47.707** | **0.2993** |
| Desktop full precision | 0.6157 | 0.976 | 48.463 | 0.3049 |
| Full 8-bit | 0.7971 | 2.448 | 27.726 | 0.1939 |

Full 16-bit matches the full-precision reference on the value head (whiteWin off by
0.5%, versus 29% for 8-bit), and its policy is better too.

**Correlation with the desktop full-precision output** (same position, 361 points):

| Variant | policy corr | ownership corr |
| --- | --- | --- |
| Full 8-bit | 0.9072 | **0.6621** |
| Full 16-bit | **0.9986** | **0.9957** |

8-bit ownership correlates at only 0.66 — that is the quantitative form of the
"blocky noise" described above. Full 16-bit lifts it to 0.996.

The cost is speed (3×2000 visits, warm cache, SM8550):

| Variant | Time |
| --- | --- |
| Full 8-bit | 10 s |
| Full 16-bit | 25 s |

**Conclusion revised: 8-bit and 16-bit are a precision/speed trade-off, not
"16-bit is always bad".**

* Playing / speed matters → full 8-bit (value head is biased, move selection is correct)
* Review / teaching / position judgement → full 16-bit (value and ownership accurate,
  2.5× slower)

`build_full18.py`'s `QUANT_ACT_BITWIDTH=16` environment variable switches to 16-bit.

**If both are needed**, the directions are:
1. Add empty-board/opening positions to the calibration set (the current 50
   calibration positions contain no empty board, so `OutputValue`'s encoding
   ceiling of 3.178 is below the empty board's 3.240, and 8-bit truncates directly)
   — this improves policy but has no effect on the value head (measured);
2. Or cut the ownership head out and compute it in float on CPU — but it needs
   `v1/mask` (128×361 = 46208 elements) as an output, and HTP always outputs zero
   points for large outputs (§3.16), so that route is currently blocked.

**How to verify the winrate perspective** (when `reportAnalysisWinratesAs` is not
configured, perspective = `C_EMPTY` and `flipFactor = -1`, so `winrate` is for
**the side to move**): construct a position with an obvious black advantage (9 black
stones + white all pass); measured
`currentPlayer=B, scoreLead=+23.6, winrate=0.9925` — confirming `winrate` is black's.

---

### 3.18 Quantizing from scratch: raw weights → ONNX only via `katago dumponnx`

**Symptom**: exporting with `python/export_model_pytorch.py -checkpoint <xxx>.bin.gz`
reports `_pickle.UnpicklingError: invalid load key, 'k'` (or first `\x1f`).

**Root cause**: `export_model_pytorch.py` is for **training checkpoints** (torch
pickle). KataGo's published `.bin.gz` is a **model file** (text header + `@BIN@` +
raw weights), not a pickle. `\x1f` is the gzip magic (not decompressed); `'k'` is
the first letter of the model name (decompressed but the wrong format).

**Correct approach**:

```bash
# 1) Decompress the .bin.gz first (the export tool does not accept gzip)
gunzip -c kata1-b18c384nbt-xxx.bin.gz > kata1-b18c384nbt-xxx.bin

# 2) Use the engine's built-in dumponnx subcommand
./build-win/katago.exe dumponnx \
  -model kata1-b18c384nbt-xxx.bin \
  -out b18_orig.onnx \
  -nn-x-len 19 -nn-y-len 19
```

`dumponnx` requires a build with `USE_ONNX_EXPORT=ON` (`build-win.bat` includes it).
The output signature is fixed: `InputSpatial 1,22,19,19` / `InputMask 1,1,19,19` /
`InputGlobal 1,19,1,1`, with 5 outputs (Policy / PolicyPass / Value / ScoreValue /
Ownership).

**Trap fixed along the way**: `torch.load` in `python/katago/train/load_model.py`
needs an explicit `weights_only=False` on PyTorch 2.6+ (2.6 changed the default to
`True`, and the defaultdict in KataGo checkpoints is rejected). Fixed.

---

### 3.19 The pass head's layer name varies by model

**Symptom**: applying a b28 stub to b18 gives `Build -> FAIL` with `error_code=204`.

**Root cause**: line 9 of the stub contains **layer names** in
`SNPE_OUTPUT_LAYERS`, and the two models' pass head chains differ in depth:

| Model | Last layer of the pass head | Note |
| --- | --- | --- |
| b18 | `model.policy_head.linear_pass` | Single layer, outputs 2 channels directly |
| b28 | `model.policy_head.linear_pass2` | Two layers; `linear_pass` is a 192→64 intermediate |

b28's `linear_pass` output is a 64-element bias tensor (`bias/1462`); using it as
the pass output makes `OutputPolicyPass` 64-dimensional instead of 2-dimensional —
and the engine misidentifies outputs by element count.

**Approach**: query the model's actual layer names before writing the stub; do not
copy them:

```bash
snpe-dlc-info -i <model>.dlc | grep APP_READ | awk -F'|' '{print $3}'
```

b18's `SNPE_OUTPUT_LAYERS`:
```
model.policy_head.conv2p,model.policy_head.linear_pass,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```
b28's:
```
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

---

### 3.20 `qairt-quantizer --input_list` resolves relative paths against the CWD

**Symptom**: `Failed to open input file: calib/conv-19x19-60/mask_0000.raw`, even
though the file plainly exists.

**Root cause**: relative paths in `--input_list` are resolved against the
**process's current working directory**, not the directory containing the
input_list. Running from the repository root works; running from another directory
cannot find them.

**Approach**: for local runs use an absolute-path version, or `cd` to the repository
root before executing. The repository's `input_list.txt` keeps relative paths (for
portability); use an absolute-path version temporarily.

---

### 3.21 Artifact naming must match the model's own name

**Symptom**: the same b28 appears under three names — `b28c60`, `b28c512nbt`,
`kata1-b28c512nbt-…` — three sets of files coexist on device, and the wrong one is
selected at load time.

**Root cause**: short names were used for convenience. Line 1 of the stub is the
model name, and the engine uses it as the log/cache identifier; the file name should
match it.

**Approach**: `<model-name>.dlc` + `<model-name>.bin.gz` as a same-named pair, with
`<model-name>` being the model's own name
(`kata1-b28c512nbt-s13255194368-d5935380940`); do not invent a short name.
Distinguish multiple variants with **subdirectories**, not by changing file names.

---

### 3.22 TF3 (transformer) must use fp16 — int8 precision is insufficient

**Symptom**: TF3's int8 version builds OK with all 5 outputs present, but the value
head's output does not match the float baseline at all:

```
float32 baseline : [-0.2568, 0.4460, -9.7097]
int8 CPU         : [-0.2664, 0.4439, -9.9441]   <- quantization itself is correct
int8 HTP         : [ 1.1542, -0.9767, -9.9441]   <- first two values inverted
fp16 HTP         : [-0.2678, 0.4546, -9.6562]   <- correct
```

**Investigation path** (dump layer by layer; `snpe-net-run --debug` outputs all
layers as float32):

| Tensor | corr CPU vs HTP |
| --- | --- |
| `act_trunkfinal` (trunk output) | **0.698** |
| `act1` after `model.value_head.conv1` | 0.502 |
| `model.value_head/v1/mask` | 0.502 |
| `model.value_head/v/gpconcat` | 0.510 |
| `OutputValue` | −0.156 |

**Root cause**: not a value head bug — the **transformer trunk is insufficiently
precise under int8**. The trunk output's corr is only 0.698, and the error
accumulates layer by layer through 11 attention layers until the value head has no
correlation at all. Convnet (b18/b28) does not have this problem because their
convolution layers are int8-friendly; transformer attention (Softmax + the large
dynamic range of QKᵀ) is not.

**Hypotheses eliminated** (all ineffective):
- Suspected `gpsum`'s range was too large (−99…1486, int8 step 6.22) → rewrote the
  graph to divide by `mask_sum` before reduce; `gpsum` range dropped to −0.276…4.117
  (step 0.017), value **still garbled**
- Suspected `bias2.b`'s param encoding was recorded wrong (actual ±0.9, dumped as
  ±36001) → manually corrected to symmetric ±0.91, value **still garbled**
- Suspected NCHW/NHWC layout → both layouts equally wrong
- Suspected the value head's `Concat` → op structure identical item by item to the
  fp16 version

**Conclusion**: TF3 uses fp16. Speed is not the cost — fp16 is actually faster:

| Version | Conv2d | nnEvals/s | value |
| --- | --- | --- | --- |
| **fp16 (after the RoPE fix)** | **79** | **32.40** | ✅ correct |
| int8 | 13 | 18.99 | ❌ garbled |
| fp16 (before the RoPE fix) | 13 | 6.15 | ✅ correct |

**Prerequisite**: you must use a **rebuilt** `katago.exe`. The RoPE split-half fix
is in `onnxmodelbuilder.cpp` (2026-12-17); the old exe (2026-11-18) exports the
swap-Gather variant (Conv 13 / Gather 66 / Split 0), giving fp16 only 6.15. The new
exe exports Conv 79 / Gather 0 / Split 33, giving fp16 32.40.

`scripts/build_tf3_fp16.py` counts Gather/Split after export and warns.

#### 3.22.1 Why mixed precision / calibration cannot rescue int8

After switching to the new engine (Conv 79), int8 speed is actually fast —
**41.37 nnEvals/s, 28% faster than fp16**. The problem is precision. All attempts
below (r2 position, float32 baseline `R3 / 0.7102`):

| # | Variant | Speed | policy corr | value | Move / winrate |
| --- | --- | --- | --- | --- | --- |
| — | **fp32 baseline** | — | 1.0 | `[-0.257, 0.446, -9.710]` | R3 / **0.7102** |
| — | **fp16 (settled)** | **32.40** | 1.00000 | `[-0.268, 0.455, -9.656]` | R3 / **0.7013** |
| 1 | All int8 (per-channel) | 41.37 | 0.9095 | garbled | R3 / 0.5490 |
| 2 | **int8 + per-row quantization** | **41.52** | **0.9614** | garbled | — |
| 3 | mse calibration | — | 0.9712 | garbled | **B5** (wrong) / 0.6077 |
| 4 | percentile calibration | — | 0.9653 | garbled | — |
| 5 | Trunk all 16-bit | Build FAIL | — | — | `MatMul ... error code=3110` |
| 6 | Mixed precision (923 tensors 16-bit) | 19.35 | 0.9645 | garbled | R3 / 0.5613 |
| 7 | RmsNorm 16-bit | 19.35 | 0.9645 | garbled | R3 / 0.5613 |
| 8 | value head 16-bit | 41.45 | 0.9126 | garbled | — |
| 9 | Weights 16-bit + activations 8-bit | Build FAIL | — | — | `conv_spatial` unsupported |
| 10 | Relaxed encoding ranges for 297 tensors | 41.24 | 0.8995 | garbled | — |
| 11 | GPU backend | No backend | — | — | TF3 graph unusable on GPU |

**Note on per-row quantization (#2)**:
`--use_per_row_quantization --enable_per_row_quantized_bias` raised policy corr from
0.9095 to 0.9614 with no speed change. **This is the best policy precision for
int8**, but value is still garbled.

**Why policy 0.96 is enough but value is not**: policy has 361 values, and errors
are averaged statistically; value has only 3 logits, with a win/loss gap of only
0.7, so **a 0.5 error causes a sign inversion**.

#### 3.22.2 Locating by block: error accumulates linearly

| block | corr | | block | corr |
| --- | --- | --- | --- | --- |
| 0 | 0.9947 | | 6 | 0.9586 |
| 1 | 0.9927 | | 7 | 0.9532 |
| 2 | 0.9931 | | 8 | 0.9415 |
| 3 | 0.9828 | | 9 | 0.9051 |
| 4 | 0.9801 | | final | 0.717 |
| 5 | 0.9769 | | | |

**Each layer loses 0.5%, and 11 layers accumulate to 0.90.** To reach a final 0.99,
each layer would need 0.999 — int8 cannot provide that.

Inside block 0 (this step overturned the intuition that "MatMul is the bottleneck"):

| Layer | corr |
| --- | --- |
| qkvproj (Conv) | 0.9974 |
| scores (**MatMul**) | **0.9975** ← MatMul is actually fine |
| probs (Softmax) | 0.9974 |
| **V slice** | **0.9860** |
| **sv (MatMul)** | **0.9669** ← worst |

#### 3.22.3 The mathematical limit: dynamic range vs 8-bit resolution

| Tensor | float true range | Encoding range | Step | Relative precision |
| --- | --- | --- | --- | --- |
| qkvproj | −8.65..6.86 | −6.77..6.21 | 0.051 | 0.6% |
| vs | −3.02..3.07 | −6.77..6.21 | 0.051 | 1.7% |
| **sv** | **−2.73..2.82** | −1.34..1.44 | 0.011 | **0.4%** |

`sv`'s 256 levels cover a range of 5.6 → step 0.022 → relative precision 0.8%.

**This is a deadlock**: widen the encoding → step grows → precision drops (measured
#10 was worse); tighten it → truncation. The two cannot both be had.

#### 3.22.4 Why convnets work and transformers don't

- **convnet (b18/b28)**: 18-28 layers, but each is a convolution, and **residual
  connections prevent error accumulation**
- **transformer**: 11 attention layers, **each globally re-mixes**, so errors add
  linearly

int8's 0.5% per layer × 11 layers = 5% accumulated error, which is where the trunk's
0.717 comes from.

#### 3.22.5 Conclusion

**int8 is infeasible for TF3; it is a mathematical limit, not an engineering one.**
fp16 is the only viable option.

If it is ever retried, there are only two directions (neither implemented):
1. Change the ONNX to split `qkvproj` so V has an independent encoding
   (0.986→0.993) — but `sv`'s 0.9669 and `qkvproj`'s 0.9974 remain, so fixing V
   still cannot reach 0.99
2. Wait for HTP drivers/SDK to support MatMul 16-bit (a hardware-level matter we
   cannot change)

### 3.23 Traps on the tflite route (b10/b15/b20/b40/b60)

The tflite route and the DLC route are two completely different toolchains, and the
traps differ too. The entry point is uniformly `scripts/build_tflite.py`; each item
below was actually hit.

#### 3.23.1 b20's InputGlobal must be flattened first

b20's `InputGlobal` is rank4 `[1,19,1,1]`, and TFLite's PTQ misreads
`[batch,19,1,1]` + Conv1x1 as NHWC (`C=1`), reporting directly:

```
input_channel % filter_input_channel != 0 (1 != 0)
```

Add `--flatten` to run `flatten_global_input.py`, turning `InputGlobal` into rank2
`[batch,19]` and `ginputw` into `MatMul + Reshape`.

b10/b15/b40/b60 have rank4 `InputGlobal` but do **not** need flattening (their Conv1x1
input channel counts are recognised correctly). How to tell: look at the SavedModel
signature after `onnx2tf`; `InputGlobal` being `(1,19)` means flattening is needed.

#### 3.23.2 Do not manually convert ginputw's Gemm to Conv

A comment in `pipeline.py` spells this out: manually converting `ginputw`'s Gemm
costs b20 0.026 accuracy (meanCorr 0.9518 → 0.9257), and the partition count does
not change. onnx2tf itself converts Gemm to `FULLY_CONNECTED`, which is the only FC
op b20 retains, and gives the best accuracy.

#### 3.23.3 Quantization must use a representative dataset

Do not hand-fill min/max. KataGo's input distributions span a wide range
(`InputMask` is 0/1, `InputSpatial` is normalised to roughly ±1), and hand-filled
ranges waste significant bits on empty intervals. Run `calib/cal_rep` (300 real
positions) once and let TFLite compute the statistics itself.

#### 3.23.4 Do not add `_experimental_disable_per_channel`

Keep the TF default (per-tensor). Adding it makes the artifact disagree with
`go/newfolder/3/`. (An early experiment note claimed "this is the key parameter";
that conclusion was wrong and has been overturned.)

#### 3.23.5 The output order must be 3,1,4,2,0

onnx2tf's output order is `[PartitionedCall:0..4]`, while the engine expects
`[OutputPolicyPass, OutputPolicy, OutputValue, OutputScoreValue, OutputOwnership]`,
corresponding to the old positions `[3,1,4,2,0]`. A wrong order makes the engine
read garbage without reporting an error.

#### 3.23.6 onnx2tf must be given `-osd`

`-osd` (output signature detection) lets onnx2tf correctly identify the 5 outputs.
Without it the output signature is wrong, and the later `reorder` cannot find
`PartitionedCall:*`.

#### 3.23.7 Dead nodes left by fold_norm are harmless

`fold_norm.py` only does local rewiring, not dead-code elimination, so it leaves
behind unused `Mul`/`Add` (b20 gains 22 `norm2/scale`). onnx2tf ignores dead nodes,
and the final tflite is byte-identical. **Do not** add DCE for the sake of
"cleanliness" — it changes the graph and the cost outweighs the benefit.

#### 3.23.8 The stub's gzip bytes not matching is normal

The `.bin.gz` in `go/newfolder/3/` was compressed with gzip level 9 plus the
timestamp at the time; `make_stub.py` uses level 6 + `mtime=0` (for
reproducibility). **The decompressed contents are byte-identical**, and the engine
only reads the decompressed content, so loading is unaffected. If byte-identity is
really required, align the model name with `--name=` and compress it yourself.

### 3.24 Traps for special models (M2 / humanv0 / kata9x9)

#### 3.24.1 A 50×50 DLC needs the large-board engine

`build-win/katago.exe` has `COMPILE_MAX_BOARD_LEN=19`, so exporting 50×50 reports:

```
Board size must be between 2 and 19
```

Use `build-onnx-big/katago.exe` (compiled with `-DUSE_BIGGER_BOARDS_EXPENSIVE=1`).

Conversely, a 50×50 DLC can **only** be loaded by the large-board engine — the
standard engine has `Board::MAX_LEN = 19`, `nnXLen` at most 19, colliding with the
graph's 2500:

```
SNPE input 'InputMask' expects 2500 elements, engine has 361
```

#### 3.24.2 A 50×50 DLC supports all boards from 1 to 50

Not just 19–50. The DLC input is fixed at 50×50, paired with
`gtpForceMaxNNSize = true` (`nnXLen = nnYLen = Board::MAX_LEN`), and small boards are
padded into 50×50.

Measured: 50×50 uses `AZ50`, 13×13 uses `N12`, 9×9 uses `A5`, all correct.

#### 3.24.3 50×50 calibration data must be built separately

`calib/conv-19x19-60/` only has 19×19. Using it directly to quantize 50×50 reports:

```
Netrun failure while generating activations!
```

Pad the 19×19 data to 50×50 (centred, offset 15).

#### 3.24.4 humanv0 requires humanSLProfile

Models with version 15 + `metaEncoderVersion = 1` (`b18c384nbt-humanv0`) have
`InputMeta [1,192,1,1]`. Without `humanSLProfile` they fail fatally:

```
SGFMetadata is required for b18c384nbt-humanv0 but was not initialized.
Did you specify humanSLProfile=... in katago's config or via overrides?
```

Tiers: `proyear_1800..2023` / `rank_9d..20k` / `preaz_9d..20k` / `rank_5d_3k`.

#### 3.24.5 Do not fold away humanv0's meta encoder

Someone (including the author) may want to fold `InputMeta` into a constant to turn
the DLC back into 3 inputs. **Do not do this** — it is equivalent to disabling
metadata conditioning, and the model degrades into an ordinary b18.

The engine's SNPE backend now supports `InputMeta` (taken from `rowMetaBuf`, which
NNEvaluator has already computed per `humanSLProfile`), so no folding is needed.

#### 3.24.6 kata9x9 must be built for 19×19

Building a 9×9 model as a 9×9 DLC makes it usable only on 9×9. Building for 19×19
plus `gtpForceMaxNNSize` allows 9/13/17/19 to share it.

#### 3.24.7 Match the large-board DLC with the large-board engine

The engine has two variants, and `Board::MAX_LEN` is a **compile-time constant**:

| Engine | `MAX_LEN` | Suitable for |
| --- | --- | --- |
| `libkatago.so` | 19 | ≤19×19 |
| `libkatago_large_boards.so` | 50 | 20–50×50 |

Using the wrong one reports:

```
SNPE input 'InputMask' expects 2500 elements, engine has 361
```

i.e. a 50×50 graph paired with a 19×19 engine (`nnXLen = 19`).

Measured with the large-board engine + M2 50×50 DLC:

```
Loaded neural net with nnXLen 50 nnYLen 50
= AZ50    (50×50)
= N12     (13×13)
= A5      (9×9)
```

`gtpForceMaxNNSize = true` makes `nnXLen = nnYLen = Board::MAX_LEN`, and small
boards are padded into the large graph, so one 50×50 DLC covers boards 1–50.

---

### 3.25 A stub without `ModelPostProcessParams` → flat policy, inflated noResult

**Symptom** (measured on SM8550):

| Metric | Before | After | Full-precision reference |
| --- | --- | --- | --- |
| policy peak | 0.0071 | **0.1939** | 0.3049 |
| policy floor | 0.0022 | **0.000015** | 0.000009 |
| noResult | 0.1897 | **0.000954** | 0.001091 |
| ownership | all zero | −0.741…0.701 | −0.769…0.776 |

The policy **ordering is entirely correct** (the top-5 matches the reference bit
for bit); only the magnitude is compressed about 9×. It is therefore easy to miss
from playing strength alone and only shows up when `kata-raw-nn` is compared
against full precision.

**Root cause**: the 9-field stub describes only the model structure, so
`desc.postProcessParams` stayed at ModelDesc's defaults (all 1.0). The real model
needs:

```
tdScore 20, scoreMean 20, scoreStdev 20, lead 20,
varianceTime 40, shorttermValueError 0.25, shorttermScoreError 150,
outputScaleMultiplier 8
```

`outputScaleMultiplier = 8` is the compensation for the **scale8 activation
rescaling** (`desc.cpp:2886`): the exported graph divides activations by 8 and the
consumer must multiply back. The ONNX backend does this in `createComputeContext`
(`onnxbackend.cpp:125`); the SNPE backend did not.

**How to narrow it down** (this order converges fast):

1. Suspect int8 precision → run the f32 DLC on device: output is bit-identical to
   int8 → **ruled out**
2. Suspect `pool_rewrite.py` was not applied → applying it still gives 0.0098 →
   **ruled out**
3. Suspect the `dumponnx` graph itself → onnxruntime on the same graph gives
   0.0045 (matching the device), but `katago.exe` loading **the same ONNX file**
   gives 0.088 → **only postProcessParams can explain the gap**

**Fix**: extend the stub to 18 fields (see `docs/Quantization.en.md` §9.8).
`scripts/build_full18.py` writes them from the ONNX metadata
`katago.postProcess.*` automatically; use `scripts/stub_add_postprocess.py` for
existing stubs.

**Note that field 10 `metaEncoderVersion` must be present** (write `0` when there
is no InputMeta). Omitting it makes the engine read the post-process parameters
as `metaEncoderVersion` and fail with `model failed to parse
varianceTimeMultiplier`.

---

### 3.26 `TAP_POST_ACT` disagrees with the graph's cut point → value outputs `[0,0,1]`

**Symptom**: a tap-split model loads fine, policy is normal and
`whiteOwnership` carries values, but `whiteWin = 0.000000`,
`whiteLoss = 0.000000`, `noResult = 1.000000`, `whiteLead ≈ 0` and
`varTimeLeft` is only 0.006 — as if the value head were dead.

**Cause**: the stub line `TAP_POST_ACT=v` declares "the value tap is already
activated in-graph", so `computeNNHeadTaps` on the CPU only runs `actMask` and
**skips `bnRelu`** (see `nnhead.cpp`). But `cut_taps.py` cuts
`model.value_head.conv1/944`, which is the `Conv2d` output — **both normalization
and activation are still outside the graph**. Without that `bnRelu` the value
numbers are completely wrong.

**Measured** (b18, same 6-stone position):

| Stub | whiteWin | whiteLead | varTimeLeft |
| --- | --- | --- | --- |
| with `TAP_POST_ACT=v` | **0.000000** | **-0.000** | **0.006** |
| without (our cut points) | **0.758894** | **2.862** | **35.835** |

**Fix**: delete the `TAP_POST_ACT` line from the stub. All three of our taps
(`conv1p` / `biasg` / `value conv1`) sit **before** their activation, so none of
them should be declared. Only if a cut point is later moved past the activation
should `p` / `g` / `v` be written accordingly.

**Diagnostic**: `split model detected, head weights loaded` only means the head
weights parsed — it says nothing about `TAP_POST_ACT` matching the graph.
All-zero/all-one value is the signature of this bug.

---

### 3.27 Replaced the `.dlc` but the output is bit-identical — `dlc.cache` is at fault

**Symptom**: swap an int8 DLC for a 16-bit one, re-measure, and the output is
**exactly the same** — down to every policy digit. Easy to misread as "16-bit
didn't take effect" or "the engine cached the graph".

**Cause**: the engine writes `xxx.dlc.cache` next to the `.dlc` (HTP offline
cache). **As long as the cache exists the engine reads the cache, not the
`.dlc`.** Replacing the file does not invalidate it.

**Measured**: the int8 and 16-bit runs produced identical output; `ls` showed
`kata1-b18c384nbt-*.dlc.cache` (55,739,520 bytes, timestamped from the earlier
run). After deleting it the result immediately became the 16-bit one
(whiteWin 0.759 → **0.630**).

**Fix**:

```bash
adb shell "su -c 'rm -f /path/to/*.dlc.cache'"
```

**Rule of thumb**: when two runs of the same model under different configurations
give bit-identical output, the cache was almost certainly not cleared. Either
replace `.dlc` and `.dlc.cache` together, or leave only the `.dlc` and let the
engine rebuild.

---

### 3.28 Stub `ginputw` must be `[ic][oc]`; writing `[oc][ic]` corrupts the global embedding

**Symptom**: the b28 tap-split model reports whiteWin 0.057 on device (reference
0.631), policy corr 0.755, ownership wrong — yet the three tap **names and channel
counts** are right, the head weights parse, and nothing is logged as an error.

**Root cause**: `ginputw` is the transpose of `model.linear_global.W`. In ONNX it is
`[oc, ic, 1, 1] = [cTrunk, 19, 1, 1]`, but the engine's `computeGlobalEmbedding`
reads `gInputW[i * cTrunk + oc]`, i.e. **`[ic][oc] = [19, cTrunk]`**.

Hand-assembling the stub with `W.reshape(cTrunk, 19).tobytes()` (missing the `.T`)
makes the engine's `ginputresult` correlate **0.0006** with the truth — the DLC is
fed a random global embedding. The trunk's *spatial* structure survives (so the
policy still "looks" plausible) but every value is off, and the value head
amplifies it into nonsense.

**Check** (one python line, no device needed):

```python
flat = <the 19*cTrunk floats of ginputw in the stub>
W    = onnx model.linear_global.W.reshape(cTrunk, 19)
np.corrcoef(flat.reshape(19, cTrunk).ravel(), W.T.ravel())[0,1]   # must be ~1.0
np.corrcoef(flat.reshape(cTrunk, 19).ravel(), W.ravel())[0,1]     # 1.0 here => written backwards
```

**Fix**: do not hand-write the stub. `scripts/make_stub.py` copies the `ginputw`
block that already exists in the full model file verbatim (both b18 and b28 full
models have one), so the layout is correct by construction; only fall back to
`scripts/add_ginputw.py` (which applies `.T`) when the model file truly has none.
A tap stub = `make_stub.py` output + one appended `SNPE_OUTPUT_LAYERS=...` line.

**Measured**: after the fix policy corr 0.755 → **0.944**, whiteWin 0.057 → **0.403**
(f32 tap 0.665, reference 0.631).

---

### 3.29 b28's pass branch has two layers; the CPU head implemented only one → pass prob off by 4 orders of magnitude

**Symptom**: b28 tap-split reports `policyPass` 0.075 constantly; the reference is
0.000004. All 361 board points of the policy are fine — only pass is wrong.

**Root cause**: models with `modelVersion >= 15` (b28) have a two-layer pass branch:

```
linear_pass (3*cP1 -> numPass)  ->  +linear_pass_bias  ->  act(mish)  ->  linear_pass2 (numPass -> 2)
```

b18 (version 14) has a single `linear_pass (3*cP1 -> 2)`. `nnhead.cpp` only
implemented the single-layer case, so it treated b28's `linear_pass` (192→64) as
the pass output and used element 0 as the logit — that is the hidden layer's bias,
not the pass logit.

**Fix**: `NNHeadWeights` gains `gpoolToPassBias` / `gpoolToPass2`;
`loadNNHeadWeights` parses `model.policy_head.linear_pass_bias` and `linear_pass2`;
`passLogitFrom()` picks single- vs two-layer based on whether `gpoolToPass2` is
empty. Note that `linear_pass` is followed by **two** marker lines (`act_pass` and
`ACTIVATION_MISH`), so computing the offset by line count will drift.

**Measured**: `policyPass` 0.075258 → **0.000011** (reference 0.000004).

---

### 3.30 int8's accuracy loss is an inherent cost of quantisation, not caused by tap-split (10-position measurement)

**Question**: b28 tap-split int8's `whiteWin` drops from 0.665 (f32) to 0.403 —
is that introduced by the tap cut, or is it int8's own loss?

**Method**: quantise the **full graph** (no tap) with the same parameters and compare
against the tap graph over the same 10 positions. The full graph needs a **metadata
stub** (5th line is *not* `trunk`), and line 9 must carry **layer names**, not tensor names:

```
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,
model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

postProcess `0,20,20,20,20,40,0.25,150` and **`outputScaleMultiplier` must be 1**.
Setting it to 8 saturates the value output to 0.99 (only tap mode needs 8).

**Result (whiteWin, 10 positions)**:

| | mean shift | median | range |
|---|---|---|---|
| full graph int8 vs f32 | **-0.1248** | -0.0792 | [-0.4542, +0.0441] |
| tap graph int8 vs f32 | **-0.1220** | -0.0770 | [-0.4932, -0.0063] |

Correlation of the two shift vectors **0.9392**; `tap_f32` vs `full_f32` differs by < 0.003
per position. Encoder-level confirmation: trunk step ratios have median **1.000**
(only 12 of 1276 layers deviate >20%), and `conv1p` is bit-identical
(`[-14.986, 5.896] step=0.081892`).

**Conclusion**: tap-split introduces **no extra error**. int8 on b28 shifts win rate by
8–12 percentage points (up to 49 on individual positions). Exact results need f32
(411 ms/inference vs 222 ms for int8, i.e. 1.85x slower).

**Actual impact on move choice** (10 positions): policy nan-safe corr **0.887**,
top-1 identical 6/10, top-5 hit >=4 in 7/10 — ordering changes, but the reasonable
move set is largely preserved.

**Directions measured to have no benefit** (all tested):

| Direction | Result |
|---|---|
| Per-channel scaling of value tap (ONNX equivalent transform + stub BN sync) | 0.396 vs 0.403, no effect |
| CLE gain compensation (regressed k folded into stub BN) | 0.876, worse |
| Move the tap cut after BN (`TAP_POST_NORM=v`) | 0.399, no effect |
| 16-bit (act+weights) | device `ValidateCache -> FAIL` (1700), whiteWin 0.522, 396 ms ≈ f32 — not viable |
| Calibration set 62 → 122 positions | mean shift -0.122 → -0.024, but mean absolute 0.122 → 0.177 (more variance), net gain unclear |

**Calibration coverage**: the 62-position set spans v tap `[-53.053, 46.301]`; entropy
picks `[-40.163, 43.102]` (long-tail clipping, expected). After enlarging the set the
v encoding is **bit-identical**, i.e. entropy had already converged.

---

### 3.31 Why tap-split is required: the full graph's `outputScaleMultiplier` cannot satisfy policy and value at once

**Observation**: full-graph int8 and tap-graph int8 have essentially the same accuracy —

| | policy corr | whiteWin shift |
|---|---|---|
| full graph int8 | 0.88828 | -0.1248 |
| tap graph int8 | 0.88731 | -0.1220 |

So why bother cutting taps at all?

**Root cause**: `outputScaleMultiplier` (stub field 18) applies to **every in-graph output**.

- In the full graph both policy and value are in-graph. With `osm=8` policy is correct,
  but value is scaled 8x → `whiteWin` saturates to 0.997. With `osm=1` value is correct,
  but policy amplitude drops to 1/8 → flattened. **Cannot have both.**
- In tap mode the value head runs on the CPU (using the stub's head weights) and is
  therefore **immune to `osm`**; only policy is governed by `osm`. So `osm=8` makes policy
  correct without disturbing value.

That is the real reason tap-split exists — not accuracy, but **output scale control**.

**Measured**: full graph `osm=8` → `whiteWin` 0.997917 (saturated); `osm=1` → 0.682452
(differs from tap f32 by <0.003).

**Implication**: any design that keeps policy and value inside the same DLC cannot set
`osm` correctly. Either cut taps, or accept a flattened policy or a saturated value.

---

### 3.32 A tap stub must declare `META_ENCODER_VERSION`, otherwise humanv0's human prior silently disappears

A tap stub is a copy of the full model file (line 5 is `trunk`), so it goes through the
`fullModelSidecar` branch, where `desc.metaEncoderVersion` never gets a value — that field is
only read from the 10th token of a *metadata* stub. With `metaEncoderVersion = 0`,
`requiresSGFMetadata()` is false and the engine rejects `humanSLProfile` with
"model(s) don't use it"; the `InputMeta` tensor is fed zeros, so the human prior is lost with
no error at all.

Marker: append `META_ENCODER_VERSION=1` to the stub (alongside `SNPE_OUTPUT_LAYERS`).
Verified by the log line `SNPE: stub tail META_ENCODER_VERSION=1 -> numInputMetaChannels=192`.

### 3.33 tf3 (transformer) cannot use tap-split yet: `trunk/norm` is an RMSNorm

The transformer's trunkfinal is `inmask → sq → meansqfull → meansq → denom → rmsstd →
normed → scaled → affine → silu → mask` — no mean/var. `nnhead.cpp` parses four blocks as
BatchNorm, so it fails with `loadNNHeadWeights FAILED: trunk/norm gamma 解析失败`.

**Conclusion**: keep the fp16 build for tf3. Supporting int8 would require changing both the
parser and the CPU head's normalisation, and fp16 is tf3's intended precision anyway
(see Quantization §10).

### 3.34 50-board models corrupt the heap: the `raw` layout offsets were compile-time constants valid only for 19×19

**Symptom**: M2-b28c512nbt (50-board) produced `whiteWin` / `whiteLead` (wrong numbers) and
then died with `SIGABRT` at process exit:

```
signal 6 (SIGABRT), code -1 (SI_QUEUE)
Abort message: 'Scudo ERROR: corrupted chunk header at address 0x200007ae10d6c70:
                most likely due to memory corruption'
```

**Root cause**: the normalised-output buffer layout was a set of compile-time constants that
only hold for `area = 361`:

```cpp
constexpr int kRawOutputs = 1094;              // 2*(361+1) + 3 + 6 + 361
constexpr int kPolicyOffset = 0;               // 361 + pass
constexpr int kOptimisticPolicyOffset = 362;   // 361 + pass
constexpr int kValueOffset = 724;              // 3
constexpr int kScoreOffset = 727;              // 6
constexpr int kOwnershipOffset = 733;          // 361 -> 1094
```

With `area = 2500` (50-board), `raw[kPolicyOffset + i]` reaches 2500 and
`raw[kOwnershipOffset + 2500]` reaches 3233 — about 2.1K floats past the end of a
1094-float buffer. That trashes the heap.

**How to tell it apart**: do not diagnose with `free -m`. Heap corruption shows up as
"prints results, then aborts", and the tombstone says `Scudo ERROR: corrupted chunk header`,
not OOM. (This case was initially misdiagnosed as insufficient memory, because the device
really only had 1.5–1.9 GB free.)

**Fix**: `cpp/neuralnet/rawlayout.h` provides `rawOffsetsFor(area)`:

```cpp
policy = 0
optimistic = area + 1
value = 2 * (area + 1)
score = value + 3
ownership = score + 6
total = ownership + area
```

At `area = 361` this yields exactly `0/362/724/727/733/1094`, i.e. bit-identical to the old
constants, so 19×19 behaviour is unchanged. Both backends now use `RawOffsets`.

**Still needed to run 50-board on device**: `gtpForceMaxNNSize = true`, **and the GTP script
must set `boardsize` explicitly** — when `wasDefault` is true, `gtp.cpp` forces the board size
to `nnEval->getNNXLen()` (i.e. 50). Without an explicit `boardsize`, 19×19 coordinates get
played on a 50×50 board, all stones land in the top-left corner, and the symmetry transform
moves them to the bottom-right — which looks exactly like a broken model.

---

### 3.35 A tap stub's `POST_PROCESS` needs 7 values plus `osm=1` (an off-by-one costs 72 points of lead)

Tap stubs go through the `fullModelSidecar` branch, so they have no token slots 11-18 and
declare `ModelPostProcessParams` with a trailing marker instead:

```
POST_PROCESS=tdScore,scoreMean,scoreStdev,lead,varTime,stValueError,stScoreError,outputScale
```

Three things to get right:

1. **One source of truth**: the full model file's lines 5-11 already carry these seven
   (b18/b28/M2/humanv0 are all `20,20,20,20,40,0.25,150`). kata9x9 is ver 12, its file has no
   such lines, so it must **not** get a marker and should keep `ModelDesc`'s defaults
   (`shorttermScoreError` 30 instead of 150).
2. **`outputScale` must be 1 in tap mode.** The model file says 8, which is for the full graph:
   in-graph policy was divided by 8 and needs scaling back up. In tap mode the graph outputs raw
   conv features and the value head runs on CPU, so multiplying by 8 inflates all three taps.
3. **Don't hand-write it.** Writing `0,20,20,20,20,40,0.25` (shifted by one against the correct
   values, so tdScore/varTime/stValueError/shorttermScoreError are all wrong) put M2's
   `whiteLead` at **-72 points** on a 50-board (max 2500 — obviously broken).

Use the script (idempotent, replaces an existing marker):

```bash
python scripts/stub_add_postprocess.py --tap --stub go/newfolder/3/M2-....bin.gz
```

Without a marker the first six values equal the defaults and only `stScoreError` differs
(30 vs 150), which is nearly harmless — that is why the bug stays invisible unless someone
hand-writes wrong values.

---

## 4. Directions measured to have no benefit (do not retry)

| Direction | Result |
| --- | --- |
| CLE on/off | **Byte-identical**, no effect on this graph |
| Symmetric activation schema | The quantizer fails directly |
| Per-channel tap encoding | The quantizer reports `Invalid bitwidth: 0` |
| bias_bitwidth 32 | Worse (0.8966) |
| weights_bitwidth 16 | HTP reports 3110; still worse after avoiding it (0.9849) |
| act calibration mse / percentile | Worse (0.8729 / 0.8152) |
| act calibration sqnr / entropy | Worse (0.9462 / 0.9388) |
| Enlarging the calibration set (660 / 1761 positions) | Worse (0.9547 / 0.9414) |
| post-mish tap | SNPE resolves the output name to that layer's input, cannot get the post-activation tensor |
| Deleting gpsum's ×361 / ÷361 | Graph rewrite is numerically equivalent, but worse after quantization (0.9518 → 0.9216) |
| Single-output trunk + engine computes heads on CPU | +0.022 in local verification, but all three cut points on device were below the full graph |
| b60's gpsum normalization | gpsum step reduced 18×, but accuracy fell from 0.8835 to 0.8771 |
| b60 all 16-bit / weights 16-bit | The HTP backend rejects it outright |
| tap-split graph on HTP | Outputs constantly zero points, see §3.16 |
| Full-graph act calibration mse | ownership −0.055 → 0.151, but policy 0.985 → 0.961, not worth it |
| Entire value head 16-bit | ownership improves, but value 0.843 / score 0.644, see §3.17 |
| **Any precision rescue for TF3 int8** | All 11 variants tried, value garbled in every one; root cause is 8-bit resolution × 11 layers, see §3.22.1–3.22.3 |
| TF3 trunk all 16-bit | `Build FAIL`, `MatMul ... error code=3110` (MatMul does not support 16-bit) |
| TF3 weights 16-bit + activations 8-bit | `Build FAIL`, `conv_spatial` unsupported |
| TF3 GPU backend | `No backend`, the TF3 graph is unusable on GPU |
| TF3 `--enable_float_fallback` | Mutually exclusive with `--input_list`, cannot be used together |

---

## 5. Breakdown of precision loss

| Stage | meanCorr |
| --- | --- |
| ORT float32 (baseline) | 1.0000 |
| f16 | 0.9972 |
| int8 v6 | 0.9755 |
| int8 gpsum16 (settled) | 0.9767 |

That is: int8's loss relative to float is about 2.5 points, of which f16→int8
accounts for 2.2 points. Mixed precision (first 12 blocks at 16-bit) can pull 0.9755
up to 0.9927, at the cost of speed falling from 420 to 168.

---

## 6. fp16 speed work log (transformer family)

### 6.1 Variable elimination

| Configuration | nnEval/s |
| --- | --- |
| Official dlc (fp16, 2.39 tools) | **21.9** |
| This repository's qairt f32 / fp16 | 6.1 / 6.1 |
| This repository's snpe-onnx-to-dlc f32 (same 2.51 tools) | 6.1 |
| NHWC I/O layout, transformer NHWC trunk | 6.1 each |
| Official recipe reproduction (`--float_bitwidth 16` + `--optimization_pass_mode ir_optimizer_disable`) | 6.1 |
| Rope bypass probe (delete 66 Gathers, outputs invalid, timing only) | **10.3** |
| act16 (4 quantization parameter sets) | 3.9 (constant, independent of encoding) |

### 6.2 Two structural fixes

Fix chain (fp16, same engine, same machine):
swap-Gather rope **6.1** → split-half + Q/K weight permutation **9.0** (+48%, ORT
equivalence 1.9e-6) → NCHW trunk + all-Conv projections **9.5** → official **21.9**.

1. **rope**: `applyRope`/`applyRopeHeadLast` changed to split-half
   (`Split → X1*cos - X2*sin, X1*sin + X2*cos → Concat`), with a within-block
   even-odd permutation of the Q/K projection output channels
   (`permuteRopeOutChannels`, `x'[i] = x[2i]`, `x'[i+D/2] = x[2i+1]`), so split at
   `i` and the original interleaved pair at `i` share the same angle `θ_i`, giving
   `Q'K'^T = QK^T` exactly. **Deliberately not fused** (b11 learnable rope; passing
   the head0 cache to all heads = numerically wrong). The bypass probe proved rope
   once accounted for ~40% (6.1 → 10.3).

2. **projections**: NCHW trunk (`-transformer-nhwc false`) goes `buildMatMul` → ONNX
   Conv → dlc Conv2d (FC 253 → 0); the NHWC trunk's `projMatMulNhwc` emits MatMul →
   FC. But FC/Conv is not the deciding factor (FC version 6.1, Conv version 9.5,
   official FC version 21.9).

### 6.3 Per-layer profiling

- Total: official 91.9s vs this repository 230.2s (2.5×); the slowdown is
  **uniform** (median layer 19.8 → 35.6μs, hotspots not concentrated — not
  individual ops), all fp16 ✓, attention core op counts identical item by item
  (MatMul 66 / Softmax 33 / RmsNorm 66 / Transpose 232 all equal)
- **#1 remaining target**: `/scores` (QKᵀ) single layer ours ~2950ms vs official
  ~470ms (6×), ×33 layers accounts for about 60% of the total gap. **Wait layer**:
  ours 8997 ms vs official 729 ms (largest share of synchronous wait overhead)
- transpose shape difference: official has `qh/transpose` + `kh/transpose` (two)
  per attention; this repository has only `qT/transpose` (one)
- Official CREATE (HTP first compile) 31.9s vs this repository 103.6s (3.25×,
  consistent with the historical runlist 525K vs 67K — graphs that compile slowly
  also execute slowly)

**Two real culprits**:
1. **Decomposed rope**: this repository's export uses the swap-Gather variant
   (the upstream KataGo form, `rope_swap`×66), while Qualcomm's
   `FuseRotaryEmbedding` pass only recognises the split-half pattern
   (`Split → X1*cos - X2*sin → Concat`), so fusion silently fails; the official dlc
   has Gather=0, Split=33.
2. **Projection layer structure**: official qkv/ff = Conv2d×66 (direct 4D compute),
   this repository = flatten + FullyConnected×253 (+33 Reshape, -66 Conv).

### 6.4 Next steps

Experiment with the operand layout of `scores` (align to the official dual-transpose
form / investigate the source of Wait — suspected HTP read stalls after the `qT`
Transpose materialises), targeting `/scores` from 2950ms down to ~470ms.

Already eliminated: converter tooling, I/O layout, trunk layout, `float_bitwidth`,
`ir_optimizer` switches, 5-output binding.