# conv-19x19-60 Calibration Set

> **Language:** English · [简体中文](README.md)

60 real 19×19 board inputs for int8 quantization of KataGo convnet models on HTP.

**Model-agnostic** — works with any convnet model using 19×19 boards and 22 input
channels (b10 / b15 / b18 / b20 / b28 / b40 / b60). In the directory name, `conv`
refers to the convolutional network family, `19x19` to the board size, and `60` to
the number of positions.

## Contents

- [Files](#files)
- [Why model-agnostic](#why-model-agnostic)
- [Collection method](#collection-method)
- [Usage](#usage)
- [Measured impact (b28, 60 vs 50 positions)](#measured-impact-b28-60-vs-50-positions)
- [Related](#related)

## Files

| File | Shape | Bytes | Description |
| --- | --- | --- | --- |
| `spatial_0000.raw` … `_0059.raw` | 19×19×22 float32 | 31,768 | Board features (NHWC, raw bytes fed to the dlc) |
| `mask_0000.raw` … `_0059.raw` | 361 float32 | 1,444 | Board mask (0/1) |
| `global_0000.raw` … `_0059.raw` | 19 float32 | 76 | Global features (komi, rules flags, etc.) |
| `input_list.txt` | — | — | The quantizer's `--input_list`, one `mask spatial global` per line |

180 raw files plus one list, 2.3 MB total.

## Why model-agnostic

The dlc input signature is fixed:

```
InputSpatial   1,19,19,22   uFxp_8
InputMask      1,19,19,1    uFxp_8
InputGlobal    1,1,1,19     uFxp_8
```

Identical for b10 / b15 / b18 / b20 / b28 / b40 / b60 (verified individually with
`snpe-dlc-info`). The quantizer derives encoding ranges from the **value
distribution** of the input tensors only, independent of which model owns the
weights.

The same calibration set therefore works for b18, b28, b40, and b60 alike.

## Collection method

These positions come from real inference dumps on device:

```bash
# Engine-side switch (see the KATAGO_DUMP_INPUTS branch in cpp/neuralnet/snpebackend.cpp)
export KATAGO_DUMP_INPUTS=<dir>
# Each eval writes spatial_NNNN.raw / mask_NNNN.raw / global_NNNN.raw
```

⚠️ **`_0000` is a warm-up eval and is always an empty board**, unrelated to the
requested position. To capture inputs for a real position, use `_0001` or a later
index. This is a trap encountered during collection.

These positions were dumped on b28, but **the board inputs themselves carry no model
information**, so switching models has no effect.

## Usage

```bash
export QAIRT_SDK=D:/DS/tools/qairt/qairt/2.51.0.260929
export PYTHONPATH=$QAIRT_SDK/lib/python
export PATH="$QAIRT_SDK/lib/x86_64-windows-msvc:$QAIRT_SDK/bin/x86_64-windows-msvc:$PATH"

qairt-quantizer \
  --input_dlc  <MODEL>_f32.dlc \
  --output_dlc <MODEL>.dlc \
  --input_list calib/conv-19x19-60/input_list.txt \
  --act_quantizer_calibration min-max \
  --act_quantizer_schema asymmetric \
  --param_quantizer_calibration min-max \
  --param_quantizer_schema asymmetric \
  --apply_algorithms cle \
  --use_per_channel_quantization \
  --target_backend HTP \
  --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 8 --float_bitwidth 32
```

The paths in `--input_list` are **relative**; run from the repository root.

## Measured impact (b28, 60 vs 50 positions)

- Of 1780 tensors, **203 changed their quantization range**, with a maximum step
  ratio of 1.45× (e.g. one intermediate tensor went 0…8.316 → 0…12.068)
- **The three output heads (OutputValue / OutputScoreValue / OutputOwnership) kept
  their ranges exactly**
- Move selection matched on three positions (r2 / r3 / empty board); win-rate
  differed by 0.1–0.3%, within MCTS's own jitter (0.6–0.7% range on repeated runs
  of the same model)

Conclusion: more positions make the ranges more conservative and better covered,
but do not change playing strength. 60 is the settled choice.

## Related

- [`docs/Quantization.en.md`](../../docs/Quantization.en.md) §9: b28 full-graph recipe
- [`docs/Pitfalls.en.md`](../../docs/Pitfalls.en.md) §3.16 / §3.17: HTP large outputs
  always zero; ownership int8 precision
- `scripts/build_b28full16.py`: one-shot b28 reproduction