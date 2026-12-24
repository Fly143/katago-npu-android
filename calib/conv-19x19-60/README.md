# conv-19x19-60 校准集

> **语言：** 简体中文 · [English](README.en.md)

60 个 19 路盘面的真实输入，用于 KataGo convnet 系模型在 HTP 上的 int8 量化。

**模型无关** —— 任何 19×19、22 输入通道的 convnet 模型（b10 / b15 / b18 / b20 /
b28 / b40 / b60）都能直接用。目录名里的 `conv` 指卷积网络这一族，`19x19` 指棋盘
规格，`60` 指局面数。

## 目录

- [内容](#内容)
- [为什么是通用的](#为什么是通用的)
- [采集方式](#采集方式)
- [用法](#用法)
- [实测影响（b28，60 vs 50 局面）](#实测影响b2860-vs-50-局面)
- [相关](#相关)

## 内容

| 文件 | 形状 | 字节 | 说明 |
| --- | --- | --- | --- |
| `spatial_0000.raw` … `_0059.raw` | 19×19×22 float32 | 31,768 | 盘面特征（NHWC，引擎送入 dlc 的原始字节） |
| `mask_0000.raw` … `_0059.raw` | 361 float32 | 1,444 | 盘面掩码（0/1） |
| `global_0000.raw` … `_0059.raw` | 19 float32 | 76 | 全局特征（贴目、规则标志等） |
| `input_list.txt` | — | — | 量化器的 `--input_list`，每行 `mask spatial global` |

合计 180 个 raw + 1 个列表，2.3 MB。

## 为什么是通用的

dlc 的输入签名是固定的：

```
InputSpatial   1,19,19,22   uFxp_8
InputMask      1,19,19,1    uFxp_8
InputGlobal    1,1,1,19     uFxp_8
```

b10 / b15 / b18 / b20 / b28 / b40 / b60 全部一样（已逐个核对 `snpe-dlc-info`）。
量化器只看输入张量的**数值分布**来决定编码范围，跟权重是哪个模型无关。

所以同一份校准集可以给 b18 用、给 b28 用，也可以给 b40 / b60 用。

## 采集方式

这批局面来自设备上的真实推理 dump：

```bash
# 引擎侧开关（见 cpp/neuralnet/snpebackend.cpp 的 KATAGO_DUMP_INPUTS 分支）
export KATAGO_DUMP_INPUTS=<dir>
# 每次 eval 落盘 spatial_NNNN.raw / mask_NNNN.raw / global_NNNN.raw
```

⚠️ **`_0000` 是预热 eval，恒为空盘**，与请求的局面无关。要拿真实局面的输入，
得取 `_0001` 或更后面的编号。这是采集时遇到的陷阱。

这批局面是在 b28 上 dump 的，但**盘面输入本身不含模型信息**，所以换模型不影响。

## 用法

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

`--input_list` 里是**相对路径**，要在仓库根目录执行。

## 实测影响（b28，60 vs 50 局面）

- 1780 个张量里 **203 个的量化范围变了**，最大步长比 1.45×
  （例：某中间张量 0…8.316 → 0…12.068）
- **三个输出头（OutputValue / OutputScoreValue / OutputOwnership）范围完全不变**
- 实测选点在 r2 / r3 / 空盘三个局面一致，胜率差 0.1–0.3%，
  落在 MCTS 自身抖动（同模型重复跑极差 0.6–0.7%）范围内

结论：更多局面让范围更保守、覆盖更广，但不会改变棋力表现。定案用 60。

## 相关

- `docs/Quantization.md` §九：b28 完整图配方
- `docs/Pitfalls.md` §3.16 / §3.17：HTP 大输出恒零、ownership 的 int8 精度问题
- `scripts/build_b28full16.py`：一键复现 b28