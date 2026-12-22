# b28-60 校准集

b28c512nbt 在 HTP 上量化用的 60 个真实局面输入。**量化是可复现实验的一环**，
没有这份数据就无法逐字节重现 `b28c60.dlc`。

## 内容

| 文件 | 形状 | 字节 | 说明 |
| --- | --- | --- | --- |
| `spatial_0000.raw` … `_0059.raw` | 19×19×22 float32 | 31,768 | 盘面特征（NHWC，引擎送入 dlc 的原始字节） |
| `mask_0000.raw` … `_0059.raw` | 361 float32 | 1,444 | 盘面掩码（0/1） |
| `global_0000.raw` … `_0059.raw` | 19 float32 | 76 | 全局特征（贴目、规则标志等） |
| `input_list.txt` | — | — | 量化器的 `--input_list`，每行 `mask spatial global` |

合计 180 个 raw + 1 个列表，2.3 MB。

## 采集方式

这 60 个局面来自设备上的真实推理 dump：

```bash
# 引擎侧开关（见 cpp/neuralnet/snpebackend.cpp 的 KATAGO_DUMP_INPUTS 分支）
export KATAGO_DUMP_INPUTS=<dir>
# 每次 eval 落盘 spatial_NNNN.raw / mask_NNNN.raw / global_NNNN.raw
```

⚠️ **`_0000` 是预热 eval，恒为空盘**，与请求的局面无关。要拿真实局面的输入，
得取 `_0001` 或更后面的编号。这是采集时踩过的坑，写脚本时注意。

## 用法

```bash
export QAIRT_SDK=D:/DS/tools/qairt/qairt/2.51.0.260929
export PYTHONPATH=$QAIRT_SDK/lib/python
export PATH="$QAIRT_SDK/lib/x86_64-windows-msvc:$QAIRT_SDK/bin/x86_64-windows-msvc:$PATH"

# 1) f32 -> 量化（60 局面）
qairt-quantizer \
  --input_dlc  <MODEL>_f32.dlc \
  --output_dlc b28c60.dlc \
  --input_list calib/b28-60/input_list.txt \
  --act_quantizer_calibration min-max \
  --act_quantizer_schema asymmetric \
  --param_quantizer_calibration min-max \
  --param_quantizer_schema asymmetric \
  --apply_algorithms cle \
  --use_per_channel_quantization \
  --target_backend HTP \
  --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 8 --float_bitwidth 32

# 2) 配套存根（9 字段元数据 + 5 个输出层名）
python scripts/build_b28full16.py plain
```

注意 `--input_list` 里是**相对路径**，要在仓库根目录执行。

## 实测影响

把这 60 个局面和原来的 50 个（`val_mid` 0–49）对比：

- 1780 个张量里 **203 个的量化范围变了**，最大步长比 1.45×
  （例：某中间张量 0…8.316 → 0…12.068）
- **三个输出头（OutputValue / OutputScoreValue / OutputOwnership）范围完全不变**
- 实测选点一致，胜率差 0.1–0.3%，落在 MCTS 自身抖动（同模型重复跑极差 0.6–0.7%）范围内

所以 60 与 50 在使用上看不出差别，但 60 覆盖了更多局面、范围更保守，
**定案用 60**。

## 相关

- `docs/Quantization.md` §七之二：b28 完整图配方
- `docs/Pitfalls.md` §3.16 / §3.17：HTP 大输出恒零、ownership 的 int8 精度问题
- `scripts/build_b28full16.py`：一键复现