# 陷阱与经验记录

> **语言：** 简体中文 · [English](Pitfalls.en.md)

记录部署陷阱、测试口径误区、量化陷阱现象，按返工成本从高到低排序。

---

## 目录

- [一、部署陷阱](#一部署陷阱)
  - [1.1 App 重装会同时打断三件事](#11-app-重装会同时打断三件事)
  - [1.2 ADSP_LIBRARY_PATH 会被重置](#12-adsp_library_path-会被重置)
  - [1.3 运行目录必须有 hexagon/ 子目录](#13-运行目录必须有-hexagon-子目录)
  - [1.4 files/ 下新建目录的 SELinux label](#14-files-下新建目录的-selinux-label)
  - [1.5 发版验收](#15-发版验收)
- [二、测试口径误区](#二测试口径误区)
  - [2.1 `su <uid>` 测试 ≠ App 真实环境](#21-su-uid-测试--app-真实环境)
  - [2.2 v/s 与 nnEval/s 是两个口径](#22-vs-与-nnevals-是两个口径)
  - [2.3 只看 top-1 会被误导](#23-只看-top-1-会被误导)
  - [2.4 「精度 1.0000」必须先问口径（PC 侧 vs 设备侧）](#24-精度-10000必须先问口径pc-侧-vs-设备侧)
- [三、量化陷阱](#三量化陷阱)
  - [3.1 删除 mask 乘：精度直接跌至 0.81（代价最大的陷阱）](#31-删除-mask-乘精度直接跌至-081代价最大的陷阱)
  - [3.2 `SetOutputLayers` 接受算子名，不接受张量名](#32-setoutputlayers-接受算子名不接受张量名)
  - [3.3 DLC 输入顺序按「图内首次使用」排序](#33-dlc-输入顺序按图内首次使用排序)
  - [3.4 保留的输入必须显式声明形状](#34-保留的输入必须显式声明形状)
  - [3.5 DLC 缓存与 HTP 固件版本绑定](#35-dlc-缓存与-htp-固件版本绑定)
  - [3.6 HTP skel 路径重启后会失效](#36-htp-skel-路径重启后会失效)
  - [3.7 官方存根格式不兼容](#37-官方存根格式不兼容)
  - [3.8 SNPE 库版本必须匹配](#38-snpe-库版本必须匹配)
  - [3.9 16-bit 的准确边界（不要外推）](#39-16-bit-的准确边界不要外推)
  - [3.10 TF 直转的五个陷阱（`onnx_to_tf_pb.py` 已处理）](#310-tf-直转的五个陷阱onnx_to_tf_pbpy-已处理)
  - [3.11 TF 直转的 input_list 列序不同](#311-tf-直转的-input_list-列序不同)
  - [3.12 采集校准数据（ginputresult）](#312-采集校准数据ginputresult)
  - [3.13 dlc 缺 HTP 离线缓存 → 设备端输出恒为量化零点（代价最大的陷阱）](#313-dlc-缺-htp-离线缓存--设备端输出恒为量化零点代价最大的陷阱)
  - [3.14 SNPE runtime id：2 与 3 不可混用](#314-snpe-runtime-id2-与-3-不可混用)
  - [3.15 存根缺 `SNPE_OUTPUT_LAYERS` → 只拿到 1 个输出](#315-存根缺-snpe_output_layers--只拿到-1-个输出)
  - [3.16 tap-split 图在 HTP 上输出恒为零（完整图才行）](#316-tap-split-图在-htp-上输出恒为零完整图才行)
  - [3.17 int8 下 value/ownership 头的精度损失；部分 16-bit 会崩，全 16-bit 可行](#317-int8-下-valueownership-头的精度损失部分-16-bit-会崩全-16-bit-可行)
  - [3.18 从零量化：原始权重 → ONNX 只能用 `katago dumponnx`](#318-从零量化原始权重--onnx-只能用-katago-dumponnx)
  - [3.19 pass 头的层名因模型而异：b18 是 `linear_pass`，b28 是 `linear_pass2`](#319-pass-头的层名因模型而异b18-是-linear_passb28-是-linear_pass2)
  - [3.20 `qairt-quantizer --input_list` 的相对路径按 CWD 解析](#320-qairt-quantizer---input_list-的相对路径按-cwd-解析)
  - [3.21 产物命名要跟模型自己的名字一致](#321-产物命名要跟模型自己的名字一致)
  - [3.22 TF3（transformer）必须走 fp16，int8 精度不够](#322-tf3transformer必须走-fp16int8-精度不够)
    - [3.22.1 为什么不能靠混合精度 / 校准救 int8](#3221-为什么不能靠混合精度--校准救-int8)
    - [3.22.2 逐 block 定位：误差线性累积](#3222-逐-block-定位误差线性累积)
    - [3.22.3 数学限制：动态范围 vs 8-bit 分辨率](#3223-数学限制动态范围-vs-8-bit-分辨率)
    - [3.22.4 为什么 convnet 行、transformer 不行](#3224-为什么-convnet-行transformer-不行)
    - [3.22.5 结论](#3225-结论)
  - [3.23 tflite 路线的陷阱（b10/b15/b20/b40/b60）](#323-tflite-路线的陷阱b10b15b20b40b60)
    - [3.23.1 b20 的 InputGlobal 必须先 flatten](#3231-b20-的-inputglobal-必须先-flatten)
    - [3.23.2 不要手工把 ginputw 的 Gemm 转成 Conv](#3232-不要手工把-ginputw-的-gemm-转成-conv)
    - [3.23.3 量化必须用代表数据集](#3233-量化必须用代表数据集)
    - [3.23.4 不要加 `_experimental_disable_per_channel`](#3234-不要加-_experimental_disable_per_channel)
    - [3.23.5 输出顺序必须是 3,1,4,2,0](#3235-输出顺序必须是-31420)
    - [3.23.6 onnx2tf 必须带 `-osd`](#3236-onnx2tf-必须带--osd)
    - [3.23.7 fold_norm 留下的死节点无害](#3237-fold_norm-留下的死节点无害)
    - [3.23.8 存根的 gzip 字节对不上是正常的](#3238-存根的-gzip-字节对不上是正常的)
  - [3.24 特殊模型的陷阱（M2 / humanv0 / kata9x9）](#324-特殊模型的陷阱m2--humanv0--kata9x9)
  - [3.25 存根缺 ModelPostProcessParams → policy 压平、noResult 虚高](#325-存根缺-modelpostprocessparams--policy-压平noresult-虚高)
  - [3.26 TAP_POST_ACT 与图的切点不一致 → value 输出 [0,0,1]](#326-tap_post_act-与图的切点不一致--value-输出-001)
  - [3.27 换了 .dlc 但输出逐位不变 —— dlc.cache 在作祟](#327-换了-dlc-但输出逐位不变--dlccache-在作祟)
    - [3.24.1 50×50 的 DLC 需要大棋盘引擎](#3241-5050-的-dlc-需要大棋盘引擎)
    - [3.24.2 50×50 的 DLC 支持 1–50 全部棋盘](#3242-5050-的-dlc-支持-150-全部棋盘)
    - [3.24.3 50×50 校准数据要单独造](#3243-5050-校准数据要单独造)
    - [3.24.4 humanv0 必须配 humanSLProfile](#3244-humanv0-必须配-humanslprofile)
    - [3.24.5 不要折掉 humanv0 的 meta 编码器](#3245-不要折掉-humanv0-的-meta-编码器)
    - [3.24.6 kata9x9 要按 19×19 构建](#3246-kata9x9-要按-1919-构建)
    - [3.24.7 大棋盘 DLC 配大棋盘引擎](#3247-大棋盘-dlc-配大棋盘引擎)
- [四、实测无收益的方向（不要重试）](#四实测无收益的方向不要重试)
- [五、精度损失的分解](#五精度损失的分解)
- [六、fp16 速度攻关记录（transformer 系列）](#六fp16-速度攻关记录transformer-系列)
  - [6.1 变量排除](#61-变量排除)
  - [6.2 两个结构性修复](#62-两个结构性修复)
  - [6.3 逐层 profiling](#63-逐层-profiling)
  - [6.4 下一步](#64-下一步)

## 一、部署陷阱

### 1.1 App 重装会同时打断三件事

App 重新安装后引擎突然不能用 SNPE/QNN，排查下来是**三个独立问题叠在一起**，
而且前两个的报错都指向「skel 加载失败」，很容易误判：

| 变化 | 症状 | 修法 |
| --- | --- | --- |
| UID 变了 | 推到 `files/` 下的文件属主不对，App 读不到 | 脚本里**动态取** `stat -c %u:%g <appdir>`，不要硬编码 UID |
| `files/app/hexagon/` 只剩 QNN 的 skel | `libSnpeHtpV73Skel.so` 不见了 | 补 SNPE skel |
| `gtp.cfg` 被重置 | `gtpForceMaxNNSize` 丢失，小棋盘再次崩溃 | 重装后重新写入 |

### 1.2 ADSP_LIBRARY_PATH 会被重置

HYBRID 构建里 `ADSP_LIBRARY_PATH` 会被**重置**。实测日志顺序（同一个进程）：

```
line 2  HYBRID: ADSP_LIBRARY_PATH = /data/data/<pkg>/files/app/hexagon  (我们设的)
line 5  SNPE: incoming ADSP_LIBRARY_PATH = ;/system/lib/rfsa/adsp;...    (两行后就被改回去了)
```

原因是 LiteRT/QNN 的 `globalInitialize()` 在 dlopen 时会触发 **FastRPC 的一次性
初始化**，它读完 `ADSP_LIBRARY_PATH` 就把变量**重写成平台默认值**；之后 SNPE 后端
再设已经太晚，DSP 永远找不到 skel（`loadRemoteSymbols failed with err 4000`）。

**处理方式**（`hybridbackend.cpp`）：
- `resolveHexagonDir()` 优先**从自身库路径推导** App 的 hexagon 目录
  （`/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so` → `/data/data/<pkg>/files/app/hexagon`）
- 一个 `__attribute__((constructor))` 在 **main 之前**设置一次
- `globalInitialize()` 里在 LiteRT 之后、SNPE 之前**再恢复一次**

### 1.3 运行目录必须有 hexagon/ 子目录

**症状**：
```
No backend could validate Op=model.conv_spatial Type=Conv2d error code=3110
SNPE: Build -> FAIL
```

**根因**：引擎不只看 `ADSP_LIBRARY_PATH`，**还会从 cwd（当前工作目录）找 `hexagon/` 子目录**。
目录里没有 `hexagon/`，skel 加载失败。

| 目录 | cwd 下有 hexagon/ | 结果 |
| --- | --- | --- |
| `/data/local/tmp/bench/` | 有 | `Build -> OK` |
| `/data/local/tmp/n1/` | 没有 | `Build -> FAIL` |

**这不是模型问题，也不是环境问题** —— 同一个 DLC、同一个 bin.gz，换目录结果不同。

**解法**：
```sh
ln -s /data/local/tmp/bench/hexagon <运行目录>/hexagon
```

### 1.4 files/ 下新建目录的 SELinux label

`files/` 下新建目录的 SELinux label 会缺 App 的 MLS categories
（App 自己的是 `app_data_file:s0:c134,c257,c512,c768`，新建的是 `s0`），
`restorecon` 也补不回来。

**这类文件应当由 App 自己创建**，或用 `chcon` 复制 App 的完整上下文。

### 1.5 发版验收

引擎必须**自包含**或**完全由 App 提供环境**，不能依赖「用户设备上恰好存在某个 skel」。

**发版前必须做的验收**：在一台**干净安装**的设备上跑完整回归（重装 → 部署 →
实际对局），因为在开发机上「看起来好的」环境往往已经被手工改过。

---

## 二、测试口径误区

### 2.1 `su <uid>` 测试 ≠ App 真实环境

排查「为什么 dlc 加载不了」时，`su <AppUid>` 起的引擎会报几千条
`library "libcdsprpc.so" not found ... in namespace (default)` + skel err4000。
**这些失败是测试方法本身造成的**：

- `libcdsprpc.so`（FastRPC 客户端）**本来就在** `/vendor/etc/public.libraries.txt`
  里，真实 App 的 linker namespace 可以按名访问它
- `su <uid>` 派生的进程用的不是 App 的 classloader namespace：按名搜不到 vendor
  公开库，绝对路径 `/vendor/lib64/...` 也会被拒
- 同样的二进制、同样的模型，`su` 起来满屏报错，App 里跑得好好的

**测试规程**：
- 验证「App 会不会坏」必须**在 App 里操作**，`su <uid>` 只能验证引擎自身逻辑
- 首次加载需为 HTP 编译预留 1–2 分钟，避免将「编译中」误判为「卡死」
- App lib 目录（`/data/app/...`）root 可写但**重装即丢**

### 2.2 v/s 与 nnEval/s 是两个口径

- **`v/s` 含缓存复用**，同一手的 `visits ÷ NN rows` 会随局面变化（1.88 → 5.43）。
  所以 v/s 的波动**不是速度变了**，是缓存命中率变了。
- **`NN evals/s` 才是硬件指标**，稳定反映 NPU 吞吐。

对比时必须用同一口径。

### 2.3 只看 top-1 会被误导

7 局面集上 `mid` 变体 0.9413 最好，换到 60 局面只有 0.9547。
**任何「更优」结论必须先在 60 局面上复现。**

### 2.4 「精度 1.0000」必须先问口径（PC 侧 vs 设备侧）

`docs/Quantization.md` 里的 meanCorr 有**两种完全不同的来源**，混用会得出相反结论：

| 口径 | 怎么测 | 证明什么 |
| --- | --- | --- |
| **PC 侧** | PC 上跑 ORT vs 引擎 `kata-raw-nn` | 转换链路（切图/折叠/量化）无误差 |
| **设备侧** | 设备上跑引擎 dump policy vs ORT float32 | 转换 + HTP 执行整体正确 |

**反例（2026-12-22，b28）**：同一份 dlc，PC 侧 `meanCorr 1.0000`，
设备侧三个 tap 输出恒为量化零点、winrate 恒 0（根因见 §3.13）。

**规矩**：报告精度必须写明「（PC 侧）」或「（设备侧）」。看到「端到端 1.0000」
先确认是不是设备实测 —— 很多历史数据其实是 PC 侧对拍，只是被叫成了端到端。

---

## 三、量化陷阱

### 3.1 删除 mask 乘：精度直接跌至 0.81（代价最大的陷阱）

把图里 114 个 `Mul(x, InputMask)` 全删了，想着「mask 恒为 1，乘了也白乘」。
结果 60 局面 meanCorr 从 **0.9746 掉到 0.8105**。

**根因**：`Mul` 的输出张量在量化图里是**独立编码的物化边界**。删掉它之后 SNPE 会把
`Identity` 消掉、mish 张量失去自己的 int8 编码、被 HTP 融进相邻算子，
激活量程重新标定 —— 精度随之下降。**它不是冗余计算，是量化边界。**

正确做法不是删，而是把 broadcast 换成逐张量常量：

```python
# Mul(x, InputMask) -> Mul(x, const 1.0)
# 保留量化边界，去掉 [1,1,19,19] broadcast
if n.op_type == "Mul" and (n.input[0] == "InputMask" or n.input[1] == "InputMask"):
    other = n.input[1] if n.input[0] == "InputMask" else n.input[0]
    new_nodes.append(helper.make_node("Mul", [other, "fold/one_c"], n.output,
                                      name=n.name + "/cmul"))
```

三种写法实测：

| 写法 | meanCorr | nnEval/s |
| --- | --- | --- |
| 删掉 mask 乘 | 0.8105 | 455.3 |
| 保留 broadcast mask 乘 | 0.9755 | 361.6 |
| **换成 `Mul(x, const 1.0)`** | **0.9755** | **420.6** |

注意 `InputMask` **不能**从图输入删掉 —— 还有 10 个 `Add(x, InputMask)`（gpmaskshift）
在引用它。

### 3.2 `SetOutputLayers` 接受算子名，不接受张量名

SNPE 的 `SetOutputLayers` 传张量名（如 `OutputPolicy`）不会报错，而是**静默返回该张量的输入**，
此时读到的是 mish 之前的值，精度凭空掉几个点。必须传**算子名**。

查算子名的方法：

```bash
qairt-dlc-info -i model.dlc
# 找 APP_READ 那些行，第 2 列就是算子名
```

### 3.3 DLC 输入顺序按「图内首次使用」排序

`snpe-onnx-to-dlc` 重排了输入。`--input_list` 的列序必须按 DLC 实际顺序写，
否则数据喂错通道、精度莫名掉。用 `qairt-dlc-info` 打印实际顺序再对齐。

### 3.4 保留的输入必须显式声明形状

折叠脚本里如果保留某个输入却不给形状，转换器会按默认形状推断，
导致后面 `Add(x, InputMask)` 广播错位。保留几个输入，就显式声明几个。

### 3.5 DLC 缓存与 HTP 固件版本绑定

设备重启后**所有**模型突然报 error 3110，包括之前跑得好的。
原因是 `<dlc>.cache` 是上一次固件编译的产物。修法：

```bash
rm -f <model>.dlc.cache
```

### 3.6 HTP skel 路径重启后会失效

重启后 app 自带的 hexagon skel 与固件不匹配，`ADSP_LIBRARY_PATH` 必须补系统路径：

```
ADSP_LIBRARY_PATH = nativeLib ; HOME/hexagon ; /system/lib/rfsa/adsp ; /system/vendor/lib/rfsa/adsp ; /dsp
```

### 3.7 官方存根格式不兼容

官方 release 的 `.bin.gz` 是完整模型格式，但行结构与本引擎不同：

| 行 | 官方 | 本引擎 |
| --- | --- | --- |
| 0-3 | name / version / inCh / globCh | 同 |
| 4-10 | postProcessParams（7 行浮点） | **trunk** |
| 11 | trunk | 18（块数） |
| 18 | `model.linear_global` | `ginputw` |

**修正三步**：
1. 删掉第 4-10 行（7 行 postProcessParams）
2. `model.linear_global` → `ginputw`（格式相同）
3. 尾部追加 `SNPE_OUTPUT_LAYERS=<节点名,...>`

`build_full18.py` 已自动化这三步。

### 3.8 SNPE 库版本必须匹配

**症状**：`SNPE: DlContainer_OpenBuffer -> FAIL` → `SNPE load failed` → 回退 Eigen。

**根因**：`libSNPE.so` 版本与 DLC 生成时的转换器版本不匹配。

| 库 | 大小 | 结果 |
| --- | --- | --- |
| SNPE 2.39 | 18.5 MB | FAIL |
| **SNPE 2.51** | 27.5 MB | OK |

`14001: Failed to parse platform config` 也是同一根因。

### 3.9 16-bit 的准确边界（不要外推）

**准确说法**：

1. **激活 16-bit 在 HTP 上能跑** —— 只是慢（`act16` 实测 132.7 nnEvals/s，
   相对 int8 的 420.6 是 0.32 倍）
2. **权重 16-bit 不行** —— HTP 对 `conv_spatial` 报 3110
3. **b60 是旧架构（Relu 版），走 tflite 路径** —— 不做 DLC。
   b60 的 16-bit 尝试会被拒（`UFIXED_POINT_16` 输入验证失败），
   但这是 16-bit 的问题，不是 b60 的 DLC 本身
4. **定案是 `gpsum16`** —— 只把 10 个 `gpsum` 张量升 16-bit，速度 420.6
   与 int8 在噪声内，精度 0.9755 → 0.9767

**实测记录**：

| 尝试 | 结果 |
| --- | --- |
| `--act_bitwidth 16`（b18） | 能跑，132.7 nnEvals/s |
| `--weights_bitwidth 16` | 失败：`No backend could validate Op=conv_spatial` |
| b60（Relu 架构） | 走 tflite，不做 DLC |

**不要写「16-bit 只能在 CPU 上跑」** —— 那是 b60 单一场景的结论。

---

### 3.10 TF 直转的五个陷阱（`onnx_to_tf_pb.py` 已处理）

ONNX → TF → DLC 的精度比 ONNX → DLC 高 0.18，但中间有五个陷阱。

**陷阱 1：saved_model 的 graph_def 是空的**

onnx2tf 生成的 saved_model 把计算逻辑包在 `FunctionDef` 里，`graph_def` 只剩
249 个 `Placeholder`。QAIRT 只读 `graph_def`，看不到计算节点。

```python
# 错：graph_def 只有 Placeholder
gd = sig.graph.as_graph_def()          # 249 节点，245 个 Placeholder

# 对：展开 FunctionDef
frozen = convert_to_constants.convert_variables_to_constants_v2(sig)
gd = frozen.graph.as_graph_def()       # 1656 节点，含全部计算
```

**陷阱 2：QAIRT 不支持 Softplus**

Mish 的标准分解是 `Softplus(x) -> Tanh`，但 QAIRT 的 TF 转换器不认 `Softplus`：

```
ERROR_TF_LAYER_NO_INPUT_FOUND: Tanh layer .../Tanh requires at least one input layer
```

改写成 `Log(1 + Exp(x))`（114 个节点）。

**陷阱 3：输入节点名大小写**

onnx2tf 生成的是小写（`inputspatial`），引擎要求 `InputSpatial`/`InputMask`：

```
Neural net: SNPE input layer 'inputmask:0' does not match a KataGo export input
```

**陷阱 4：biasg 的 Conv 名字丢失**

onnx2tf 把 `biasg` 的 Conv 命名成 `tf.nn.convolution_N`，引擎按 `conv1g` 识别：

```
SNPE: cannot identify the three tap outputs by name
```

**关键**：`--out_node` 要指向**实际计算节点**（Conv2D），不是 `Identity` 或
`output/_24x` —— QAIRT 会把 `biasg` 的 Add 融进前面的 Conv2D，输出名取的是 Conv2D。

反查方法：`Identity_1` -> `biasg/bias/921/Add` -> `multiply_541/Mul` -> `convolution_120`。

**陷阱 5：Func/ 命名空间前缀**

`convert_variables_to_constants_v2` 产生的节点名带 `Func/` 前缀，导致引用断裂：

```
ValueError: Node 'PartitionedCall/model/tf.math.tanh/Tanh': Unknown input node
```

去掉前缀即可。

### 3.11 TF 直转的 input_list 列序不同

ONNX 路径：`spatial gembed mask`
**TF 路径：`spatial mask gembed`**

列序错了会报：

```
populateInputTensorFromFiles failed for input tensor with name inputmask_0
```

### 3.12 采集校准数据（ginputresult）

**问题**：`KATAGO_DUMP_INPUTS` 默认转储 `global`（19 维），但 DLC 的 `ginputresult` 输入需要 `cTrunk` 维（b18=384, b28=512）。

**修复**：引擎在转储时检测 `cTrunk` 输入，直接算 `computeGlobalEmbedding` 并转储 `gembed`（`cTrunk` 维）。

**采集步骤**：

```bash
# 1. 设备上有 DLC + 存根（存根必须含 ginputw 块）
# 2. 跑自对弈，转储输入
export KATAGO_DUMP_INPUTS=/data/local/tmp/cal
export KATAGO_SNPE_OUTPUT_LAYERS="<三个输出层名>"
./katago gtp -model m.bin.gz -config gtp.cfg < gtp.txt

# 3. 拉取
adb pull /data/local/tmp/cal ./calib

# 4. 生成 input_list（顺序：spatial mask gembed）
```

**关键**：存根必须有 `ginputw` 块（`19 × cTrunk`）。`make_stub.py` 对 nbt 格式（b18/b28）**不生成** `ginputw`，需要手工补（从 ONNX 的 `model.linear_global.W` 提取）。

**验证**：`cTrunk` 必须匹配（b18=384, b28=512），否则引擎走 `Global` 分支（喂 19 维），DLC 收到错误数据。

### 3.13 dlc 缺 HTP 离线缓存 → 设备端输出恒为量化零点（代价最大的陷阱）

**症状**：模型能加载、`Build -> OK`、`I/O layers: 3 in, 3 out` 正常，
但**三个 tap 输出全是量化零点**：

```
SNPE-DUMP layer=PartitionedCall/OUTG1:0 rawbytes=128,128,128,... converted=0.0000
  STATS n=23104 min=0.0000 max=0.0000 mean=0.0000 std=0.0000
SNPE-DUMP layer=PartitionedCall/OUTP1:0 rawbytes=185,185,185,...
SNPE-DUMP layer=PartitionedCall/OUTV1:0 rawbytes=135,135,135,...
```

`winrate` 恒为 `0.000000`、`policy` 均匀分布（每点 0.00277）。
128 / 185 / 135 分别是三个输出的量化零点（`stepFor0`），即“算出来就是 0”。

**根因**：`qairt-quantizer` 产出的 dlc 只含量化参数，**不含 HTP 离线缓存**。
`Snpe_DlContainer_Open` 能打开、`Build` 也返回 OK，但 HTP 执行时图没有对应的
离线编译产物，结果写回零点。

**日志特征**（有两条，缺一条都可能误判）：

```
SNPE: ValidateCache -> FAIL
SNPE: ErrorCodeGetLastErrorCode -> 1700 (0x6a4)
   error_message=Memory Corruption detected. Backend interface function pointer is NULL
[E/SNPE-DebugLog] [USER_ERROR:DNN_RUNTIME] QnnDsp <E> unexpected GraphHtpSettings option 66
SNPE: Build -> OK          <- 仍然是 OK，极具误导性
```

**修复**：量化后补一步

```bash
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 --set_output_layers <每个输出节点>
```

`--htp_socs` 必须与设备 SoC 一致（SM8550→`sm8550`/v73，SM8850→`sm8850`/v81）。
产物体积会翻倍左右（b28：77 MB → 152 MB），`strings` 能搜到 `sm8550` / `vtcm`。

**误判教训（本次实际踩到）**：

1. **先看 `Build -> OK` 就以为没问题** —— 它确实 OK，但输出是零。
   必须看 `STATS` 的 min/max。
2. **只查量化精度** —— PC 侧 ORT 对拍 `1.0000`，与设备能否运行无关（见
   `docs/Quantization.md` §0.1.2 口径说明）。
3. **怀疑模型/权重坏了** —— 同一份 dlc 用 CPU runtime（`KATAGO_SNPE_CPU=1`）
   跑数值完全正常，说明图与权重都没问题，纯粹是 HTP 缓存缺失。
4. **怀疑 skel 版本** —— 换 v73/v81 skel 都不改变结果。

**A/B 对照方法**（定位时最有用）：

```bash
# CPU runtime：数值正常 -> 图与权重没问题
export KATAGO_SNPE_CPU=1

# 仅 HTP：数值为零 -> 问题在 HTP 路径
export KATA_SNPE_RUNTIMES=3
```

### 3.14 SNPE runtime id：2 才是 HTP，3 是 GPU16

`RuntimeListAdd(n)` 的 n 是 SNPE runtime id。在这台设备的 SNPE 2.51 上实测：

| `RuntimeListAdd(n)` | 实际目标 |
| --- | --- |
| `0` | CPU |
| `1` | GPU |
| **`2`** | **`HTP_V73_SM8550_8MB`（真正的 HTP）** |
| `3` | `GPU16_A740`（GPU fp16，**不是** HTP） |

**2026-12-22 曾误判成 3**：b28 tap-split 在 2 上输出全零，换成 3 就正常了。
但 3 能出正确数值是因为它跑在 **GPU** 上，不是因为 3 才是 HTP。
2 上输出全零的真实原因是 **dlc 缺 HTP 离线缓存**（见 §3.13），
补跑 `snpe-dlc-graph-prepare` 后 2 就正常了。

**结论**：`kRtDsp = 2`（`snpebackend.cpp:113`）。
`snpeapi.h` 里的 `kRuntimeDsp=3` 在这台设备的 SNPE 2.51 上不成立，以日志为准。
诊断手段：日志里 `RuntimeListAdd(2)` 还是 `(3)`，可直接辨别。

### 3.15 存根缺 `SNPE_OUTPUT_LAYERS` → 只拿到 1 个输出

**症状**：

```
SNPE: SetOutputLayers -> skipped (no output layer names)
SNPE: I/O layers: 3 in, 1 out
ERROR: no policy tensor among 1 output(s) (sizes: 46208)
```

**根因**：`.bin.gz` 尾部没有 `SNPE_OUTPUT_LAYERS=` 行。引擎在
`snpebackend.cpp` 里因此跳过 `SetOutputLayers`，SNPE 只暴露图的第一个输出
（`PartitionedCall/OUTV1:0`，128 通道 = 46208 元素），引擎按元素数找不到
policy 张量（期望 `area*cTrunk = 361*512 = 184832`）而抛异常。

**修复**：存根尾部追加（必须是**节点名**，不是张量名，否则报 error 204）

```
SNPE_OUTPUT_LAYERS=PartitionedCall/OUTP1,PartitionedCall/OUTG1,PartitionedCall/OUTV1
```

**注意**：`make_stub.py` / `build_full18.py` 的 `write_stub()` 会自动写这一行；
从别处拷来的存根要手工检查。

---

### 3.16 tap-split 图在 HTP 上输出恒为零（完整图才行）

**症状**：b28 的 tap-split dlc（3 个输出：`OUTP1`/`OUTG1` 各 23104 元素、
`OUTV1` 46208 元素）在 GPU 上输出正确，换到 HTP（runtime=2）后：

```
SNPE: Build -> OK
QnnHtpGraph_execute done. status 0x0     <- 图确实执行了
STATS n=23104 min=0.0000 max=0.0000 mean=0.0000
```

三个输出全是量化零点。用设备上的 `snpe-net-run --use_dsp` 直接跑同一份 dlc
结果相同（`uniq 3`，不是有效分布），所以不是引擎的问题。

**同一份量化数据、同一台设备、同一个 runtime**，把图换成完整图
（head 在图内，5 个输出：361/722/2/6/3 元素）就完全正常。

**结论**：HTP 对**大元素数的多通道输出**支持有问题（23104 = 361×64、
46208 = 361×128）。完整图的输出最大只有 722 元素，全部正常。
所以 b28 必须走完整图，不能走 tap-split。

**排查时走过的弯路**（均已验证无效，不必重试）：

| 尝试 | 结果 |
| --- | --- |
| 删 `.cache` 让设备运行时编译 | 仍全零 |
| `--htp_socs sm8550` / `--htp_archs v73` / `--vtcm_override 8` | 仍全零 |
| 换 `libhta_hexagon_runtime_snpe.so`（aqeng 版） | 仍全零 |
| 补全 `ADSP_LIBRARY_PATH` 里的 `/vendor/lib/rfsa/adsp` | 仍全零 |
| 把 hexagon 加进 `LD_LIBRARY_PATH`（修 skel 符号） | skel 能加载，输出仍全零 |

---

### 3.17 int8 下 value/ownership 头的精度损失；部分 16-bit 会崩，全 16-bit 可行

**症状**：完整图在 HTP 上 policy / value / score 都对（corr 0.985 / 0.997 /
0.989），唯独 **ownership 完全不相关**（corr −0.055）。用 float ONNX 对拍：

| 张量 | float 均值/标准差 | HTP | CPU runtime |
| --- | --- | --- | --- |
| ownership | 0.032 / 0.060 | **0.135 / 0.082** | 0.039 / 0.057 |

HTP 的 ownership 整片偏高 +0.10，且只有 19 个离散值（量化台阶 0.0307），
空间上是块状噪声。

**根因**：value head 的 v1 支路动态范围太大，int8 步长吃掉了 ownership 的
有效位。实测（`snpe-dlc-info`）：

| 张量 | 8-bit 编码范围 | 步长 |
| --- | --- | --- |
| `model.value_head.bias1/bias/1469`（conv1 融合 BN 的输出） | −48.77 … 50.73 | **0.390** |
| `model.value_head.act1/1472` | −0.399 … 50.47 | **0.199** |
| `model.value_head/v1/mask/1473` | −0.399 … 50.47 | **0.199** |

`conv1` 的输出在校准集上**实测达到** ±50（p99.9 ≈ 28…33，不是离群点），
所以 min-max 校准给的就是 0.39 的步长。ownership 是 128 通道 1×1 卷积，
权重最大的 8 个通道在 ±0.2…±1.0，0.39 的输入误差直接放大成 0.1…0.3 的输出误差。

**为什么 value 头看起来没事**：value 走 `v1/mask → gpsum → gpmean`，是**空间平均**，
逐元素误差在平均中被抵消。ownership 不做平均，因此只有它出现偏差。

**但「相关性」是个会骗人的指标** —— 见下面的胜率对拍。

**修复尝试**：把 v1 支路升到 16-bit（`--quantization_overrides` 里给这几个张量
`bitwidth: 16`）。相关性确实上去了：

| 方案 | policy | ownership | value | score | nnEvals/s |
| --- | --- | --- | --- | --- | --- |
| 全 8-bit | 0.9848 | −0.0551 | 0.9973 | 0.9885 | 181.3 |
| v1 支路 16-bit（4 个） | 0.9841 | 0.7191 | 0.9993 | 0.9339 | 180.1 |
| v1 + gp 支路 16-bit（10 个） | 0.9841 | 0.7191 | 0.9935 | 0.9661 | 180.1 |
| 整个 value head 16-bit（14 个） | 0.9841 | 0.7191 | 0.8432 | 0.6440 | — |

**但胜率对拍打穿了它**（空盘，komi 7.5，中国规则，800 访，`analysis` 命令）：

| 方案 | winrate（黑） | scoreLead（黑） | 基准 = CPU runtime |
| --- | --- | --- | --- |
| CPU runtime（float） | **0.3403** | −0.840 | — |
| 全 8-bit | **0.3385** | −1.164 | 胜率误差 −0.2% |
| v1 支路 16-bit（4 个） | 0.1714 | −3.376 | 胜率误差 **−17%** |
| v1 + gp 支路 16-bit（10 个） | 0.1773 | −1.416 | 胜率误差 **−16%** |

**结论：不要用 16-bit 修 ownership。** 相关性 0.72 掩盖了胜率 −16% 的事实 ——
value 头的 logit 被系统性压低（空盘 win logit：float 2.467，8-bit 3.178，
16-bit 1.408），而 winrate 是 logit 的非线性函数，0.5 的 logit 误差就是十几个
百分点的胜率误差。

**上面这些尝试有一个共同点：都是「部分 16-bit」，全部失败。**

原因是 HTP 对**输入是 8-bit** 的算子会强制输出 8-bit —— `--quantization_overrides`
里的 `bitwidth: 16` 只是 encoding 元数据，实际计算仍受上游输入位宽限制。
所以混合精度下 value 头拿不到精度提升，反而因为中间的 requantization
引入额外误差。这也是为什么「相关性上去了、胜率却崩了」。

**全 16-bit 激活则是另一回事**（`--act_bitwidth 16`，所有激活一起升）。
SM8550，b18，同一 6 子局面，`kata-raw-nn 0`：

| 方案 | whiteWin | whiteLead | varTimeLeft | policy max |
| --- | --- | --- | --- | --- |
| 设备 float DLC | 0.6226 | 1.196 | 47.978 | 0.2896 |
| 全 16-bit | **0.6189** | **1.091** | **47.707** | **0.2993** |
| 桌面全精度 | 0.6157 | 0.976 | 48.463 | 0.3049 |
| 全 8-bit | 0.7971 | 2.448 | 27.726 | 0.1939 |

全 16-bit 的 value 头与全精度参照吻合（whiteWin 差 0.5%，8-bit 差 29%），
policy 也更好。

与桌面全精度的**相关性**（同一局面，361 点）：

| 方案 | policy corr | ownership corr |
| --- | --- | --- |
| 全 8-bit | 0.9072 | **0.6621** |
| 全 16-bit | **0.9986** | **0.9957** |

8-bit 的 ownership 相关性只有 0.66 —— 这就是上面「空间上是块状噪声」的量化。
全 16-bit 把它拉到 0.996。

代价是速度（3×2000 visits，热缓存，SM8550）：

| 方案 | 耗时 |
| --- | --- |
| 全 8-bit | 10 秒 |
| 全 16-bit | 25 秒 |

**结论修正：8-bit 与 16-bit 是精度/速度的取舍，不是「16-bit 一定坏」。**

* 对局 / 追求速度 → 全 8-bit（value 头有偏差，但选点正确）
* 复盘 / 教学 / 形势判断 → 全 16-bit（value 与 ownership 都准，慢 2.5×）

`build_full18.py` 的 `QUANT_ACT_BITWIDTH=16` 环境变量可切到 16-bit。

**如果以后要兼顾两者**，方向是：
1. 把空盘/开局局面加进校准集（当前 50 个校准局面里没有空盘，导致
   `OutputValue` 编码上限 3.178 低于空盘的 3.240，8-bit 直接截断）——
   这一步能改善 policy，但对 value 头无效（已实测）；
2. 把 ownership 头单独切出来在 CPU 上算 float —— 但它需要
   `v1/mask`（128×361 = 46208 元素）作为输出，HTP 对大输出会恒为零点（§3.16），
   所以这条路目前走不通。

**验证 winrate 视角的方法**（`reportAnalysisWinratesAs` 未配置时 perspective =
`C_EMPTY`，`flipFactor = -1`，所以 `winrate` 是**轮到走的那一方**的）：
构造一个黑棋明显优势的局面（黑 9 子 + 白全 pass），实测
`currentPlayer=B, scoreLead=+23.6, winrate=0.9925` —— 确认 `winrate` 是黑棋的。

---

### 3.18 从零量化：原始权重 → ONNX 只能用 `katago dumponnx`

**症状**：用 `python/export_model_pytorch.py -checkpoint <xxx>.bin.gz` 导出，
报 `_pickle.UnpicklingError: invalid load key, 'k'`（或先报 `\x1f`）。

**根因**：`export_model_pytorch.py` 是给**训练 checkpoint**（torch pickle）用的。
KataGo 发布的 `.bin.gz` 是**模型文件**（文本头 + `@BIN@` + 裸权重），不是 pickle。
`\x1f` 是 gzip magic（没解压），`'k'` 是模型名首字母（解压了但格式不对）。

**正确做法**：

```bash
# 1) .bin.gz 先解压（导出工具不吃 gzip）
gunzip -c kata1-b18c384nbt-xxx.bin.gz > kata1-b18c384nbt-xxx.bin

# 2) 用引擎自带的 dumponnx 子命令
./build-win/katago.exe dumponnx \
  -model kata1-b18c384nbt-xxx.bin \
  -out b18_orig.onnx \
  -nn-x-len 19 -nn-y-len 19
```

`dumponnx` 需要 `USE_ONNX_EXPORT=ON` 编译（`build-win.bat` 已带）。
产物签名固定：`InputSpatial 1,22,19,19` / `InputMask 1,1,19,19` /
`InputGlobal 1,19,1,1`，输出 5 个（Policy / PolicyPass / Value / ScoreValue / Ownership）。

**顺带修复的陷阱**：`python/katago/train/load_model.py` 的 `torch.load` 在 PyTorch 2.6+
需要显式 `weights_only=False`（2.6 把默认改成了 `True`，KataGo checkpoint 里的
defaultdict 会被拒）。已修。

---

### 3.19 pass 头的层名因模型而异：b18 是 `linear_pass`，b28 是 `linear_pass2`

**症状**：b28 的存根直接套到 b18 上，`Build -> FAIL`，`error_code=204`。

**根因**：存根第 9 行的 `SNPE_OUTPUT_LAYERS` 写的是**层名**，而两个模型的
pass 头链表深度不同：

| 模型 | pass 头最后一层 | 说明 |
| --- | --- | --- |
| b18 | `model.policy_head.linear_pass` | 单层，直接出 2 通道 |
| b28 | `model.policy_head.linear_pass2` | 两层，`linear_pass` 是 192→64 的中间层 |

b28 的 `linear_pass` 输出是 64 元素的偏置张量（`bias/1462`），拿它当 pass 输出
会让 `OutputPolicyPass` 变成 64 维而不是 2 维 —— 引擎按元素数识别输出时会认错。

**做法**：写存根前先查询该模型的实际层名，不可照搬：

```bash
snpe-dlc-info -i <model>.dlc | grep APP_READ | awk -F'|' '{print $3}'
```

b18 的 `SNPE_OUTPUT_LAYERS`：
```
model.policy_head.conv2p,model.policy_head.linear_pass,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```
b28 的：
```
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

---

### 3.20 `qairt-quantizer --input_list` 的相对路径按 CWD 解析

**症状**：`Failed to open input file: calib/conv-19x19-60/mask_0000.raw`，
但文件明明存在。

**根因**：`--input_list` 里的相对路径按**进程当前工作目录**解析，不是按
input_list 所在目录。从仓库根目录跑没问题，换个目录跑就找不到。

**做法**：本地跑用绝对路径版本，或者 `cd` 到仓库根目录再执行。
仓库里的 `input_list.txt` 保持相对路径（可移植），临时用绝对路径版本。

---

### 3.21 产物命名要跟模型自己的名字一致

**症状**：同一个 b28 出现 `b28c60`、`b28c512nbt`、`kata1-b28c512nbt-…` 三个名字，
设备上三份文件并存，加载时选错。

**根因**：图省事用了短名。存根第 1 行是模型名，引擎拿它做日志/缓存标识；
文件名最好和它一致。

**做法**：`<model-name>.dlc` + `<model-name>.bin.gz` 同名成对，`<model-name>`
用模型自己的名字（`kata1-b28c512nbt-s13255194368-d5935380940`），
不要另起短名。多个变体用**子目录**区分，不要改文件名。

---

### 3.22 TF3（transformer）必须走 fp16，int8 精度不够

**症状**：TF3 的 int8 版 Build OK、5 个输出都在，但 value head 的输出
与 float 基准完全不符：

```
float32 基准 : [-0.2568, 0.4460, -9.7097]
int8 CPU     : [-0.2664, 0.4439, -9.9441]   <- 量化本身是对的
int8 HTP     : [ 1.1542, -0.9767, -9.9441]   <- 前两个值反转
fp16 HTP     : [-0.2678, 0.4546, -9.6562]   <- 正确
```

**排查路径**（逐层 dump，`snpe-net-run --debug` 输出全部层为 float32）：

| 张量 | CPU vs HTP 的 corr |
| --- | --- |
| `act_trunkfinal`（主干输出） | **0.698** |
| `model.value_head.conv1` 之后 `act1` | 0.502 |
| `model.value_head/v1/mask` | 0.502 |
| `model.value_head/v/gpconcat` | 0.510 |
| `OutputValue` | −0.156 |

**根因**：不是 value head 的 bug，是 **transformer 主干在 int8 下精度不足**。
主干输出 corr 只有 0.698，误差经 11 层 attention 逐层累积，到 value head
已经完全没有相关性。convnet（b18/b28）没这个问题，因为它们的卷积层
对 int8 友好；transformer 的 attention（Softmax + 大动态范围的 QKᵀ）不行。

**排除过的假设**（都无效）：
- 怀疑 `gpsum` 量程过大（−99…1486，int8 步长 6.22）→ 改图先除 `mask_sum`
  再 reduce，`gpsum` 范围降到 −0.276…4.117（步长 0.017），value **仍然错乱**
- 怀疑 `bias2.b` 的 param encoding 记错（实际 ±0.9，dump 出来是 ±36001）→
  手工修正成对称 ±0.91，value **仍然错乱**
- 怀疑 NCHW/NHWC 布局 → 两种布局都一样错
- 怀疑 value head 的 `Concat` → 算子结构与 fp16 版逐项相同

**结论**：TF3 用 fp16。速度不是代价 —— fp16 反而更快：

| 版本 | Conv2d | nnEvals/s | value |
| --- | --- | --- | --- |
| **fp16（RoPE 修复后）** | **79** | **32.40** | ✅ 正确 |
| int8 | 13 | 18.99 | ❌ 错乱 |
| fp16（RoPE 修复前） | 13 | 6.15 | ✅ 正确 |

**前提**：必须用**重新构建过的** `katago.exe`。RoPE 的 split-half 修复在
`onnxmodelbuilder.cpp`（2026-12-17）；旧 exe（2026-11-18）导出 swap-Gather
变体（Conv 13 / Gather 66 / Split 0），fp16 只有 6.15。新 exe 导出
Conv 79 / Gather 0 / Split 33，fp16 32.40。

`scripts/build_tf3_fp16.py` 会在导出后数 Gather/Split 并告警。

#### 3.22.1 为什么不能靠混合精度 / 校准救 int8

换用新引擎（Conv 79）后 int8 速度其实很快 —— **41.37 nnEvals/s，比 fp16 快 28%**。
问题是精度。以下是全部尝试（r2 局面，float32 基准 `R3 / 0.7102`）：

| # | 方案 | 速度 | policy corr | value | 选点/胜率 |
| --- | --- | --- | --- | --- | --- |
| — | **fp32 基准** | — | 1.0 | `[-0.257, 0.446, -9.710]` | R3 / **0.7102** |
| — | **fp16（定案）** | **32.40** | 1.00000 | `[-0.268, 0.455, -9.656]` | R3 / **0.7013** |
| 1 | 全 int8（per-channel） | 41.37 | 0.9095 | 错乱 | R3 / 0.5490 |
| 2 | **int8 + per-row 量化** | **41.52** | **0.9614** | 错乱 | — |
| 3 | mse 校准 | — | 0.9712 | 错乱 | **B5**（错）/ 0.6077 |
| 4 | percentile 校准 | — | 0.9653 | 错乱 | — |
| 5 | 主干全 16-bit | Build FAIL | — | — | `MatMul ... error code=3110` |
| 6 | 混合精度（923 张量 16-bit） | 19.35 | 0.9645 | 错乱 | R3 / 0.5613 |
| 7 | RmsNorm 16-bit | 19.35 | 0.9645 | 错乱 | R3 / 0.5613 |
| 8 | value head 16-bit | 41.45 | 0.9126 | 错乱 | — |
| 9 | 权重 16-bit + 激活 8-bit | Build FAIL | — | — | `conv_spatial` 不支持 |
| 10 | 放宽 297 个张量编码范围 | 41.24 | 0.8995 | 错乱 | — |
| 11 | GPU 后端 | No backend | — | — | TF3 图在 GPU 不可用 |

**注意 per-row 量化（#2）**：`--use_per_row_quantization --enable_per_row_quantized_bias`
把 policy corr 从 0.9095 提到 0.9614，速度不变。**这是 int8 最好的 policy 精度**，
但 value 依然错乱。

**为什么 policy 0.96 够用、value 不够**：policy 有 361 个值，误差被统计平均；
value 只有 3 个 logit，win/loss 差距仅 0.7，**0.5 的误差就导致符号反转**。

#### 3.22.2 逐 block 定位：误差线性累积

| block | corr | | block | corr |
| --- | --- | --- | --- | --- |
| 0 | 0.9947 | | 6 | 0.9586 |
| 1 | 0.9927 | | 7 | 0.9532 |
| 2 | 0.9931 | | 8 | 0.9415 |
| 3 | 0.9828 | | 9 | 0.9051 |
| 4 | 0.9801 | | 最终 | 0.717 |
| 5 | 0.9769 | | | |

**每层掉 0.5%，11 层累积到 0.90。** 要最终 0.99，每层需 0.999 —— int8 给不了。

block 0 内部（这一步推翻了「MatMul 是瓶颈」的直觉）：

| 层 | corr |
| --- | --- |
| qkvproj (Conv) | 0.9974 |
| scores (**MatMul**) | **0.9975** ← MatMul 其实没问题 |
| probs (Softmax) | 0.9974 |
| **V 切片** | **0.9860** |
| **sv (MatMul)** | **0.9669** ← 最差 |

#### 3.22.3 数学限制：动态范围 vs 8-bit 分辨率

| 张量 | float 真实范围 | 编码范围 | 步长 | 相对精度 |
| --- | --- | --- | --- | --- |
| qkvproj | −8.65..6.86 | −6.77..6.21 | 0.051 | 0.6% |
| vs | −3.02..3.07 | −6.77..6.21 | 0.051 | 1.7% |
| **sv** | **−2.73..2.82** | −1.34..1.44 | 0.011 | **0.4%** |

`sv` 的 256 个级别覆盖 5.6 的范围 → 步长 0.022 → 相对精度 0.8%。

**这是死结**：放宽编码 → 步长变大 → 精度降低（实测 #10 反而更差）；
收紧 → 截断。两者不可兼得。

#### 3.22.4 为什么 convnet 行、transformer 不行

- **convnet（b18/b28）**：18-28 层，但每层是卷积，**残差连接让误差不累积**
- **transformer**：11 层 attention，**每层全局重新混合**，误差线性叠加

int8 的 0.5%/层 × 11 层 = 5% 的累积误差，这就是主干 0.717 的来源。

#### 3.22.5 结论

**int8 在 TF3 上不可行，是数学限制不是工程问题。** fp16 是唯一可行方案。

若将来要重试，只有两个方向（都未实施）：
1. 改 ONNX 拆分 `qkvproj`，让 V 有独立编码（0.986→0.993）——
   但 sv 的 0.9669 和 qkvproj 的 0.9974 仍在，修完 V 也到不了 0.99
2. 等 HTP 驱动/SDK 支持 MatMul 16-bit（硬件层面，我们改不了）

### 3.23 tflite 路线的陷阱（b10/b15/b20/b40/b60）

tflite 路线和 DLC 路线是两套完全不同的工具链，遇到的陷阱也不同。
入口统一是 `scripts/build_tflite.py`，下面每一条都是实际踩过的。

#### 3.23.1 b20 的 InputGlobal 必须先 flatten

b20 的 `InputGlobal` 是 rank4 `[1,19,1,1]`，而 TFLite 的 PTQ 会把
`[batch,19,1,1]` + Conv1x1 误读成 NHWC（`C=1`），直接报：

```
input_channel % filter_input_channel != 0 (1 != 0)
```

加 `--flatten` 走 `flatten_global_input.py`，把 `InputGlobal` 改成
rank2 `[batch,19]`、`ginputw` 改成 `MatMul + Reshape`。

b10/b15/b40/b60 的 `InputGlobal` 是 rank4 但**不需要** flatten
（它们的 Conv1x1 输入通道数能被正确识别）。判断方法：看
`onnx2tf` 后 SavedModel 的签名，`InputGlobal` 是 `(1,19)` 才需要 flatten。

#### 3.23.2 不要手工把 ginputw 的 Gemm 转成 Conv

`pipeline.py` 里有一段注释写得很清楚：手工转 `ginputw` 的 Gemm 会让
b20 掉 0.026 精度（meanCorr 0.9518 → 0.9257），分区数还不变。
onnx2tf 自己会把 Gemm 转成 `FULLY_CONNECTED`，这是 b20 唯一保留的
一个 FC 算子，精度最好。

#### 3.23.3 量化必须用代表数据集

不要手填 min/max。KataGo 的输入分布跨度很大（`InputMask` 是 0/1，
`InputSpatial` 是归一化后的 ±1 左右），手填范围会把有效位浪费在空区间。
用 `calib/cal_rep`（300 局真实局面）跑一遍，让 TFLite 自己统计。

#### 3.23.4 不要加 `_experimental_disable_per_channel`

保持 TF 默认（per-tensor）。加了之后产物和 `go/newfolder/3/` 对不上。
（早期实验记录中曾写作“这是关键参数”，该结论有误，已推翻。）

#### 3.23.5 输出顺序必须是 3,1,4,2,0

onnx2tf 出来的输出顺序是
`[PartitionedCall:0..4]`，引擎期望的是
`[OutputPolicyPass, OutputPolicy, OutputValue, OutputScoreValue, OutputOwnership]`
对应的旧位置 `[3,1,4,2,0]`。顺序错了引擎会读出乱码，但不报错。

#### 3.23.6 onnx2tf 必须带 `-osd`

`-osd`（output signature detection）让 onnx2tf 正确识别 5 个输出。
不带的话输出签名会错，后面 `reorder` 找不到 `PartitionedCall:*`。

#### 3.23.7 fold_norm 留下的死节点无害

`fold_norm.py` 只做局部重连，不做 dead-code elimination，会留下
已经没人用的 `Mul`/`Add`（b20 会多 22 个 `norm2/scale`）。
onnx2tf 会忽略死节点，最终 tflite 逐字节不变。**不要**为了“干净”
去加 DCE —— 那反而会改变图，得不偿失。

#### 3.23.8 存根的 gzip 字节对不上是正常的

`go/newfolder/3/` 的 `.bin.gz` 是 gzip level 9 + 当时的时间戳压的，
`make_stub.py` 用 level 6 + `mtime=0`（为了可复现）。
**解压后的内容逐字节一致**，引擎只读解压内容，不影响加载。
如果一定要字节一致，用 `--name=` 对齐模型名后自己压一遍即可。

### 3.24 特殊模型的陷阱（M2 / humanv0 / kata9x9）

#### 3.24.1 50×50 的 DLC 需要大棋盘引擎

`build-win/katago.exe` 是 `COMPILE_MAX_BOARD_LEN=19`，导出 50×50 会报：

```
Board size must be between 2 and 19
```

要用 `build-onnx-big/katago.exe`（`-DUSE_BIGGER_BOARDS_EXPENSIVE=1` 编的）。

反过来，50×50 的 DLC 也**只能**用大棋盘引擎加载 —— 标准版引擎的
`Board::MAX_LEN = 19`，`nnXLen` 最多 19，撞上图要求的 2500：

```
SNPE input 'InputMask' expects 2500 elements, engine has 361
```

#### 3.24.2 50×50 的 DLC 支持 1–50 全部棋盘

不是只支持 19–50。DLC 输入固定 50×50，配 `gtpForceMaxNNSize = true`
（`nnXLen = nnYLen = Board::MAX_LEN`），小棋盘 padding 进 50×50。

实测：50×50 走 `AZ50`、13×13 走 `N12`、9×9 走 `A5`，全部正常。

#### 3.24.3 50×50 校准数据要单独造

`calib/conv-19x19-60/` 只有 19×19。直接拿来量化 50×50 会报：

```
Netrun failure while generating activations!
```

把 19×19 的 padding 到 50×50（居中，offset 15）即可。

#### 3.24.4 humanv0 必须配 humanSLProfile

version 15 + `metaEncoderVersion = 1` 的模型（`b18c384nbt-humanv0`）有
`InputMeta [1,192,1,1]`。不配 `humanSLProfile` 会直接 fatal：

```
SGFMetadata is required for b18c384nbt-humanv0 but was not initialized.
Did you specify humanSLProfile=... in katago's config or via overrides?
```

档位：`proyear_1800..2023` / `rank_9d..20k` / `preaz_9d..20k` / `rank_5d_3k`。

#### 3.24.5 不要折掉 humanv0 的 meta 编码器

有人（包括我）会想把 `InputMeta` 折成常量，让 DLC 变回 3 输入。
**不要这么做** —— 那等于废掉元数据条件化，模型退化成普通 b18。

引擎的 SNPE 后端现在支持 `InputMeta`（从 `rowMetaBuf` 取，NNEvaluator
已按 `humanSLProfile` 算好），不需要折。

#### 3.24.6 kata9x9 要按 19×19 构建

9 路模型按 9×9 构建 DLC 只能用于 9×9。按 19×19 构建 + `gtpForceMaxNNSize`
才能 9/13/17/19 共用。

#### 3.24.7 大棋盘 DLC 配大棋盘引擎

引擎有两个变体，`Board::MAX_LEN` 是**编译期常量**：

| 引擎 | `MAX_LEN` | 适用 |
| --- | --- | --- |
| `libkatago.so` | 19 | ≤19 路 |
| `libkatago_large_boards.so` | 50 | 20–50 路 |

用错会报：

```
SNPE input 'InputMask' expects 2500 elements, engine has 361
```

即 50×50 的图配了 19 路的引擎（`nnXLen = 19`）。

实测大棋盘引擎 + M2 50×50 DLC：

```
Loaded neural net with nnXLen 50 nnYLen 50
= AZ50    (50×50)
= N12     (13×13)
= A5      (9×9)
```

`gtpForceMaxNNSize = true` 让 `nnXLen = nnYLen = Board::MAX_LEN`，
小棋盘 padding 进大图，所以一个 50×50 的 DLC 覆盖 1–50 路。

---

### 3.25 存根缺 `ModelPostProcessParams` → policy 压平、noResult 虚高

**症状**（SM8550 实测）：

| 指标 | 修复前 | 修复后 | 全精度参照 |
| --- | --- | --- | --- |
| policy 峰值 | 0.0071 | **0.1939** | 0.3049 |
| policy 最低 | 0.0022 | **0.000015** | 0.000009 |
| noResult | 0.1897 | **0.000954** | 0.001091 |
| ownership | 全零 | −0.741…0.701 | −0.769…0.776 |

policy 的**排序完全正确**（top-5 与参照逐位相同），只是幅度被压平约 9 倍，
所以从棋力表现上不容易发现，只有拿 `kata-raw-nn` 与全精度对拍才看得出来。

**根因**：9 字段存根只描述模型结构，`desc.postProcessParams` 一直是
`ModelDesc` 的默认值（全 1.0）。真实模型需要：

```
tdScore 20, scoreMean 20, scoreStdev 20, lead 20,
varianceTime 40, shorttermValueError 0.25, shorttermScoreError 150,
outputScaleMultiplier 8
```

`outputScaleMultiplier = 8` 是 **scale8 激活缩放的补偿**（`desc.cpp:2886`）：
导出图把激活除以 8，消费端必须乘回 8。ONNX 后端在 `createComputeContext` 里
做（`onnxbackend.cpp:125`），SNPE 后端没有。

**排查路径**（按此顺序可快速收敛）：

1. 怀疑 int8 精度 → 用 f32 DLC 在设备上跑，输出与 int8 逐位相同 → **排除**
2. 怀疑 `pool_rewrite.py` 未应用 → 应用后 policy 仍 0.0098 → **排除**
3. 怀疑 `dumponnx` 导出图本身 → onnxruntime 跑同一张图得 0.0045（与设备一致），
   但 `katago.exe` 加载**同一个 ONNX 文件**得 0.088 → **差异只可能来自
   postProcessParams**

**修复**：存根扩到 18 字段（见 `docs/Quantization.md` §9.8），
`scripts/build_full18.py` 自动从 ONNX 元数据 `katago.postProcess.*` 写入；
已有存根用 `scripts/stub_add_postprocess.py` 补。

**注意第 10 字段 `metaEncoderVersion` 必须写**（无 InputMeta 写 `0`）。
少写会让第 11 字段被误读成 `metaEncoderVersion`，引擎报
`model failed to parse varianceTimeMultiplier`。

---

### 3.26 `TAP_POST_ACT` 与图的切点不一致 → value 输出 `[0,0,1]`

**症状**：tap-split 模型能加载、policy 正常、`whiteOwnership` 也有值，但
`whiteWin = 0.000000`、`whiteLoss = 0.000000`、`noResult = 1.000000`，
`whiteLead ≈ 0`，`varTimeLeft` 只有 0.006。看起来像 value 头整体失效。

**根因**：存根里的 `TAP_POST_ACT=v` 声明「value tap 已在图内激活」，CPU 侧的
`computeNNHeadTaps` 于是只走 `actMask`、**跳过 `bnRelu`**（见 `nnhead.cpp`）。
但 `cut_taps.py` 切的是 `model.value_head.conv1/944`，那是 `Conv2d` 的输出 ——
**归一化和激活都还在图外**。少了这一次 `bnRelu`，value 的数值完全错了。

**实测对比**（b18，同一 6 子局面）：

| 存根 | whiteWin | whiteLead | varTimeLeft |
| --- | --- | --- | --- |
| 带 `TAP_POST_ACT=v` | **0.000000** | **−0.000** | **0.006** |
| 不带（我们的切点） | **0.758894** | **2.862** | **35.835** |

**修复**：把存根里的 `TAP_POST_ACT` 行删掉。我们的三个 tap
（`conv1p` / `biasg` / `value conv1`）**全部在激活之前**，一个都不该声明。
只有将来把切点后移到激活之后，才需要按实际情况写 `p` / `g` / `v`。

**排查线索**：`split model detected, head weights loaded` 只说明 head 权重解析成功，
**不代表 `TAP_POST_ACT` 与图匹配**。value 三件套全 0 / 1 是这条的典型指纹。

---

### 3.27 换了 `.dlc` 但输出逐位不变 —— `dlc.cache` 在作祟

**症状**：把 int8 的 DLC 换成 16-bit，重测后输出**完全相同**（连 policy 的
每一位都一样）。会误判成「16-bit 没生效」或「引擎缓存了图」。

**根因**：引擎在 `.dlc` 旁边生成 `xxx.dlc.cache`（HTP 离线缓存）。
**只要 cache 存在，引擎就读 cache，不看 `.dlc`**。换文件不会自动失效。

**实测**：int8 与 16-bit 两次运行输出一模一样；`ls` 看到
`kata1-b18c384nbt-*.dlc.cache`（55,739,520 字节，时间戳是旧那次）。
删掉后立刻变成 16-bit 的结果（whiteWin 0.759 → **0.630**）。

**修复**：

```bash
adb shell "su -c 'rm -f /path/to/*.dlc.cache'"
```

**判据**：同一模型两次不同配置的运行给出逐位相同的输出，几乎一定是 cache 没清。
部署时把 `.dlc` 与 `.dlc.cache` 一起替换，或者干脆只留 `.dlc` 让引擎重建。

---

### 3.28 存根 `ginputw` 的布局必须是 `[ic][oc]`，写成 `[oc][ic]` 会让 gembed 全错

**症状**：b28 tap-split 模型设备端 whiteWin 0.057（参考 0.631）、policy corr 0.755、
ownership 全错；但 policy 的**形状**、三个 tap 的**名字与通道数**、头部权重解析
全部正常，日志里没有任何报错。

**根因**：`ginputw` 是 `model.linear_global.W` 的转置。ONNX 里它是
`[oc, ic, 1, 1] = [cTrunk, 19, 1, 1]`，而引擎的 `computeGlobalEmbedding`
按 `gInputW[i * cTrunk + oc]` 读，即 **`[ic][oc] = [19, cTrunk]`**。

手工拼存根时若直接 `W.reshape(cTrunk, 19).tobytes()`（少一个 `.T`），
引擎算出的 `ginputresult` 与真值的相关性只有 **0.0006** —— 等于给 DLC 喂了
一个随机全局嵌入。主干输出的**空间结构**还在（所以 policy 看着"像"），
但数值全偏，value 头放大后直接崩。

**判据**（一行 python，不必上设备）：

```python
flat = <存根里 ginputw 的 19*cTrunk 个 float>
W    = onnx 的 model.linear_global.W.reshape(cTrunk, 19)
np.corrcoef(flat.reshape(19, cTrunk).ravel(), W.T.ravel())[0,1]   # 必须 ≈ 1.0
np.corrcoef(flat.reshape(cTrunk, 19).ravel(), W.ravel())[0,1]     # 若这个是 1.0，就是写反了
```

**做法**：不要手写存根。`scripts/make_stub.py` 会**原样保留**模型文件里
已有的 `ginputw` 块（b18/b28 的完整模型文件里都有），布局天然正确；
只有模型文件里确实没有时才用 `scripts/add_ginputw.py`（它带 `.T`）。
tap 存根 = `make_stub.py` 的产物 + 末尾追加一行 `SNPE_OUTPUT_LAYERS=...`。

**实测**：修正后 policy corr 0.755 → **0.944**，whiteWin 0.057 → **0.403**
（f32 tap 为 0.665，参考 0.631）。

---

### 3.29 b28 的 pass 支路是两层，CPU 头只实现单层 → pass 概率错 4 个数量级

**症状**：b28 tap-split 的 `policyPass` 恒为 0.075，参考值 0.000004。
policy 的 361 个盘面点全部正常，只有 pass 这一项错。

**根因**：`modelVersion >= 15` 的模型（b28）policy 头的 pass 支路是两层：

```
linear_pass (3*cP1 -> numPass)  ->  +linear_pass_bias  ->  act(mish)  ->  linear_pass2 (numPass -> 2)
```

b18（version 14）只有一层 `linear_pass (3*cP1 -> 2)`。
`nnhead.cpp` 原来只实现单层，把 b28 的 `linear_pass`（192→64）当成 pass 输出，
取第 0 个元素当 logit —— 那是中间层的偏置，不是 pass logit。

**做法**：`NNHeadWeights` 增加 `gpoolToPassBias` / `gpoolToPass2`，
`loadNNHeadWeights` 解析 `model.policy_head.linear_pass_bias` 与 `linear_pass2`，
`passLogitFrom()` 按 `gpoolToPass2` 是否为空自动选单层/两层。
注意 `linear_pass` 之后紧跟 `act_pass` 与 `ACTIVATION_MISH` **两个**标记行，
按行数硬算偏移会错位。

**实测**：`policyPass` 0.075258 → **0.000011**（参考 0.000004）。

---

### 3.30 int8 的精度损失是量化的固有代价，不是 tap-split 造成的（10 局面定量）

**问题**：b28 tap-split int8 的 `whiteWin` 从 f32 的 0.665 掉到 0.403，
是 tap 切分引入的，还是 int8 本身的损失？

**做法**：把**完整图**（非 tap）也用同一套参数量化，与 tap 图在同样的 10 个局面上对照。
完整图必须用**元数据存根**（第 5 行不是 `trunk`），且第 9 行写**层名**而不是张量名：

```
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,
model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

postProcess 填 `0,20,20,20,20,40,0.25,150`，**`outputScaleMultiplier` 必须为 1**。
写成 8 会让 value 输出饱和到 0.99（tap 模式才需要 8）。

**结果（whiteWin，10 局面）**：

| | 平均偏移 | 中位 | 范围 |
|---|---|---|---|
| 完整图 int8 vs f32 | **-0.1248** | -0.0792 | [-0.4542, +0.0441] |
| tap 图 int8 vs f32 | **-0.1220** | -0.0770 | [-0.4932, -0.0063] |

两组偏移的相关性 **0.9392**；`tap_f32` 与 `full_f32` 逐局面差 < 0.003。
编码器层面也印证：两边 trunk 层的 step 比中位 **1.000**（1276 层里仅 12 层偏离 >20%），
`conv1p` 编码逐位相同（`[-14.986, 5.896] step=0.081892`）。

**结论**：tap-split **不引入任何额外误差**，int8 在 b28 上就是会偏 8–12 个百分点
（个别局面可达 49）。要准只能用 f32（411 ms/次 vs int8 222 ms/次，慢 1.85 倍）。

**对选点的实际影响**（10 局面）：policy nan-safe corr **0.887**，
top-1 相同 6/10，top-5 命中 ≥4 的 7/10 —— 排序会变，但合理选点集合基本保留。

**不要重试的方向**（均已实测）：

| 方向 | 结果 |
|---|---|
| value tap 逐通道缩放（ONNX 等价变换 + 存根 BN 同步） | 0.396 vs 0.403，无效 |
| CLE 增益补偿（回归 k 折进存根 BN） | 0.876，更差 |
| tap 切到 BN 之后（`TAP_POST_NORM=v`） | 0.399，无效 |
| 16-bit（act+weights） | 设备端 `ValidateCache -> FAIL`(1700)，whiteWin 0.522，速度 396 ms ≈ f32，不可行 |
| 校准集 62 → 122 局面 | 平均偏移 -0.122 → -0.024，但绝对值均值 0.122 → 0.177（波动更大），净收益不明 |

**校准集覆盖率**：62 局面的 v tap 全局 `[-53.053, 46.301]`，entropy 选 `[-40.163, 43.102]`
（裁长尾，属正常）；扩大校准集后 v 编码**逐位不变**，说明 entropy 已收敛。

---

### 3.31 为什么必须用 tap-split：完整图的 `outputScaleMultiplier` 无法同时满足 policy 与 value

**观察**：完整图 int8 与 tap 图 int8 的精度几乎相同 ——

| | policy corr | whiteWin 偏移 |
|---|---|---|
| 完整图 int8 | 0.88828 | -0.1248 |
| tap 图 int8 | 0.88731 | -0.1220 |

那为什么还要多此一举切 tap？

**根因**：`outputScaleMultiplier`（存根第 18 字段）对**所有图内输出**生效。

- 完整图里 policy 与 value 都是图内输出。`osm=8` 时 policy 正常，
  但 value 被放大 8 倍 → `whiteWin` 饱和到 0.997；`osm=1` 时 value 正常，
  但 policy 幅度只剩 1/8 → 压平。**两者不可兼得。**
- tap 模式下 value head 在 CPU 上算（用存根里的头权重），**不受 `osm` 影响**；
  只有 policy 受 `osm` 支配。所以 `osm=8` 能让 policy 正常而 value 不受扰动。

这就是 tap-split 存在的真正理由，不是精度，是**输出尺度控制**。

**实测**：完整图 `osm=8` → `whiteWin` 0.997917（饱和）；`osm=1` → 0.682452（与 tap f32 差 <0.003）。

**推论**：凡是 policy 与 value 同在 DLC 内的方案，都无法正确设置 `osm`。
要么切 tap，要么接受 policy 压平或 value 饱和。

---

### 3.32 tap 存根要声明 `META_ENCODER_VERSION`，否则 humanv0 的人谱静默失效

**症状**：humanv0 的 tap-split 能加载、能算（`whiteWin` 0.58–0.62，`policyPass` 正常），
但一旦 `metaEncoderVersion` 非 0，引擎就抛
`SGFMetadata is required ... Did you specify humanSLProfile=...`；
若停在 0，则 `requiresSGFMetadata()` 为 false，`humanSLProfile` 被
`model(s) don't use it` 拒绝 —— 人谱无论哪种都不生效。

**根因**：`metaEncoderVersion` 原来只在**元数据存根**分支解析（第 10 个 token），
tap 存根走的是 `fullModelSidecar` 分支（第 5 行是 `trunk` 的完整模型文件），
没有 token 位，于是 `desc.metaEncoderVersion` 永远停在 0。

**做法**：tap 存根尾部加一行标记，与 `SNPE_OUTPUT_LAYERS` 并列：

```
META_ENCODER_VERSION=1
```

`snpebackend.cpp` 在 `fullModelSidecar` 分支里找这个标记并设
`desc.metaEncoderVersion` / `numInputMetaChannels`（1 → 192 通道）。

**注意**：humanv0 有第 4 个输入 `InputMeta [1,192,1,1]`，tap 图必须保留它，
`conv_wrap` 要一起声明。量化时校准集也要有 meta 列
（`calib/conv-19x19-60-meta/meta_*.raw`）。

**实测**：声明后日志出现 `SNPE: stub tail META_ENCODER_VERSION=1 -> numInputMetaChannels=192`，
引擎正确要求 `humanSLProfile`（这是 humanv0 的设计，不是错误）。

### 3.33 tf3（transformer）暂不能走 tap-split：trunk/norm 是 RMSNorm

**症状**：tf3 b10c512 的 tap 图能转换、能量化、能生成 HTP 缓存，
但引擎加载报 `loadNNHeadWeights FAILED: trunk/norm gamma 解析失败`。

**根因**：`nnhead.cpp` 的 `trunk/norm` 解析器按 BatchNorm 读四块
（mean / var / gamma / beta），而 transformer 的 trunkfinal 是 **RMSNorm**
（`model.norm_trunkfinal` 走 `inmask → sq → meansqfull → meansq → denom → rmsstd →
normed → scaled → affine → silu → mask`，没有 mean/var）。

**结论**：tf3 保留 fp16 版本。要支持需同时改解析器与 CPU 头的 norm 计算，
且 fp16 本来就是 tf3 的设计选择（见 Quantization §10）。

---

### 3.34 50 路模型会堆越界：raw 布局的偏移原来是编译期常量（只为 19×19 成立）

**现象**：M2-b28c512nbt（50 路）在设备上能正常输出 `whiteWin` / `whiteLead`（数值是错的），
进程结束时 `SIGABRT`：

```
signal 6 (SIGABRT), code -1 (SI_QUEUE)
Abort message: 'Scudo ERROR: corrupted chunk header at address 0x200007ae10d6c70:
                most likely due to memory corruption'
```

**根因**：`snpebackend.h` / `litertbackend.h` 里的归一化输出缓冲区布局是编译期常量，
只在 `area = 361` 时成立：

```cpp
constexpr int kRawOutputs = 1094;              // 2*(361+1) + 3 + 6 + 361
constexpr int kPolicyOffset = 0;               // 361 + pass
constexpr int kOptimisticPolicyOffset = 362;   // 361 + pass
constexpr int kValueOffset = 724;              // 3
constexpr int kScoreOffset = 727;              // 6
constexpr int kOwnershipOffset = 733;          // 361 -> 1094
```

`area = 2500`（50 路）时，`raw[kPolicyOffset + i]` 写到 2500，
`raw[kOwnershipOffset + 2500]` 写到 3233，而 `raw` 只有 1094 个 float ——
越界约 2.1K float，直接把堆踩坏。

**判据**：不要用 `free -m` 判断。堆破坏的特征是「先出结果、后 abort」，
且 `tombstone` 里是 `Scudo ERROR: corrupted chunk header` 而不是 OOM。
（本例最初被误判成内存不足，因为设备可用内存确实只有 1.5–1.9 GB。）

**修复**：`cpp/neuralnet/rawlayout.h` 提供 `rawOffsetsFor(area)`：

```cpp
policy = 0
optimistic = area + 1
value = 2 * (area + 1)
score = value + 3
ownership = score + 6
total = ownership + area
```

`area = 361` 时结果恰为 `0/362/724/727/733/1094`，与旧常量逐位相同，19 路行为零变化。
两个 backend 全部改用 `RawOffsets`。

**push 到设备上跑 50 路还需要**：`gtpForceMaxNNSize = true`（否则引擎会拒绝超过 nnXLen 的棋盘），
**并且 GTP 脚本必须显式写 `boardsize`** —— `gtp.cpp` 在 `wasDefault` 时会把棋盘尺寸
强制成 `nnEval->getNNXLen()`，也就是 50。不写 `boardsize` 就会变成「在 50×50 棋盘上
用 19 路坐标下子」，棋子全挤在左上角，symmetry 再把它转到右下角，看起来完全像模型坏了。

---

### 3.35 tap 存根的 `POST_PROCESS` 必须 7 个值 + `osm=1`（错位一格会让 lead 偏 -72 目）

tap 存根走 `fullModelSidecar` 分支，没有元数据存根的第 11-18 号 token 位，
所以 `ModelPostProcessParams` 用尾部标记声明：

```
POST_PROCESS=tdScore,scoreMean,scoreStdev,lead,varTime,stValueError,stScoreError,outputScale
```

三个易错点：

1. **值只有一个来源**：完整模型文件第 5-11 行就是这 7 个（b18/b28/M2/humanv0 都是
   `20,20,20,20,40,0.25,150`）。kata9x9 是 ver 12，文件里没有这些行，应**不加标记**、
   走 `ModelDesc` 默认值（`stScoreError` 是 30 而不是 150）。
2. **`outputScale` 在 tap 模式下必须是 1**。模型文件里写 8，那是给完整图的：
   图内 policy 被 scale8 压过，要 ×8 补回来；tap 模式的图输出是卷积原始输出、
   value head 在 CPU 上算，再乘 8 会让三个 tap 特征整体放大 8 倍。
3. **别手写**。实测把 `0,20,20,20,20,40,0.25` 当成 7 个值（相对正确值整体错位一格，
   `tdScore`/`varTime`/`stValueError`/`stScoreError` 全错），
   M2 的 `whiteLead` 偏到 **-72 目**（50 路满分 2500，明显不合理）。

用脚本（幂等，会替换已有标记）：

```bash
python scripts/stub_add_postprocess.py --tap --stub go/newfolder/3/M2-....bin.gz
```

不写标记时前 6 个值等于默认值，只有 `stScoreError` 是 30 vs 150，影响很小 ——
所以这个 bug 平时不显形，只有手写成错值才会暴露。

---

## 四、实测无收益的方向（不要重试）

| 方向 | 结果 |
| --- | --- |
| CLE 开/关 | **逐字节相同**，对该图无作用 |
| 对称激活 schema | 量化器直接失败 |
| 逐通道 tap 编码 | 量化器报 `Invalid bitwidth: 0` |
| bias_bitwidth 32 | 更差（0.8966） |
| weights_bitwidth 16 | HTP 报 3110；避开后仍更差（0.9849） |
| act 校准 mse / percentile | 更差（0.8729 / 0.8152） |
| act 校准 sqnr / entropy | 更差（0.9462 / 0.9388） |
| 扩大标定集（660 / 1761 局面） | 更差（0.9547 / 0.9414） |
| post-mish tap | SNPE 把输出名解析成该层输入，取不到激活后张量 |
| 删掉 gpsum 的 ×361 / ÷361 | 图改写数值等价，但量化后反而更差（0.9518 → 0.9216） |
| 主干单输出 + 引擎 CPU 算头 | 本地验证 +0.022，但设备端三种切点全部低于整图 |
| b60 的 gpsum 归一化 | gpsum 步长降 18 倍，但精度反而从 0.8835 降到 0.8771 |
| b60 全 16-bit / 权重 16-bit | HTP 后端直接拒绝 |
| tap-split 图跑 HTP | 输出恒为零点，见 §3.16 |
| 完整图 act 校准 mse | ownership −0.055 → 0.151，但 policy 0.985 → 0.961，不划算 |
| 整个 value head 16-bit | ownership 有改善，但 value 0.843 / score 0.644，见 §3.17 |
| **TF3 int8 的任何精度挽救手段** | 11 种方案全试，value 全部错乱；根因是 8-bit 分辨率 × 11 层累积，见 §3.22.1–3.22.3 |
| TF3 主干全 16-bit | `Build FAIL`，`MatMul ... error code=3110`（MatMul 不支持 16-bit） |
| TF3 权重 16-bit + 激活 8-bit | `Build FAIL`，`conv_spatial` 不支持 |
| TF3 GPU 后端 | `No backend`，TF3 的图在 GPU 上不可用 |
| TF3 `--enable_float_fallback` | 与 `--input_list` 互斥，无法同时使用 |

---

## 五、精度损失的分解

| 阶段 | meanCorr |
| --- | --- |
| ORT float32（基准） | 1.0000 |
| f16 | 0.9972 |
| int8 v6 | 0.9755 |
| int8 gpsum16（定案） | 0.9767 |

即：int8 相对 float 的损失约 2.5 个点，其中 f16→int8 占 2.2 个点。
靠混合精度（前 12 块 16-bit）可以把 0.9755 拉到 0.9927，代价是速度从 420 降到 168。

---

## 六、fp16 速度攻关记录（transformer 系列）

### 6.1 变量排除

| 配置 | nnEval/s |
| --- | --- |
| 官方 dlc（fp16，2.39 工具） | **21.9** |
| 本仓库 qairt f32 / fp16 | 6.1 / 6.1 |
| 本仓库 snpe-onnx-to-dlc f32（2.51 同款工具） | 6.1 |
| NHWC I/O 布局、transformer NHWC trunk | 各 6.1 |
| 官方配方复刻（`--float_bitwidth 16` + `--optimization_pass_mode ir_optimizer_disable`） | 6.1 |
| rope 旁路探针（删 66 个 Gather，输出作废只测速） | **10.3** |
| act16（4 种量化参数） | 3.9（恒定，与编码无关） |

### 6.2 两个结构性修复

修复链（fp16，同引擎同机）：
swap-Gather rope **6.1** → split-half + Q/K 权重置换 **9.0**（+48%，ORT 等价
1.9e-6）→ NCHW trunk + 全 Conv 投影 **9.5** → 官方 **21.9**。

1. **rope**：`applyRope`/`applyRopeHeadLast` 改 split-half
   （`Split → X1*cos - X2*sin, X1*sin + X2*cos → Concat`），Q/K 投影输出通道做块内
   even-odd 置换（`permuteRopeOutChannels`，`x'[i] = x[2i]`, `x'[i+D/2] = x[2i+1]`），
   split 对 `i` = 原交错对 `i` 同角 `θ_i`，`Q'K'^T = QK^T` 精确。
   **故意不融合**（b11 learnable rope，pass 切 head0 缓存给所有头 = 数值错）。
   旁路探针证明 rope 曾占 ~40%（6.1 → 10.3）。

2. **投影**：NCHW trunk（`-transformer-nhwc false`）走 `buildMatMul` → ONNX Conv
   → dlc Conv2d（FC 253 → 0）；NHWC trunk 的 `projMatMulNhwc` 发 MatMul → FC。
   但 FC/Conv 不是决定因素（FC 版 6.1、Conv 版 9.5、官方 FC 版 21.9）。

### 6.3 逐层 profiling

- 总量：官方 91.9s vs 本仓库 230.2s（2.5×）；**均匀**变慢（中位层 19.8 → 35.6μs，
  热点不集中——不是个别算子），全 fp16 ✓，注意力核心算子计数逐项相同
  （MatMul 66 / Softmax 33 / RmsNorm 66 / Transpose 232 全等）
- **#1 剩余目标**：`/scores`（QKᵀ）单层 ours ~2950ms vs official ~470ms（6×），
  ×33 层约占总差距的 60%。**Wait 层**：ours 8997 ms vs official 729 ms（同步等待开销占比最高）
- transpose 形态差异：官方每注意力 `qh/transpose` + `kh/transpose`（两个），
  本仓库只有 `qT/transpose`（一个）
- 官方 CREATE（HTP 首次编译）31.9s vs 本仓库 103.6s（3.25×，与历史 runlist
  525K vs 67K 一致——编译慢的图执行也慢）

**两个真凶**：
1. **分解式 rope**：本仓库的导出用 swap-Gather 变体（上游 KataGo 写法，
   `rope_swap`×66），Qualcomm 的 `FuseRotaryEmbedding` pass 只认 split-half
   模式（`Split → X1*cos - X2*sin → Concat`），融合静默失败；官方 dlc 里
   Gather=0、Split=33。
2. **投影层结构**：官方 qkv/ff = Conv2d×66（4D 直算），本仓库 =
   flatten + FullyConnected×253（+33 Reshape、-66 Conv）。

### 6.4 下一步

改 `scores` 的操作数布局实验（对齐官方双 transpose 形态 / 排查 Wait 来源——
怀疑 `qT` Transpose 物化后 HTP 读取停顿），目标把 `/scores` 从 2950ms 拉到 ~470ms。

已排除：转换器工具、I/O 布局、trunk 布局、`float_bitwidth`、`ir_optimizer` 开关、
5 输出绑定。
