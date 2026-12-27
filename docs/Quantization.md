# 量化权重：路线、方法、工具链与实测

> **语言：** 简体中文 · [English](Quantization.en.md)

本文覆盖 int8/fp16 模型的量化路线、标定数据、转换与量化工具链、`.dlc`/`.tflite`
产出，以及精度与速度实测。

---

## 目录

- [结论速览](#结论速览)
- [零、从零开始：前置条件](#零从零开始前置条件)
  - [0.1 工具链](#01-工具链)
    - [0.1.1 工具链安装（有自动化脚本）](#011-工具链安装有自动化脚本)
    - [0.1.2 建两个 Python 环境（DLC 路线必需）](#012-建两个-python-环境dlc-路线必需)
    - [0.1.3 电脑版 KataGo 引擎（`dumponnx` 用）](#013-电脑版-katago-引擎dumponnx-用)
    - [0.1.4 自建引擎的三个依赖（必须先装）](#014-自建引擎的三个依赖必须先装)
  - [0.2 端到端精度的正确口径（设备侧）](#02-端到端精度的正确口径设备侧)
  - [0.3 源模型](#03-源模型)
  - [0.4 目录结构](#04-目录结构)
  - [0.5 环境变量](#05-环境变量)
  - [0.6 三条量化路线选哪条](#06-三条量化路线选哪条)
  - [0.7 端到端验证记录](#07-端到端验证记录)
- [一、量化路线](#一量化路线)
  - [1.1 为什么是 int8](#11-为什么是-int8)
  - [1.2 校准用真实局面](#12-校准用真实局面)
  - [1.3 完整流程](#13-完整流程)
- [二、DLC：tap-split int8](#二dlctap-split-int8)
  - [2.1 切点决定能不能纯 int8](#21-切点决定能不能纯-int8)
  - [2.2 三个 tap 的语义](#22-三个-tap-的语义)
  - [2.3 图改写链条（6 步）](#23-图改写链条6-步)
  - [2.4 量化配方](#24-量化配方)
  - [2.5 校准数据](#25-校准数据)
  - [2.6 CPU 头尾部](#26-cpu-头尾部)
  - [2.7 验证口径（三个指标，缺一不可）](#27-验证口径三个指标缺一不可)
  - [2.8 复现命令](#28-复现命令)
  - [2.9 环境变量](#29-环境变量)
  - [2.10 HTP 离线缓存（最容易漏、后果最隐蔽的一步）](#210-htp-离线缓存最容易漏后果最隐蔽的一步)
  - [2.11 脚本清单](#211-脚本清单)
  - [2.12 tap-split + 16-bit 实测](#212-tap-split--16-bit-实测2026-12-26sm8550)
  - [2.13 `dlc.cache` 陷阱](#213-dlccache-陷阱会导致改了没效果)
- [三、DLC：完整图（head 在图内）](#三dlc完整图head-在图内)
  - [3.1 为什么从 tap-split 改为完整图（已推翻）](#31-为什么从-tap-split-改为完整图该判断已被推翻见-212)
  - [3.2 结构](#32-结构)
  - [3.3 构建方法](#33-构建方法)
  - [3.4 实测](#34-实测)
  - [3.5 换尺寸的适配（b28 实测）](#35-换尺寸的适配b28-实测)
  - [3.6 完整流程（b18 / b28 通用）](#36-完整流程b18--b28-通用)
  - [3.7 设备侧验收（必做）](#37-设备侧验收必做)
- [四、TF 直转（精度最高的路径）](#四tf-直转精度最高的路径)
  - [4.1 为什么需要它](#41-为什么需要它)
  - [4.2 流程](#42-流程)
  - [4.3 `onnx_to_tf_pb.py` 解决的五个问题](#43-onnx_to_tf_pbpy-解决的五个问题)
  - [4.4 输出节点命名](#44-输出节点命名)
  - [4.5 环境要求](#45-环境要求)
- [五、tflite 产物](#五tflite-产物)
  - [5.1 一键构建（唯一入口）](#51-一键构建唯一入口)
  - [5.2 可复现性验证](#52-可复现性验证)
  - [5.3 存根（.bin.gz）](#53-存根bingz)
  - [5.4 精度实测](#54-精度实测)
  - [5.5 b20 精度差距分布（60 局面）](#55-b20-精度差距分布60-局面)
- [六、mask 乘：既保精度又保速度的关键](#六mask-乘既保精度又保速度的关键)
  - [6.1 三种写法，三种结果](#61-三种写法三种结果)
  - [6.2 为什么删掉 mask 乘会毁精度](#62-为什么删掉-mask-乘会毁精度)
  - [6.3 为什么换成逐张量常量乘就两全](#63-为什么换成逐张量常量乘就两全)
  - [6.4 InputMask 输入仍然需要](#64-inputmask-输入仍然需要)
- [七、混合精度：精度/速度连续可调](#七混合精度精度速度连续可调)
  - [7.1 三个档位（按用途选）](#71-三个档位按用途选)
- [八、gpsum16 固化（定案方案）](#八gpsum16-固化定案方案)
  - [8.1 原理](#81-原理)
  - [8.2 步骤](#82-步骤)
  - [8.3 产物与指标（60 局面独立验证集，seed 99）](#83-产物与指标60-局面独立验证集seed-99)
- [九、从零量化流程（b28 为例，b18 同理）](#九从零量化流程b28-为例b18-同理)
  - [9.1 完整链路（原始权重 → 可部署 dlc）](#91-完整链路原始权重--可部署-dlc)
  - [9.2 一键脚本](#92-一键脚本)
  - [9.3 可复现性验证](#93-可复现性验证)
  - [9.4 三个容易踩的点](#94-三个容易踩的点)
  - [9.5 已有 ONNX 时的快捷方式](#95-已有-onnx-时的快捷方式)
  - [9.6 精度指标（单局面 vs float ONNX，HTP）](#96-精度指标单局面-vs-float-onnxhtp)
  - [9.7 空盘截断问题](#97-空盘截断问题)
  - [9.8 存根格式](#98-存根格式)
- [十、TF3（transformer）走 fp16，不走 int8](#十tf3transformer走-fp16不走-int8)
  - [10.1 完整链路](#101-完整链路)
  - [10.2 可复现性验证](#102-可复现性验证)
  - [10.3 存根格式（TF3 专用）](#103-存根格式tf3-专用)
  - [10.4 实测（SM8550 / HTP，-v 60 -t 2）](#104-实测sm8550--htp-v-60--t-2)
  - [10.5 不要做的事](#105-不要做的事)
- [十一、其他模型：M2 / humanv0 / kata9x9](#十一其他模型m2--humanv0--kata9x9)
  - [11.1 M2（b28c512nbt，50 路版）](#111-m2b28c512nbt50-路版)
  - [11.2 humanv0（b18c384nbt-humanv0，人谱权重）](#112-humanv0b18c384nbt-humanv0人谱权重)
    - [必须配 humanSLProfile](#必须配-humanslprofile)
    - [引擎侧](#引擎侧)
    - [构建](#构建)
  - [11.3 kata9x9（9 路小棋盘）](#113-kata9x99-路小棋盘)
  - [11.4 校准数据](#114-校准数据)
  - [11.5 50 路（M2）必须用真实 50 路局面校准](#115-50-路m2必须用真实-50-路局面校准)
  - [11.6 三个模型的产物](#116-三个模型的产物)
  - [11.7 引擎选择](#117-引擎选择)
- [十二、量化模型的三个适用边界](#十二量化模型的三个适用边界)
  - [12.1 小棋盘：不是量化的锅，缺一个配置项](#121-小棋盘不是量化的锅缺一个配置项)
  - [12.2 超大棋盘：当前构建是编译期上限 19](#122-超大棋盘当前构建是编译期上限-19)
  - [12.3 komi：tap-split 方案下不单独量化](#123-komitap-split-方案下不单独量化)
- [十三、已验证无收益的方向（不要重试）](#十三已验证无收益的方向不要重试)
- [十四、部署](#十四部署)
  - [14.1 已知限制](#141-已知限制)

## 结论速览

> ⚠️ **本表当前不可作为「端到端精度」引用。** 表内 meanCorr 全部来自 PC 侧
> ORT 对拍，**不是设备实测**。真正的端到端口径见 §0.2。下表保留仅作历史
> 转换质量参考，新增数据请按 §0.2 在设备上测。

| 方案 | 产物 | 精度（meanCorr，PC 侧） | 速度（nnEval/s） |
| --- | --- | --- | --- |
| tflite b10 | `.tflite` + `.bin.gz` | 0.9641 | — |
| tflite b15 | `.tflite` + `.bin.gz` | **0.9765** | — |
| tflite b20 | `.tflite` + `.bin.gz` | 0.9518 | 907 |
| tflite b40 | `.tflite` + `.bin.gz` | 0.9144 | — |
| tflite b60 | `.tflite` + `.bin.gz` | 0.8835 | — |
| **DLC b18（完整图）** | `.dlc` + `.bin.gz` | 与 float 一致 | **356.74** |
| **DLC b28（完整图）** | `.dlc` + `.bin.gz` | 0.9076 | **180.60** |
| **DLC b18（TF 直转）** | `.dlc` + `.bin.gz` | **1.0000** | **405.10** |

**TF 直转是精度最高的路径**（见「四」），比 ONNX 中转高 0.18。

## 零、从零开始：前置条件

量化一条权重需要四项前置条件，缺任一项都无法完成。

### 0.1 工具链

#### 0.1.1 工具链安装（有自动化脚本）

```bash
# 一键下载 QAIRT + 装 Python 量化器（默认 2.47.0，可指定版本）
scripts/fetch-quant-tools.sh all

# 只下 QAIRT 2.51.0.260929
scripts/fetch-quant-tools.sh qairt 2.51.0.260929

# 只装 Python 量化器
scripts/fetch-quant-tools.sh quantizer
```

**手动安装**：

| 组件 | 版本 | 下载地址 |
| --- | --- | --- |
| **QAIRT SDK** | 2.51.0.260929 | <https://www.qualcomm.com/developer/software/qualcomm-ai-runtime-sdk-qairt><br>或直链：`https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/` |
| **Python** | 3.10.x | <https://www.python.org/downloads/release/python-31011/> |
| **TensorFlow** | 2.16.1 | `pip install tensorflow-cpu==2.16.1`<br>（Windows 实际装的是 `tensorflow-intel`，约 476 MB） |
| **onnx2tf** | 最新 | `pip install onnx2tf` |
| **KataGo 引擎** | 上游 release | <https://github.com/lightvector/KataGo/releases> |

**Python 环境要求**（重要）：

| 用途 | Python 版本 | 原因 |
| --- | --- | --- |
| 跑量化脚本（`build_*.py`） | 3.10 或 3.12 | QAIRT 的 `libPyIrGraph310/312.pyd` 只支持这两个 |
| 跑 `onnx2tf` | 任意（3.10+） | 用独立 venv，避免依赖冲突 |

#### 0.1.2 建两个 Python 环境（DLC 路线必需）

`fetch-quant-tools.sh` 只建 `venv-quant`（tflite 路线用）。
**DLC 路线还需要 venv310 和 venv312**，它们不装 `qti`（那个在 QAIRT SDK 里，
靠 `PYTHONPATH` 引），只需要 `onnx`：

```bash
# venv310 —— 跑 snpe-onnx-to-dlc（ONNX → dlc 转换）
python3.10 -m venv ../venv310
../venv310/Scripts/python.exe -m pip install --upgrade pip
../venv310/Scripts/python.exe -m pip install onnx

# venv312 —— 跑 qairt-quantizer 和 snpe-dlc-info
python3.12 -m venv ../venv312
../venv312/Scripts/python.exe -m pip install --upgrade pip
../venv312/Scripts/python.exe -m pip install onnx
```

`qti` / `snpe` 包**不用 pip 装** —— 它们在
`<QAIRT_SDK>/lib/python/` 下，脚本会自动加进 `sys.path`
（`scripts/conv_wrap.py` 做这件事）。

验证：

```bash
# 转换工具能 import qti
QAIRT_SDK=<sdk> ../venv310/Scripts/python.exe -c "
import sys, os
sys.path.insert(0, os.path.join(os.environ['QAIRT_SDK'], 'lib', 'python'))
import qti; print('qti OK')"

# 量化器能跑
QAIRT_SDK=<sdk> ../venv312/Scripts/python.exe \
  "$QAIRT_SDK/bin/x86_64-windows-msvc/qairt-quantizer" --help
```

> 为什么不用一个 venv：QAIRT 的 `libPyIrGraph310.pyd` / `libPyIrGraph312.pyd`
> 是**按 Python 版本编译**的，3.10 的解释器加载不了 312 的 pyd。
> 所以转换（310）和量化（312）必须分开。实测两者混用会报
> `ImportError: DLL load failed`。

**QAIRT 支持 Windows**（`bin/x86_64-windows-msvc/`），本项目的全部量化流程都在
Windows 上完成，不需要 Linux 虚拟机。

#### 0.1.3 电脑版 KataGo 引擎（`dumponnx` 用）

量化需要在本机跑 `katago dumponnx`，把 `.bin.gz` 导出成 ONNX。
这需要**电脑版**引擎。**两条路，按模型选**：

**路线 A：convnet（b18 / b28 / b20 / b40 / b60）—— 用上游 release**

<https://github.com/lightvector/KataGo/releases>

**必须下载带 ONNX 后端的版本**（`dumponnx` 只在 ONNX/TensorRT 构建里存在）：

| 平台 | 下载（v1.19.0 实测） | 说明 |
| --- | --- | --- |
| Windows | `katago-v1.19.0-onnx-openvino2026.2.1-windows-x64.zip` | 86.9 MB，含 `katago.exe` + OpenVINO DLL |
| Linux | `katago-v1.19.0-onnx-openvino2026.2.1-linux-x64.zip` | 含 `katago` + `libopenvino.so` |

> 命名规则是 `katago-v<版本>-onnx-<后端><日期>-<平台>-x64.zip`。
> 旧文档写的 `katago-windows-x64-*.zip` 是更早的命名，现在 **404**。
> 不确定的话去 release 页面看 `expanded_assets/<tag>` 里的实际文件名。

纯 CPU 版（`Eigen`）没有 `dumponnx` 子命令，跑了会报
`unrecognized command: dumponnx`。认准文件名里的 `onnx`。

**路线 B：transformer（TF3）—— 必须自己构建**

上游 release **不含** RoPE 的 split-half 修复（`onnxmodelbuilder.cpp`，
2026-12-17）。用上游 exe 导出 TF3 会得到 swap-Gather 变体：

| exe | ONNX 结构 | fp16 速度 |
| --- | --- | --- |
| 上游 release / 旧构建 | Conv 13 / Gather 66 / Split 0 | **6.15** |
| 自己构建（含修复） | Conv 79 / Gather 0 / Split 33 | **32.40** |

构建：

```bash
cd <repo>
build-win.bat          # 产出 build-win/katago.exe + zlib.dll
```

#### 0.1.4 自建引擎的三个依赖（必须先装）

`build-win.bat` 会自检并在缺失时报错，但**它不会代为安装**。

**最省事的方式：跑依赖脚本**

```bash
bash scripts/setup-native-deps.sh          # 装到 <repo>/../tools
bash scripts/setup-native-deps.sh --check  # 只检查现状
```

它会：

| 依赖 | 脚本行为 |
| --- | --- |
| **Eigen 3.4.0** | 自动下载 + 解压到 `<DEST>/eigen-3.4.0`（实测 2.7 MB，几秒完成） |
| **zlib** | 自动找现有位置（`<DEST>/zlib`、`C:\Program Files (x86)\zlib`、`%VCPKG_ROOT%`），都没有才下载编译 |
| **protobuf** | **不自动装** —— 编译要 15-25 分钟，脚本给出 A/B/C 三条明确指引 |

实测输出：

```
==> Eigen 3.4.0  ->  /d/DS/tools/eigen-3.4.0
  OK   eigen-3.4.0.tar.gz  2705005 bytes
  OK   Eigen/Core 就位
==> zlib  ->  /c/Program Files (x86)/zlib
  OK   zlib.h 就位
==> protobuf 3.21.12  ->  /d/DS/tools/protobuf/install
  OK   已存在
```

**protobuf 怎么办**（脚本会打印同样内容）：

| 方式 | 做法 |
| --- | --- |
| **A. vcpkg**（推荐，若已有） | `vcpkg install protobuf:x64-windows`<br>然后 `set PROTOBUF_ROOT=%VCPKG_ROOT%\installed\x64-windows` |
| **B. 源码编译** | 见下方命令，约 20 分钟 |
| **C. 借现成的** | 从任何跑通 `build-win` 的机器上拷 `<repo>/../tools/protobuf/install` 整个目录 |

B 方式的完整命令：

```bash
curl -L -o pb.tar.gz \
  https://github.com/protocolbuffers/protobuf/releases/download/v3.21.12/protobuf-cpp-3.21.12.tar.gz
tar -xzf pb.tar.gz
cmake -S protobuf-3.21.12/cmake -B pb-build \
      -DCMAKE_INSTALL_PREFIX="<repo>/../tools/protobuf/install" \
      -Dprotobuf_BUILD_TESTS=OFF
cmake --build pb-build --target install -j 8
```

三种指定位置的方式（任选）：

```bash
# A. 放到默认位置（脚本会自动用这个）
<repo>/../tools/eigen-3.4.0/Eigen/...
<repo>/../tools/protobuf/install/{include,lib}/...
<repo>/../tools/zlib/{include,lib,bin}/...   或  C:\Program Files (x86)\zlib

# B. 用环境变量指到别处
set EIGEN3_INCLUDE_DIRS=D:\deps\eigen-3.4.0
set PROTOBUF_ROOT=D:\deps\protobuf\install
set ZLIB_ROOT=D:\deps\zlib

# C. vcpkg 用户
set PROTOBUF_ROOT=%VCPKG_ROOT%\installed\x64-windows
set ZLIB_ROOT=%VCPKG_ROOT%\installed\x64-windows
```

> **脚本的查找顺序**（跟 `build-win.bat` 一致）：
> `ZLIB_ROOT` 环境变量 → `<DEST>/zlib` → `C:\Program Files (x86)\zlib`
> → `%VCPKG_ROOT%\installed\x64-windows`。找到就用，不重复装。

> **沙箱 / 受限环境**：`build-win.bat` 内部调 `reg.exe` 查 VS 路径，
> 若被安全策略拦截，手工设好 INCLUDE/LIB 再 `ninja`：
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

**部署提醒**：`katago.exe` 依赖同目录的 `zlib.dll`。只拷 exe 会报
`rc=3221225781`（DLL 初始化失败），两个文件必须在一起。

验证（两种路线通用）：

```bash
katago.exe dumponnx -model <模型>.bin.gz -out test.onnx -nn-x-len 19 -nn-y-len 19
# 成功会输出：Wrote test.onnx (... bytes)
# TF3 还要检查：导出后 Gather 数应为 0（scripts/build_tf3_fp16.py 会自动检查）
```

### 0.2 端到端精度的正确口径（设备侧）

**端到端 = 手机上跑出 policy → 与 float32 参考比对。** 链路必须包含设备 NPU，
否则不叫端到端。

| | 口径 | 能证明什么 | 不能证明什么 |
| --- | --- | --- | --- |
| **PC 侧对拍**（现状） | PC 上跑 ORT vs 引擎 `kata-raw-nn` | 切图/折叠/量化没引入误差 | 设备能否正确执行 |
| **设备侧端到端**（应有） | 设备上跑引擎 → dump policy → vs ORT float32 | 转换 + HTP 执行整体正确 | — |

**实测反例（2026-12-22，b28）**：PC 侧 `1.0000`，设备侧三个 tap 输出恒为量化
零点、winrate 恒 0。同一份 dlc，两条链路结论完全相反。

设备侧验证步骤（`scripts/validate_positions.py` 的 `--dumps` 就用设备转储）：

```bash
# 1) 设备上采集真实局面输入（root）
export KATAGO_DUMP_INPUTS=/data/local/tmp/val
./katago gtp -model m.bin.gz -config gtp.cfg < positions.gtp

# 2) 同一批局面上跑 kata-raw-nn，拿引擎 policy
./katago gtp -model m.bin.gz -config gtp.cfg < raw_nn.gtp > sweep.txt

# 3) 拉回 PC，与 float32 ONNX 比对
adb pull /data/local/tmp/val ./val_mid
python scripts/validate_positions.py --dumps ./val_mid \
    --sweep ./sweep.txt --onnx ./full.onnx --limit 60
```

这样 `meanCorr` 才是设备端到端精度。**报告精度时必须注明口径**，
写「meanCorr 0.98（设备侧）」或「0.98（PC 侧）」，不能混。

---

### 0.3 源模型

量化输入是**官方发布的模型文件**。本项目**不分发权重**，需要自己下载。

**唯一来源：KataGo 官方训练站**

```bash
# 架构清单与各尺寸最新权重
#   https://katagotraining.org/networks/

# 直链（匿名可下；HEAD 会 302，用 GET）
curl -L -o <name>.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/<name>.bin.gz
```

例如 b20：

```bash
curl -L -o kata1-b20c256x2-s5303129600-d1228401921.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b20c256x2-s5303129600-d1228401921.bin.gz
```

下载到的是**完整权重**（`.bin.gz`，200-300 MB，含全部主干 + 头部权重）。
这就是量化的全部输入。

**TF3（transformer）也在官方站上**，同一条路径，只是名字不同：

```bash
# 官方站现有的 TF3 检查点（2026-12 实测）
#   tf3-b10c512-s3203M-d5937M    <- 小的（10 block / 512 维），快 2 倍
#   tf3-b11c768-s12652M-d6659M   <- 大的（11 block / 768 维），本文档实测基准
#   tf3-b11c768-s12802M-d6703M   <- 更新的检查点

# 小模型（手机端推荐）
curl -L -o kata1-tf3-b10c512-s3203M-d5937M.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b10c512-s3203M-d5937M.bin.gz

# 大模型
curl -L -o kata1-tf3-b11c768-s12652M-d6659M.bin.gz \
  https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-tf3-b11c768-s12652M-d6659M.bin.gz
```

> 注意 TF3 的命名是 `kata1-tf3-<block>c<dim>-s<steps>-d<data>`，
> 不是 `kata1-b<block>c<dim>`。下载前先在 `https://katagotraining.org/networks/`
> 确认最新检查点名（会随训练推进变化）。
>
> **bin.gz 的第一行不是完整模型名**（是架构描述，如
> `b10c512h8nbt3tflrs-fson-silu-rsnh-swa`）。`build_tf3_fp16.py` 会优先
> 从**文件名**推断完整名；如果文件名也不带 `kata1-` 前缀（例如下载时
> 改了名），它会警告并提示用第二个参数指定。

后续：**DLC 路径**用 `katago dumponnx` 把 `.bin.gz` 导出成 ONNX 再转；
**tflite 路径**还需要对应的 `.tflite`（官方不发，要用 onnx2tf 从 ONNX 转）。

### 0.4 目录结构

```
<WORK>/
├── model.bin.gz          官方完整权重（200-300 MB）
├── model.dlc             源模型权重（DLC 路径）或 model.tflite（tflite 路径）
├── calib_set/            校准数据（scripts/make_calibration.py 生成）
│   ├── spatial_*.raw
│   ├── global_*.raw
│   ├── mask_*.raw
│   └── input_list.txt
└── out/                  产物目录
```

### 0.5 环境变量

| 变量 | 指向 | 用于 |
| --- | --- | --- |
| `QAIRT_SDK` | QAIRT 2.51 根目录 | 所有量化脚本 |
| `KATAGO_PY` | Python 解释器 | 同上 |
| `KATAGO_TMP` | 工作目录 | 同上 |
| `CALIB_IL` | 校准列表文件 | `build_tap_sel16.py` / `build_full18.py` |
| `BASE_ENC` | 基准编码 JSON | 同上 |

### 0.6 三条量化路线选哪条

| 路线 | 产物 | 适用 | 入口 |
| --- | --- | --- | --- |
| **完整图 int8** | `.dlc`，head 在图内 | **convnet 推荐**（b18/b28/b20/b40/b60） | `scripts/build_b28full16.py` |
| **完整图 fp16** | `.dlc`，head 在图内 | **transformer 必用**（TF3） | `scripts/build_tf3_fp16.py` |
| tap-split | `.dlc`，head 在 CPU | 需要更小图 / 自定义头 | `scripts/build_t8pc.py` + `build_tap_sel16.py` |
| tflite | `.tflite` | TFLite（任意平台；QNN 加速需高通） | `scripts/build_tflite.py` |

**TF3 为什么不能走 int8**：换新引擎后 int8 其实更快（41.37 vs fp16 32.40），
但精度救不回来 —— 主干 11 层误差线性累积（每层 0.5% → 最终 0.717），
value 只有 3 个 logit，0.5 的误差就导致符号反转。11 种方案全试过
（混合精度、per-row 量化、mse/percentile 校准、权重 16-bit、放宽编码……），
value 全部错乱。**8-bit 分辨率 × 11 层累积是数学限制，不是工程问题。**
完整对照表见 `Pitfalls.md` §3.22.1–3.22.4。

### 0.7 端到端验证记录

本流程已在 Windows + SM8550（Android 17 / HTP）上完整跑通：

| 模型 | 大小 | 路线 | 精度（对 fp32 基准） | 速度（nnEvals/s） |
| --- | --- | --- | --- | --- |
| b18 | 55.7 MB | tap-split int8 | policy corr 1.0000 | 530.6 |
| b28 | 151.4 MB | tap-split int8 | policy corr 1.0000 | 338.7 |
| **TF3 b11c768** | 179 MB | 完整图 fp16 | policy 1.00000 / value 1.00000 / own 0.99788 | **32.40** |
| **TF3 b10c512** | 80.6 MB | 完整图 fp16 | policy 0.999996 / value 0.999999 / own 0.99511 | **64.93** |

> b18/b28 的速度是完整图 int8 时期的实测值；tap-split 把 5 个头挪到 CPU 后，
> 主干计算量不变，速度同档。

其他模型（§11）：

| 模型 | 大小 | 路线 | 棋盘 | 备注 |
| --- | --- | --- | --- | --- |
| `M2-b28c512nbt-s40190750-…` | 152.5 MB | tap-split int8 | **1–50** | 大棋盘模型，需大棋盘引擎 |
| `b18c384nbt-humanv0` | 56.5 MB | tap-split int8 | 1–19 | 唯一带 `InputMeta`（192 通道），需 `humanSLProfile` |
| `kata9x9-…-s6603587840-…` | 55.7 MB | tap-split int8 | 1–19 | 9 路模型，按 19×19 构建 |

tflite 路线（精度为 60 局面 meanCorr，详见 §5.4）：

| 模型 | 大小 | 路线 | meanCorr | top1 |
| --- | --- | --- | --- | --- |
| b10 | 3.1 MB | tflite int8 | 0.9641 | 49/60 |
| b15 | 10.1 MB | tflite int8 | **0.9765** | 53/60 |
| b20 | 23.8 MB | tflite int8 | 0.9518 | 44/60 |
| b40 | 47.3 MB | tflite int8 | 0.9144 | 43/60 |
| b60 | 109.7 MB | tflite int8 | 0.8835 | 40/60 |

**TF3 两个尺寸的对比**（同一设备、同一条件）：

| | b10c512 | b11c768 |
| --- | --- | --- |
| blocks / dim | 10 / 512 | 11 / 768 |
| dlc 大小 | 80.6 MB | 179 MB |
| nnEvals/s | **64.93** | 32.40 |
| policy corr | 0.999996 | 1.000000 |
| value corr | 0.999999 | 1.000000 |
| ownership corr | 0.99511 | 0.99788 |
| 胜率误差（r2，300 访） | **0.0007** | 0.009 |

**b10 快 2 倍、体积小 55%、精度同档** —— 手机端首选。
b11 棋力更高但慢一半，适合高性能设备。

TF3 的 value 对拍（r2 局面，float32 基准 `[-0.2568, 0.4460, -9.7097]`，b11）：

```
fp16 HTP : [-0.2678, 0.4546, -9.6562]   差 0.01-0.05
int8 HTP : [ 1.1542, -0.9767, -9.9441]  前两个值反转（不可用）
```

胜率对拍：b11 fp16 `0.7013` vs fp32 `0.7102`（差 0.009）；
b10 fp16 `0.6746` vs fp32 `0.6739`（差 0.0007）。

**环境**：Windows 11、QAIRT 2.51.0.260929、Python 3.10.21、TF 2.16.1、
SNPE 2.51、SM8550（HTP v73）。

---

## 一、量化路线

### 1.1 为什么是 int8

fp16 理论上更准，但当前转换链在 HTP 上把同一份算子图编译出了 7.8 倍的 DSP 指令流
（`in_runlist` 525K vs 67K），导致 fp16 在 transformer 上只有 9.6 rows/s。
这个差距只能在转换器/编译器一侧解决，不是图结构问题。

**int8 是生产方案。**

### 1.2 校准用真实局面

不用合成随机数。引擎的 `KATAGO_DUMP_INPUTS` 把每次推理真正喂给模型的输入原样转储，
跑几手棋就能收集几十个真实局面。

| 模型 | 指标 | 合成校准 | 真实校准 |
| --- | --- | --- | --- |
| 11b transformer | policy KL | 0.4541 | **0.0468**（9.7×↓） |
| 11b transformer | Score/Value 相对误差 | ~0.27 / ~0.21 | **~0.16 / ~0.13** |
| 20b（生产） | policy KL | 0.0946 | **0.0778** |
| 20b（生产） | top-1 选点一致率 | 9/12 | **11/12** |

速度不受影响。

**校准集与测试集绝不能混用** —— 混用会让真实校准看起来比合成校准更差
（实测过一次：policy KL 0.36→1.36），纯粹是测试输入出了校准分布。

### 1.3 完整流程

```bash
# 1) 收集真实局面：跑几手棋，引擎把喂给模型的输入原样转储
KATAGO_DUMP_INPUTS=/data/local/tmp/cal ./libkatago.so gtp -model 20b.bin.gz -config gtp.cfg
adb pull /data/local/tmp/cal ./cal

# 2) 切分校准/留出测试
python scripts/make_calibration.py --dump ./cal --out ./calib \
    --holdout 12 --order mask,spatial,global

# 3) 量化
python scripts/quantize_dlc.py --dlc float.dlc --out int8.dlc \
    --input-list ./calib/input_list.txt
python scripts/quantize_tflite.py float.tflite int8.tflite --rep-dir ./calib
```

`--holdout` 把最后 N 个样本排除在校准集之外，用来测「量化器没见过」的局面的误差。

---

## 二、DLC：tap-split int8

### 2.1 切点决定能不能纯 int8

同一份权重，切在不同位置，int8 量程差两个数量级：

| 切法 | int8 量程 | 步长 | 结论 |
| --- | --- | --- | --- |
| trunk 末尾（`model.blocks.17/911`） | [-1243.2, 763.2] | 7.87 | 不可用 |
| **头部第一层卷积之后（本方案）** | policy [-21.4, 11.5] / g [-0.30, 19.1] / value [-0.21, 53.3] | 0.13 / 0.08 / 0.21 | 纯 int8 可用 |

**能跑纯 int8 靠的是切点，不是位宽。**

### 2.2 三个 tap 的语义

| tap | 节点 | 通道 | 图内已做什么 | CPU 侧补什么 |
| --- | --- | --- | --- | --- |
| policy 局部 | `model.policy_head.conv1p/918` | 48 | Conv1x1（pre gpbias） | MISH + mask + 全局偏置 + bnRelu + 1x1 卷积 |
| policy 全局 | `model.policy_head.biasg/bias/921` | 48 | Conv1g + bias（pre norm / pre MISH） | bnRelu + MISH + mask + gpool + 1x1 投影 |
| value | `model.value_head.conv1/944` | 48 | **Conv1x1（pre norm / pre 激活）** | bnRelu + mask + gpool + 两层全连接 |

> **2026-12-26 修正**：本表原来把 value 写成「conv1 + 归一化 + 激活」，与实测不符。
> `cut_taps.py` 切的是 `Conv2d` 的输出，**归一化和激活都还在图外**。
> 差别很致命：见下面的 `TAP_POST_ACT` 陷阱。

**`TAP_POST_ACT` 陷阱（实测踩过）**

存根里的 `TAP_POST_ACT=p,g,v` 声明哪些 tap **已在图内激活**，声明后 CPU 侧就不再
补 `bnRelu`。如果声明与图的实际切点不符，value 会直接崩掉：

| 存根声明 | 图的切点 | 结果 |
| --- | --- | --- |
| `TAP_POST_ACT=v` | `conv1`（pre norm） | value 输出 `[0, 0, 1]`，whiteWin **0.000000** |
| 无声明 | `conv1`（pre norm） | whiteWin **0.758894**，value 正常 |

`go/newfolder/3` 分发的 tap 存根**不能有 `TAP_POST_ACT` 行**（我们三个 tap 都在激活之前）。
若哪天把切点后移到激活之后，才需要按实际情况加 `p` / `g` / `v`。

### 2.3 图改写链条（6 步）

| # | 脚本 | 输入 → 输出 | 做了什么 |
| --- | --- | --- | --- |
| 1 | `katago dumponnx` | `b18.bin.gz` → `b18_ns8.onnx` | 导出全图，**必须** `-skip-scale8` |
| 2 | `scripts/trunk_gembed.py` | `b18_ns8.onnx` → `b18_gembed.onnx` | 删 `model.linear_global`，把它的输出改名 `ginputresult` 作为新输入 |
| 3 | `scripts/cut_taps.py` | `b18_gembed.onnx` + `b18_ns8.onnx` → `b18_taps.onnx` | 从 trunk 末尾前向 BFS 到 3 个 tap，把头部第一层卷积嫁接进图 |
| 4 | `scripts/rewrite_b18_pool.py` | `b18_taps.onnx` → `b18_taps_pool.onnx` | `ReduceSum/ReduceMax(x,[2,3])` → `AveragePool/MaxPool(19x19)` |
| 5 | `scripts/rewrite_mask_fold.py` | `b18_taps_pool.onnx` → `b18_taps_pool_c.onnx` | 折叠 mask 标量链；**保留** mask 乘并换成 `Mul(x, const 1.0)` |
| 6 | `scripts/make_gembed_calib.py` | `b18_ns8.onnx` + `conv-19x19-60e` → `calib/tap-19x19` | 算出 `gembed`（`global @ ginputw`）并写 `input_list_c.txt` |

第 2 步是 2026-12-26 新增的脚本（原来这步没有自动化）。它的两个坑：

- **新输入的名字必须统一成 `ginputresult`**，并**同步改写下游所有引用**。
  直接改名不改编引用会报 `Node input '...' is not a graph input`；名字不叫
  `ginputresult` 则后续 `rewrite_*` / `build_t8pc` 都按名字找不到它，
  `has_ginputresult` 判成 false、静默跳过校验。
- 删掉的 `model.linear_global.W` 在 `make_gembed_calib.py` 里还要用（从**全图**读），
  所以第 6 步的 `--onnx` 必须传全图，不能传 trunk 图。

第 3 步的两个坑：

- **输出形状必须写死**。留 `None` 会让转换器的 layout 变换把通道维推成错的 48。
- **节点必须按全图原始下标排序**。DFS 收集顺序是任意的，而转换器要求生产者先于消费者。

#### b28 适配

b18 与 b28 的节点名带不同的 ONNX 节点 id，且 tap 通道数不同，两者都要用参数覆盖：

| 项 | b18 | b28 |
| --- | --- | --- |
| `--trunk` | `model.blocks.17/911` | `model.blocks.27/1429` |
| `--taps`（第 1 个） | `model.policy_head.conv1p/918` | `model.policy_head.conv1p/1436` |
| `--taps`（第 2 个） | `model.policy_head.biasg/bias/921` | `model.policy_head.biasg/bias/1439` |
| `--taps`（第 3 个） | `model.value_head.conv1/944` | `model.value_head.conv1/1467` |
| tap 通道数 | 48 / 48 / 48 | **64 / 64 / 128** |
| `KATAGO_CTRUNK` | 384 | **512** |
| 校准目录 | `calib/tap-19x19` | `calib/tap-19x19-b28` |

```bash
python scripts/cut_taps.py \
  --base b28_gembed.onnx --full b28_ns8.onnx --out b28_taps.onnx \
  --trunk "model.blocks.27/1429" \
  --taps "model.policy_head.conv1p/1436,model.policy_head.biasg/bias/1439,model.value_head.conv1/1467"
```

**通道数不再写死**：`cut_taps.py` 从全图的生产者推断 —— `Conv` 取权重的 oc，
`biasg` 是 `Add` 则沿第一个输入回溯到带权重的 `Conv`。这里不能用
`shape_inference`：291 MB 的 b28 图上它跑不出中间张量的形状（实测只覆盖图输出）。

### 2.4 量化配方

```bash
# ACT_BW 控制位宽，QUANT_CAL 控制校准算法（默认 entropy）
ACT_BW=8 QUANT_CAL=entropy python scripts/build_t8pc.py all   # int8，推荐
ACT_BW=16 QUANT_CAL=entropy python scripts/build_t8pc.py all  # 更高精度，慢 2.2x
```

`build_t8pc.py` 会依次做 convert 与 quant。

#### 校准算法（2026-12-27 实测，SM8550，b18 tap-split，同一 6 子局面）

| 算法 | whiteWin | whiteLead | policy corr | ownership corr | top-1 |
| --- | --- | --- | --- | --- | --- |
| **entropy** | **0.5249** | 0.257 | **0.9769** | **0.9702** | **✓ 与参照一致** |
| min-max | 0.7589 | 2.862 | 0.9436 | 0.7391 | ✗ |
| sqnr | **0.6390** | 1.461 | 0.8100 | 0.9562 | ✗ |
| mse | 0.6444 | 1.404 | 0.6609 | 0.9528 | ✗ |
| percentile 99.9 | 0.6387 | 1.267 | 0.6263 | 0.9365 | ✗ |
| 全精度参照 | 0.6157 | 0.976 | — | — | — |

**结论：`entropy` 是唯一让 top-1 与全精度一致的选择**，且 policy / ownership 的
相关性都到 0.97。它优化的是分布匹配（KL 散度），对 policy 这种概率分布最友好。

代价是 value 头仍偏（whiteWin 0.525 vs 0.616，−14.7%）。`sqnr` 的 value 更准
（+3.8%）但 policy 会掉到 0.81，**下棋场景不划算**。

#### `--quantization_overrides` 不可靠

三个 tap 的量程曾试图用 override 显式加宽（`conv1p [-16,10]`、`biasg [-12,11]`、
`value [-70,60]`）。**实测证明 override 不能依赖**：

| 用法 | 结果 |
| --- | --- |
| 只改量程（全 8-bit，value 收窄到 [-50,45]） | policy 正常，但 **whiteWin 饱和到 0.99995** |
| 混位宽（policy 8-bit + value 16-bit） | 同样饱和到 **0.99995** |
| 全部 16-bit | 正常（但这是 `--act_bitwidth 16` 的功劳，不是 override） |

**根因**：`--quantization_overrides` 的 `bitwidth` 只写进 encoding 元数据，
HTP 对输入是 8-bit 的算子强制输出 8-bit；而单独调量程时，量化器按 override
算 scale、实际计算却按另一套，两者不一致就会饱和。

**所以量程不要靠 override 控制，靠 `--act_bitweight` + `--act_quantizer_calibration`
这两个开关。** 需要更窄量程时，改切点（见 §2.13）而不是改 override。

### 2.5 校准数据

- **来源**：真实对局局面，不是合成随机数
- **标定集**：660 局面（SGF seed 11）
- **验证集**：60 局面（SGF seed 99），**与标定集不重叠**
- **`--input_list` 列序 = DLC 输入序**：`InputSpatial ginputresult InputMask`
  （按图内首次使用排序，`InputMask` 最晚）。列序错了量化器会报
  `populateInputTensor FromFiles failed`

### 2.6 CPU 头尾部

`computeNNHeadTaps`（`cpp/neuralnet/nnhead.cpp`）负责图外部分：

- 图输出是 NHWC `[y][x][C]`，头内部统一转 CHW
- policy：g 支路补 MISH + mask + gpool → 1x1 投影得全局偏置；p 支路补 MISH + mask +
  bnRelu + 1x1 卷积得 361 个点位 logit；pass 由 gpool 投影得到
- value：补 mask + gpool → 两层全连接（v2 → v3 / sv3）
- 权重布局由 `weightOrderIsOCFirst()` 决定，必要时转置

### 2.7 验证口径（三个指标，缺一不可）

| 指标 | 定义 | 本方案 |
| --- | --- | --- |
| meanCorr | 60 局面 policy 分布与 ORT float 的皮尔逊相关均值 | 0.9755 |
| top-1 | argmax 选点与 float 一致的局面数 | 53/60 |
| L1(TV) | 总变差距离 `0.5·Σ|p−q|` | 0.1106 |

**只看 top-1 会被误导**：7 局面集上 `mid` 变体 0.9413 最好，换到 60 局面只有
0.9547。任何「更优」结论必须先在 60 局面上复现。

### 2.8 复现命令

```bash
# 1) 导出全图（-skip-scale8 必加）
katago dumponnx -model b18.bin.gz -out b18_full.onnx -nn-x-len 19 -nn-y-len 19 -skip-scale8

# 2) 切图（3 个 tap）
python scripts/cut_taps.py

# 3) 池化改写 + mask 折叠
python scripts/rewrite_b18_pool.py
python scripts/rewrite_mask_fold.py

# 4) 转 f32 dlc + 量化（ACT_BW=16 即混合精度）
python scripts/build_t8pc.py all
ACT_BW=8  python scripts/build_t8pc.py all     # 纯 int8

# 4b) 基线 + 10 个 gpsum 张量升 16-bit
python scripts/build_tap_sel16.py gpsum16 gpsum

# 4c) HTP 离线缓存（必须；缺了设备端会输出全零，见 §2.10）
#     build_tap_sel16.py 已内置这一步，产物即最终的 i8c.dlc；
#     若手工调用 qairt-quantizer，则量化后必须补跑：
snpe-dlc-graph-prepare.exe \
    --input_dlc exp_gpsum16_i8c.dlc --output_dlc exp_gpsum16_i8c_htp.dlc \
    --htp_socs sm8550 \
    --set_output_layers model.policy_head.conv1p/918 \
    --set_output_layers model.policy_head.biasg/bias/921 \
    --set_output_layers model.value_head.conv1/944
# --htp_socs 必须覆盖目标 SoC：SM8550 -> sm8550（HTP v73）、SM8850 -> sm8850（v81）
# 产物体积会明显变大（b28: 77 MB -> 152 MB），这是缓存记录，正常

# 5) 设备端采集真实局面（root 运行）
adb push scripts/collect_calib.sh /data/local/tmp/
adb shell su 0 sh /data/local/tmp/collect_calib.sh \
    /data/local/tmp/libkatago.so /data/local/tmp/b18.bin.gz \
    /sdcard/ktcli/calib.gtp /sdcard/calib
adb pull /sdcard/calib ./calib

# 6) 60 局面验证
python scripts/validate_positions.py --dumps ./val_mid \
    --sweep ./val_mid_out.txt --onnx ./b18_full.onnx --limit 60
```

### 2.9 环境变量

量化脚本**不内置任何路径**，全部通过环境变量配置：

| 变量 | 指向 | 用于 |
| --- | --- | --- |
| `QAIRT_SDK` | QAIRT 2.51 根目录 | `build_t8pc.py` / `build_tap_sel16.py` / `build_full18.py` |
| `KATAGO_PY` | Python 解释器（需装 onnx / tensorflow） | 同上 |
| `KATAGO_TMP` | 工作目录（放 onnx / dlc / 校准集） | 同上 |
| `CALIB_IL` | 校准列表文件 | `build_tap_sel16.py` / `build_full18.py` |
| `BASE_ENC` | 基准编码 JSON | 同上 |
| `MODEL_NAME` | 产物名（默认从 onnx 名推） | `build_full18.py` |
| `OUT_DIR` | 产物目录（默认 `KATAGO_TMP`） | 同上 |
| `STUB_BASE` | 存根骨架 | 同上 |
| `HTP_SOCS` | 目标 SoC（逗号分隔） | `build_tap_sel16.py` / `build_full18.py`，默认 `sm8550` |
| `VTCM_OVERRIDE` | VTCM 大小（MB） | 同上，不设则用 SoC 最大值 |

示例：

```bash
export QAIRT_SDK=/opt/qairt/2.51.0.260929
export KATAGO_PY=$(which python3)
export KATAGO_TMP=$PWD/work

python scripts/build_full18.py full18 gpsum
```

### 2.10 HTP 离线缓存（最容易漏、后果最隐蔽的一步）

`qairt-quantizer` 产出的 dlc 里**只有量化参数，没有 HTP 离线缓存**。
设备端 `Snpe_DlContainer_Open` 能打开它、`Build` 也会返回 OK，
但 HTP 执行后输出恒为量化零点（b28 实测：`OUTG1=128` / `OUTP1=185` / `OUTV1=135`），
表现为 **winrate 恒为 0、policy 均匀分布**。

必须补一步：

```bash
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 --set_output_layers <每个输出节点>
```

**判断是否做了这一步**：dlc 体积会翻倍左右（b28 77 MB → 152 MB），
`strings` 能搜到 `sm8550` / `vtcm`。

**没做时的日志特征**：

```
SNPE: ValidateCache -> FAIL
SNPE: ErrorCodeGetLastErrorCode -> 1700 (0x6a4)
   error_message=Memory Corruption detected. Backend interface function pointer is NULL
[E/SNPE-DebugLog] [USER_ERROR:DNN_RUNTIME] QnnDsp <E> unexpected GraphHtpSettings option 66
SNPE: Build -> OK          <- 注意这里仍然 OK，极具误导性
```

**`--htp_socs` 必须与设备 SoC 一致**。SM8550 用 `sm8550`（HTP v73），
SM8850 用 `sm8850`（v81）。用错 SoC 生成的缓存不会被设备接受。

详见 `docs/Pitfalls.md` §3.13。

### 2.11 脚本清单

| 脚本 | 用途 |
| --- | --- |
| `scripts/trunk_gembed.py` | trunk 改接：删 `linear_global`，输出改名 `ginputresult` 作为新输入 |
| `scripts/make_gembed_calib.py` | 算 `gembed`（`global @ ginputw`）补校准列 |
| `scripts/cut_taps.py` | 把 3 个 tap 嫁接进 trunk 图 |
| `scripts/rewrite_b18_pool.py` | `ReduceSum/Max` → `AveragePool/MaxPool` |
| `scripts/rewrite_mask_fold.py` | 折叠 mask 标量链 + mask 乘改常量乘 |
| `scripts/build_t8pc.py` | f32 dlc → int8/16-bit dlc（`ACT_BW` 控制激活位宽） |
| `scripts/build_tap_sel16.py` | 按张量子串选 16-bit |
| `scripts/build_tap_blk16.py` | 指定 trunk block 用 16-bit 激活 |
| `scripts/build_tap_exp.py` | 参数化试量化 |
| `scripts/make_calib_gtp.py` | SGF → GTP 回放脚本 |
| `scripts/collect_calib.sh` | 设备端采集真实局面（root） |
| `scripts/validate_positions.py` | 60 局面验证（**PC 侧 ORT 对拍，非设备实测**） |
| `scripts/quantize_dlc.py` | 通用 dlc 量化（含 HTP prepare） |
| `scripts/quantize_dlc_int8.py` | 端到端 int8 流程（含 HTP prepare） |
| `scripts/verify_int8.py` | int8 与 float 的一致性抽查 |
| `scripts/pool_rewrite.py` | `ReduceMean/Max/Sum(x,[2,3])` → `AveragePool/MaxPool` |
| `scripts/mask_const.py` | 折叠 `mask_sum` 的 sqrt/div 为常量 |

---

### 2.12 tap-split + 16-bit 实测（2026-12-26，SM8550）

tap-split 的价值在 16-bit 激活下才真正体现 —— 8-bit 的 value tap 步长 0.51 会把
value 头打穿，16-bit 才把它救回来。实测（b18，同一 6 子局面，`kata-raw-nn 0`）：

| 方案 | policy max | whiteWin | whiteLead | varTimeLeft | ownership 范围 |
| --- | --- | --- | --- | --- | --- |
| **tap 16-bit（新）** | **0.29297** | **0.629751** | **1.183** | **47.252** | **−0.765 … 0.772** |
| 设备 float DLC | 0.28962 | 0.622587 | 1.196 | 47.978 | −0.766 … 0.776 |
| 桌面全精度 | 0.30493 | 0.615682 | 0.976 | 48.463 | −0.769 … 0.776 |
| 完整图 16-bit（旧） | 0.29932 | 0.618881 | 1.091 | 47.707 | −0.707 … 0.700 |
| 完整图 int8 | 0.19394 | 0.797129 | 2.448 | 27.726 | −0.741 … 0.701 |
| tap 8-bit | 0.23462 | 0.758894 | 2.862 | 35.835 | −0.659 … 0.754 |

相关性（361 点，对比桌面全精度）：

| 方案 | policy corr | ownership corr |
| --- | --- | --- |
| **tap 16-bit** | **0.9984** | **0.9979** |
| 完整图 16-bit | 0.9986 | 0.9957 |
| 完整图 int8 | 0.9072 | 0.6621 |

速度（3×2000 visits，热缓存）：

| 方案 | 耗时 |
| --- | --- |
| 完整图 8-bit | 10 秒 |
| **tap 16-bit** | **24 秒** |
| 完整图 16-bit | 25 秒 |

**结论**：tap 16-bit 与完整图 16-bit 速度相当（24 vs 25 秒），但
ownership 相关性更好（0.9979 vs 0.9957），量程也更接近 float（0.772 vs 0.700）。
**b18 已切到 tap 16-bit。**

### 2.13 `dlc.cache` 陷阱（会导致「改了没效果」）

引擎会在 `.dlc` 旁边生成 `xxx.dlc.cache`（HTP 离线缓存）。**只要 cache 存在，
换掉 `.dlc` 也不会生效** —— 引擎读的是缓存。

实测踩过：int8 换 16-bit 后输出**逐位相同**，看起来像"16-bit 没生效"，
实际是 `taptest/kata1-b18c384nbt-*.dlc.cache` 还是 int8 那版。

```bash
adb shell "su -c 'rm -f /path/to/*.dlc.cache'"
```

清掉后输出立刻变成 16-bit 的结果（whiteWin 0.759 → 0.630）。
**凡是换 DLC 后输出没变，第一件事就是删 cache。**

---

## 三、DLC：完整图（head 在图内）

### 3.1 为什么从 tap-split 改为完整图（该判断已被推翻，见 §2.12）

> **2026-12-26 修正**：本节原判断与实测数据相反，保留原文以记录决策过程。

**原文**：tap-split 把 head 拆到 CPU 后，float head 消费的是**未与主干协同校准**的
int8 tap，value 精度损失明显。完整图让量化器把 trunk + head 一起校准，误差协同。

**推翻依据**（60 局面 seed 99，以及 SM8550 同局面实测）：

| 方案 | policy corr | ownership corr | whiteWin | 耗时（3×2000 访） |
| --- | --- | --- | --- | --- |
| **tap 16-bit** | **0.9984** | **0.9979** | **0.6298** | **24 秒** |
| 完整图 16-bit | 0.9986 | 0.9957 | 0.6189 | 25 秒 |
| tap int8 | 0.9755 | — | 0.7589 | — |
| 完整图 int8 | 0.9072 | 0.6621 | 0.7971 | 10 秒 |

tap-split 的**主要短板只有一个：value tap 的量程太宽**（[-70, 60]，8-bit 步长 0.51）。
升 16-bit 后（步长 0.002）问题消失，与完整图 16-bit 速度相当而 ownership 更好。

**当前结论**：默认 tap-split + 16-bit；`dlc.cache` 必须随 DLC 一起清（§2.13）。

### 3.2 结构

| 项 | 值 |
| --- | --- |
| 输入 | `InputSpatial` (1,22,19,19) / `InputMask` (1,1,19,19) / `InputGlobal` (1,19,1,1) |
| 输出 | 5 个头（OutputPolicy / OutputValue / OutputScoreValue / OutputOwnership / OutputPolicyPass） |
| 量化 | min-max / asymmetric / CLE / per-channel / HTP |
| 位宽 | 激活 8、权重 8、bias 8 |

### 3.3 构建方法

```bash
# 1. 图改写（QNN 兼容性）
python scripts/pool_rewrite.py <b18_full.onnx> <bf1.onnx>
python scripts/mask_const.py   <bf1.onnx>      <bf2.onnx>

# 2. 量化（gpsum 16-bit，自动生成存根）
CALIB_IL=<校准列表> \
PYTHONPATH=<QAIRT>/lib/python \
python scripts/build_full18.py full18 gpsum
```

`build_full18.py` 会自动从 DLC 提取输出节点名并生成配套存根（`<MODEL_NAME>.bin.gz`）。

### 3.4 实测

| 权重 | 结构 | 大小 | nnEvals/s |
| --- | --- | --- | --- |
| b18 完整图 | head 在图内 | 27.3 MB | **356.74** |
| b18 tap-split（旧） | head 在 CPU | 27.2 MB | 348.96 |
| b28 完整图 | head 在图内 | 77.2 MB | 180.60 |

b28 精度（60 局面）：meanCorr **0.9076**、top1 47/60、最差 0.0410。

精度（q000：单白子 D16，贴目 7.5）：

| 权重 | whiteWin | whiteLead |
| --- | --- | --- |
| b18 完整图 | 1.000000 | 34.167 |
| b18 tap-split（旧） | 0.991537 | 15.599 |
| b28 完整图 | 0.946962 | 9.775 |

### 3.5 换尺寸的适配（b28 实测）

**`cut_taps_auto.py` 自动处理尺寸差异**，不需要手工改常量：

| 项 | b18 | b28 | 自动处理 |
| --- | --- | --- | --- |
| trunk 输出 | `trunk/tip/mask/917` | `trunk/tip/mask/1435` | `--trunk` 参数 |
| tap 通道数 | 48 | 64 / 64 / 128 | 从 ONNX shape 推断 |
| `ginputresult` 维度 | 384 | **512** | 从 ONNX 推断 |
| gpsum 张量数 | 10 | 22 | 按名字匹配 |

b28 的 gpsum 量程更极端（`blocks.17` 达 `[-95, 3954]`），16-bit 覆盖的收益比 b18 更明显。

**b28 实测**（TF 直转）：`mean 1.0000`，**205.91 nnEvals/s**（4 线程）。
> 注意：该 `1.0000` 是 PC 侧 ORT 对拍的结果（见 §0.1.2 的口径说明），
> 不代表设备可运行。b28 在设备上必须额外做 HTP 离线缓存（第 10 步）。

### 3.6 完整流程（b18 / b28 通用）

```bash
# 1. 改接 InputGlobal -> ginputresult
python scripts/rewire_global_input.py --in <full.onnx> --out gembed.onnx

# 2. 切 trunk（trunk 输出名从 ONNX 查）
python scripts/export_trunk_onnx.py --onnx gembed.onnx \
    --trunk-output trunk/tip/mask/1435 --out trunk.onnx

# 3. 切 tap（自动检测，通吃 b18/b28）
python scripts/cut_taps_auto.py --base trunk.onnx --full gembed.onnx \
    --out taps.onnx --trunk trunk/tip/mask/1435

# 4. 池化 + mask 折叠
python scripts/rewrite_b18_pool.py taps.onnx taps_pool.onnx
python scripts/rewrite_mask_fold.py taps_pool.onnx taps_pool_c.onnx

# 5. TF 直转
ONNX2TF_PY=<venv-quant python> python scripts/onnx_to_tf_pb.py \
    --onnx taps_pool_c.onnx --out frozen.pb

# 6. TF -> DLC
snpe-tensorflow-to-dlc --input_network frozen.pb -o f32.dlc \
    -d InputSpatial 1,19,19,22 -d InputMask 1,19,19,1 -d ginputresult 1,1,1,<cTrunk> \
    --out_node PartitionedCall/OUTP1 --out_node PartitionedCall/OUTG1 --out_node PartitionedCall/OUTV1

# 7. 生成存根（make_stub.py 会**原样保留**模型文件里已有的 ginputw 块）
python scripts/make_stub.py <full.bin.gz> stub.bin.gz
#    只有模型文件里确实没有 ginputw 时才补（add_ginputw.py 带 .T）：
#    python scripts/add_ginputw.py <full.onnx> stub.bin.gz stub_g.bin.gz
#
#    ⚠ 存根里 ginputw 必须是 [ic][oc] = [19, cTrunk]（引擎按 gInputW[i*C+oc] 读）。
#      写成 [oc][ic] 会让 gembed 与真值相关只有 0.0006，表现为 policy 形状正常、
#      数值全偏、value 头崩。判据见 docs/Pitfalls.md §3.28。
#
#    ⚠ tap 存根末尾还要追加一行输出层声明（见第 11 步）。

# 8. 采集校准数据（用带 ginputw 的 DLC 转储 gembed）
#    见 docs/Pitfalls.md §3.12

# 9. 量化
qairt-quantizer --input_dlc f32.dlc --output_dlc i8.dlc \
    --input_list input_list.txt ...（见 §2.4）

# 10. HTP 离线缓存（必须；见 §2.10）
snpe-dlc-graph-prepare.exe --input_dlc i8.dlc --output_dlc i8_htp.dlc \
    --htp_socs sm8550 \
    --set_output_layers PartitionedCall/OUTP1 \
    --set_output_layers PartitionedCall/OUTG1 \
    --set_output_layers PartitionedCall/OUTV1
mv i8_htp.dlc i8.dlc        # 引擎按同基名找 .dlc

# 11. 存根尾部必须有输出层声明（否则引擎只拿到 1 个输出）
#     SNPE_OUTPUT_LAYERS=PartitionedCall/OUTP1,PartitionedCall/OUTG1,PartitionedCall/OUTV1
#     build_full18.py 的 write_stub() 会自动写；手工流程要自己追加
```

### 3.7 设备侧验收（必做）

转换精度达标（§0.1.2）只是必要条件。交付前必须在目标设备上确认：

```bash
# 1) 日志里这行必须出现（而不是 skipped）
grep "SetOutputLayers" run.log
#    OK 形式：SNPE: SetOutputLayers -> OK
#    失败形式：SNPE: SetOutputLayers -> skipped (no output layer names)

# 2) 输出必须是 3 个，且数值非零
grep "I/O layers" run.log          # 期望 "3 in, 3 out"
grep -A1 "STATS" run.log           # 期望 min/max 覆盖一定范围，不能全是 0.0000

# 3) runtime 必须是 HTP（id=3），不是 2
grep "RuntimeListAdd" run.log      # 期望 RuntimeListAdd(3) -> OK

# 4) 实跑一局，winrate 合理（空盘 b28 约 0.95）
```

四项任一不满足，按 `docs/Pitfalls.md` §3.13 排查。

---

## 四、TF 直转（精度最高的路径）

### 4.1 为什么需要它

`snpe-onnx-to-dlc`（ONNX 中转）的精度明显低于 `snpe-tensorflow-to-dlc`（TF 直转）：

| 路径 | mean（60 局面） | 平均差 vs TF 直转 |
| --- | --- | --- |
| **TF 直转** | **1.0000** | — |
| ONNX 中转 | 0.8198 | 0.1791 |

速度：**405.10 nnEvals/s**。

**根因**：TF 的 Grappler 优化器做了大量算子融合（TF 路径 508 节点 / 67 Conv，
ONNX 路径 767 节点 / 122 Conv），中间张量更少，量化误差更小。

### 4.2 流程

```bash
# 1. ONNX -> TF frozen graph
ONNX2TF_PY=<venv-quant 的 python> python scripts/onnx_to_tf_pb.py \
    --onnx taps_pool_c.onnx --out frozen.pb --cal-dir calib_set --n-calib 50

# 2. TF -> f32 DLC
snpe-tensorflow-to-dlc --input_network frozen.pb -o f32.dlc \
    -d InputSpatial 1,19,19,22 -d InputMask 1,19,19,1 -d ginputresult 1,1,1,384 \
    --out_node PartitionedCall/OUTP1 \
    --out_node PartitionedCall/OUTG1 \
    --out_node PartitionedCall/OUTV1

# 3. 量化（注意 input_list 顺序与 ONNX 路径不同）
qairt-quantizer --input_dlc f32.dlc --output_dlc i8.dlc \
    --input_list input_list_tf.txt \
    --act_quantizer_calibration min-max --act_quantizer_schema asymmetric \
    --param_quantizer_calibration min-max --param_quantizer_schema asymmetric \
    --apply_algorithms cle --use_per_channel_quantization \
    --target_backend HTP --act_bitwidth 8 --weights_bitwidth 8 \
    --bias_bitwidth 8 --float_bitwidth 32
```

**`input_list_tf.txt` 的列序**：`spatial mask gembed`（ONNX 路径是
`spatial gembed mask`）。列序错了会报
`populateInputTensorFromFiles failed for input tensor with name inputmask_0`。

### 4.3 `onnx_to_tf_pb.py` 解决的五个问题

| # | 问题 | 解法 |
| --- | --- | --- |
| 1 | onnx2tf 的 saved_model 把计算逻辑包在 FunctionDef 里，`graph_def` 只剩 249 个 Placeholder。QAIRT 只读 `graph_def` | `convert_variables_to_constants_v2` 展开成 1656 节点扁平图 |
| 2 | QAIRT 的 TF 转换器不支持 `Softplus`（Mish 的标准分解） | 改写成 `Log(1 + Exp(x))`，114 个节点 |
| 3 | 输入节点名是小写（`inputspatial`），引擎要求 `InputSpatial` | 重命名 |
| 4 | biasg 的 Conv 被 onnx2tf 命名成 `tf.nn.convolution_N`，引擎按 `conv1g` 识别 | 从 `Identity_1` 反向追到 Conv2D 并改名 |
| 5 | frozen 产生 `Func/` 命名空间前缀，节点引用断裂 | 去掉前缀 |

### 4.4 输出节点命名

引擎按名字识别三个 tap：

| 输出 | 名字 | 引擎匹配规则 |
| --- | --- | --- |
| policy 局部 | `PartitionedCall/OUTP1` | 含 `conv1p` |
| policy 全局 | `PartitionedCall/OUTG1` | 含 `conv1g` |
| value | `PartitionedCall/OUTV1` | 含 `value_head` |

`--out_node` 必须指向**实际计算节点**（Conv2D），不是 `Identity` 或
`output/_24x` —— QAIRT 会把 `biasg` 的 Add 融进前面的 Conv2D，输出名取的是 Conv2D。

### 4.5 环境要求

| 组件 | 版本 | 用途 |
| --- | --- | --- |
| Python 3.10 或 3.12 | — | QAIRT 的 `libPyIrGraph310/312.pyd` 只支持这两个 |
| TensorFlow | 2.16.1 | `snpe-tensorflow-to-dlc` 需要 |
| onnx2tf | — | ONNX → saved_model（用独立环境，如 venv-quant） |

`ONNX2TF_PY` 环境变量指定 onnx2tf 用的 Python（默认与当前解释器相同）。

---

## 五、tflite 产物

统一流水线：`fold_norm → pool_rewrite → mask_const → onnx2tf → 量化 → 重排`。

### 5.1 一键构建（唯一入口）

```bash
# b10 / b15 / b40 / b60：InputGlobal 是 rank4，不要 flatten
python scripts/build_tflite.py \
    --onnx  work/b10/kata1-b10c128-s1141046784-d204142634.onnx \
    --out   out/kata1-b10c128-s1141046784-d204142634.tflite \
    --cal-dir calib/cal_rep

# b40 额外要 --keep-shape-input：保留 InputGlobal 的 [1,19,1,1]
python scripts/build_tflite.py \
    --onnx  work/b40/kata1-b40c256-s12860905472-d3197353276.onnx \
    --out   out/kata1-b40c256-s12860905472-d3197353276.tflite \
    --cal-dir calib/cal_rep --keep-shape-input InputGlobal

# b20：InputGlobal 是 rank4，必须先 flatten 成 rank2
# --flatten-gemm 是为了逐字节复现（Gemm 比 MatMul 多一个 RESHAPE）
python scripts/build_tflite.py \
    --onnx  work/b20/kata1-b20c256x2-s5303129600-d1228401921.onnx \
    --out   out/kata1-b20c256x2-s5303129600-d1228401921.tflite \
    --cal-dir calib/cal_rep --flatten --flatten-gemm
```

需要 `.bin.gz` 存根时加 `--stub <官方模型>`：

```bash
python scripts/build_tflite.py ... \
    --stub work/kata1-b10c128-s1141046784-d204142634.txt.gz
```

脚本内部依次调用（每一步都可以单独跑，便于排查）：

| 步 | 脚本 | 作用 |
| --- | --- | --- |
| -1 | `katago dumponnx` | 官方 `.bin.gz`/`.txt.gz` → ONNX（`-nn-x-len 19 -nn-y-len 19 -skip-scale8`） |
| 0 | `flatten_global_input.py` | `InputGlobal` rank4 → rank2（**仅 b20**，加 `--gemm`） |
| 1 | `fold_norm.py` | `Conv → Mul(scale) → Add(bias)` 合成带偏置 Conv |
| 2 | `pool_rewrite.py` | `ReduceMean/Max/Sum(axes=[2,3])` → `AveragePool/MaxPool` |
| 3 | `mask_const.py` | `Sqrt(mask_sum)`/`Div(mask_sum)` 折成常量 19 / 1/361 |
| 4 | `onnx2tf -osd` | ONNX → SavedModel（NHWC） |
| 5 | `quantize_tflite_rep.py` | SavedModel + 代表数据集 → int8 tflite |
| 6 | `reorder_tflite_outputs.py` | 输出顺序改成 `3,1,4,2,0` |
| 7 | `make_stub.py` | 官方模型 → `.bin.gz` 存根（可选） |

### 5.2 可复现性验证

**从官方模型文件开始**（`go/newfolder/1/*.bin.gz` / `*.txt.gz`）→ `dumponnx`
→ `build_tflite.py`，产物与 `go/newfolder/3/` **逐字节一致**（md5 相同）：

| 模型 | md5 | 状态 |
| --- | --- | --- |
| b10 | `aba889827eb8e9fa665048b045187b24` | ✅ 逐字节一致 |
| b15 | `d75082fb59544cdafc1854c5cb36b127` | ✅ 逐字节一致 |
| b20 | `6439ec590f9125c548950cd64526999e` | ✅ 逐字节一致 |
| b40 | `6dfa3cb3562f722fe6e7e80aa87da570` | ✅ 逐字节一致 |
| b60 | `973e56a4f3035ded81ca23866b65f128` | ✅ 逐字节一致 |

复现要点：

1. **源 ONNX 由 `katago dumponnx` 从官方模型导出**。convnet **不要**加
   `-transformer-nhwc`（那是 TF3 专用的），但**必须**带 `-skip-scale8`：

   ```bash
   gunzip -c kata1-b10c128-s1141046784-d204142634.txt.gz > b10.txt
   katago dumponnx -model b10.txt -out b10.onnx \
       -nn-x-len 19 -nn-y-len 19 -skip-scale8
   ```

   `-skip-scale8` 不加会多一层激活 rescale，图结构就变了。
   导出参数不同，后面每一步都会跟着变。

   > 重新导出的 ONNX **文件 md5 可能与历史文件不同**：ONNX 里存了
   > `katago.info.sourceSha256`（源模型文件的哈希），换个容器格式
   > （`.txt.gz` vs `.bin.gz`）哈希就变。**图结构和权重完全一致**，
   > 最终 tflite 不受影响 —— 已实测 b10/b20 用重新导出的 ONNX 跑，
   > 产物 md5 与 `3/` 相同。
2. **b20 必须 `--flatten --flatten-gemm`**。它的 `InputGlobal` 是 rank4
   `[1,19,1,1]`，不 flatten 会让 `ginputw` 的 1x1 Conv 被当成 NHWC 读
   （`Cin=1`），报 `input_channel % filter_input_channel != 0`。
   `--flatten-gemm` 用 Gemm 而不是 MatMul 表达 `ginputw` 投影 ——
   Gemm 会被 onnx2tf 转成 `FULLY_CONNECTED` + 一个额外的 `RESHAPE`，
   不加这个参数产物少 664 字节，和 `3/` 对不上。
3. **b20 不要手工把 `ginputw` 的 Gemm 转成 Conv**。onnx2tf 自己会转，
   手工转会掉 0.026 精度（0.9518 → 0.9257）。
4. **b40 必须 `--keep-shape-input InputGlobal`**。不加的话 onnx2tf 会把
   `InputGlobal` 从 `[1,19,1,1]` 转成 `[1,1,1,19]`，产物多 352 字节，
   和 `3/` 对不上。b10/b15/b60 不需要这个参数。
5. **量化必须用代表数据集**（`quantize_tflite_rep.py`），不能手填 min/max。
   校准集用 `calib/cal_rep`（300 局，NCHW），脚本内部会按需转 NHWC。
6. **不要加 `_experimental_disable_per_channel`**。保持 TF 默认即可，
   加了反而和 `3/` 的产物对不上。

### 5.3 存根（.bin.gz）

`make_stub.py` 从官方完整模型生成存根：保留头部 + `ginputw` + `trunk/norm`
到 EOF，丢掉 ~93 MB 的 trunk 卷积块。

```bash
python scripts/make_stub.py --name=<完整模型名> <官方模型> <输出.bin.gz>
```

- `--name` 用于对齐 `3/` 的产物：katagotraining.org 的 `.txt.gz` 第一行只有
  `b10c128-...`，而引擎期望 `kata1-b10c128-...`。
- 存根的**解压内容**与 `3/` 逐字节一致（b10/b15/b20/b40/b60 五个全部验证过）；
  压缩后的字节会因 gzip 的 `mtime`/`level` 不同而不同（`3/` 是 level 9 +
  当时时间戳，脚本用 level 6 + `mtime=0` 保证可复现）。引擎只读解压后的
  内容，不影响加载。

### 5.4 精度实测

| 源模型 | 大小 | meanCorr | top1 | L1(TV) | 最差局面 | FC |
| --- | --- | --- | --- | --- | --- | --- |
| `kata1-b10c128-...d204142634` | 3.1 MB | 0.9641 | 49/60 | 0.1232 | 0.7631 | 0 |
| `kata1-b15c192-...d466197061` | 10.1 MB | **0.9765** | 53/60 | **0.1020** | 0.7621 | 0 |
| `kata1-b20c256x2-...d1228401921` | 23.8 MB | 0.9518 | 44/60 | 0.1368 | 0.5871 | 1 |
| `kata1-b40c256-...d3197353276` | 47.3 MB | 0.9144 | 43/60 | 0.1950 | 0.4541 | 0 |
| `kata1-b60c320-...d3726032357` | 109.7 MB | 0.8835 | 40/60 | 0.2208 | 0.4114 | 0 |

**b20 保留 1 个 `FULLY_CONNECTED`**：onnx2tf 自己把 `ginputw` 的 Gemm 转出来的，
精度比手工转 Conv 高 0.026，速度不变。

### 5.5 b20 精度差距分布（60 局面）

| 手数 | meanCorr |
| --- | --- |
| 0-8 | 0.8822 |
| 9-30 | 0.9174 |
| 31-60 | 0.9735 |
| 61-100 | 0.9747 |
| 101-200 | 0.9876 |

差距集中在**中盘 9-60 手**，由少数局面主导。

---

## 六、mask 乘：既保精度又保速度的关键

图里有 114 个 `Mul(x, InputMask)`（mask 乘），数值上恒等于 1（19×19 满盘 mask 全 1），
所以看起来可以随意删除。**删了会同时毁掉精度和速度**，而换成合适的写法可以两者兼得。

### 6.1 三种写法，三种结果

| 版本 | mask 乘的写法 | meanCorr | top1 | L1(TV) | nnEval/s |
| --- | --- | --- | --- | --- | --- |
| v3 | 删除（换 Identity） | **0.8105** | 3/7 | — | 455.3 |
| v4 | 保留 `Mul(x, InputMask[1,1,19,19])` | 0.9746 | 3/7 | — | 356.5 |
| **v6** | **`Mul(x, const 1.0)`（逐张量常量）** | **0.9755** | 3/7 | **0.1106** | **420.6** |

### 6.2 为什么删掉 mask 乘会毁精度

mask 乘的输出张量带**自己的 int8 编码**，也就是一个**量化/物化边界**。删掉后
SNPE converter 会把 `Identity` 直接消除，把 mish 输出张量喂给后面的 Conv，
mish 张量失去校准过的编码，HTP 把两者融合——融合路径精度明显更差。

### 6.3 为什么换成逐张量常量乘就两全

`Mul(x, const 1.0)` 同样产生一个量化边界（保住精度），但没有
`[1,1,19,19]` 的 broadcast 开销（省下 16% 时间）。

```python
# Mul(x, InputMask)  ->  Mul(x, const 1.0)
new_nodes.append(helper.make_node("Mul", [other, "fold/one_c"], n.output,
                                  name=n.name + "/cmul"))
```

### 6.4 InputMask 输入仍然需要

mask 乘换成常量乘后，`InputMask` 仍被 10 个 `Add(x, InputMask)`（gpmaskshift，
图内归一化的偏置）引用，所以**不能**从图输入里删掉。
DLC 仍是 3 输入，顺序是 **`[InputSpatial, ginputresult, InputMask]`**
（按图内首次使用排序，`InputMask` 被 gpmaskshift 的 `Add` 用到，位置最晚）。
量化器的 `--input_list` 列序必须与之对齐。

---

## 七、混合精度：精度/速度连续可调

16-bit 激活只给**前 N 个 trunk block**，可在精度与速度之间连续取舍。

| 模型 | meanCorr | top1 | L1(TV) | nnEval/s |
| --- | --- | --- | --- | --- |
| int8 v6（全 8-bit） | 0.9755 | 53/60 | 0.1106 | **420.6** |
| b0_4（前 5 块 16-bit） | 0.9838 | 52/60 | 0.0840 | 240.1 |
| b0_6（前 7 块） | 0.9894 | 55/60 | 0.0742 | 213.5 |
| first9（前 9 块） | 0.9894 | 53/60 | 0.0681 | 192.4 |
| **b0_11（前 12 块）** | **0.9927** | **57/60** | 0.0613 | 167.9 |
| act16（全 16-bit） | 0.9955 | 57/60 | 0.0473 | 132.7 |

**误差主要在浅层累积**：只给后 3 块 16-bit 完全无效（0.9738），
给前 5 块就 +0.8 个点，前 12 块达 0.9927。

### 7.1 三个档位（按用途选）

| 档位 | 配置 | meanCorr | nnEval/s | 适用 |
| --- | --- | --- | --- | --- |
| **速度优先（定案）** | **gpsum16** | **0.9767** | **420.6** | 对局实时 |
| 均衡 | mix12（前 12 块 16-bit） | 0.9927 | 167.9 | 让棋/分析 |
| 精度优先 | act16（全 16-bit） | 0.9955 | 132.7 | 让棋/分析 |

`gpsum16` 的速度实测（同机 benchmark，nnEvals/s）：

| 线程 | v6 | gpsum16 | 差异 |
| --- | --- | --- | --- |
| 1 | 211.4 | 206.3 | -2.4% |
| 2 | 401.1 | 402.8 | +0.4% |
| 3 | 404.0 | 404.0 | 0 |
| 5 | 395.6 | 400.3 | +1.2% |

10 个张量的 16-bit 编码开销在测量噪声内，**可以认为免费**。

---

## 八、gpsum16 固化（定案方案）

### 8.1 原理

`gpsum` 是 `AveragePool(19x19) * 361` 的输出（全局池化求和），量程极宽
（block 11 达 [-97, 3079]），8-bit 步长 12.45。图内 `/361` 之后误差落在 0.0173，
与 gpool 输出自身的 8-bit 步长（0.0345）同量级——gpsum 的量化噪声主导了 gpool 路径。
升到 16-bit 后误差降到 6.7e-5（比 gpool 步长小 514 倍）。

### 8.2 步骤

```bash
# 前置：基线必须已生成 encoding json
ACT_BW=8 python scripts/build_t8pc.py all      # 产出 b18_taps_c_i8c_encoding.json

# 定案：把名字含 gpsum 的张量升 16-bit，其余保持 8-bit，重新量化
python scripts/build_tap_sel16.py gpsum16 gpsum
```

`build_tap_sel16.py` 做了什么：

1. 读 `b18_taps_c_i8c_encoding.json`（上一步 dump 的逐张量编码）
2. 把名字含 `gpsum` 的张量 `bitwidth` 改成 16，其余不动
3. 用同一份校准集重量化，输出 `<tag>.dlc`

**注意**：tap 的 RANGES override 会强制 `bitwidth=8`，所以**不能**用
`gpsum,tap` 一起传——tap 升 16-bit 实测与 gpsum16 逐位相同。

### 8.3 产物与指标（60 局面独立验证集，seed 99）

| 指标 | gpsum16 | v6 | 差异 |
| --- | --- | --- | --- |
| meanCorr | **0.9767** | 0.9755 | +0.12 |
| top1 | 51/60 | 53/60 | -2（60 样本下的噪声） |
| L1(TV) | **0.1084** | 0.1106 | -2.0% |
| 最差局面 | **0.8808** | 0.8369 | +0.044 |
| nnEvals/s | 420.6 | 420.6 | 0 |

**部署**：`<name>.dlc` 与 `<name>.bin.gz` 必须同名成对放在同一目录；
只放一个会回落到 Eigen CPU。

---

## 九、从零量化流程（b28 为例，b18 同理）

**为什么只能走完整图、为什么不做 16-bit —— 论证在 `Pitfalls.md` §3.16 / §3.17，
这里只写配方。** 结论：全 8-bit，60 校准局面。

### 9.1 完整链路（原始权重 → 可部署 dlc）

```bash
# 0) 原始 .bin.gz 解压（导出工具不吃 gzip）
gunzip -c kata1-b28c512nbt-xxx.bin.gz > kata1-b28c512nbt-xxx.bin

# 1) 模型文件 → ONNX
#    只能用引擎自带的 dumponnx。export_model_pytorch.py 是给 torch checkpoint 的，
#    喂 KataGo 模型文件会报 invalid load key, 'k'（见 Pitfalls §3.18）
./build-win/katago.exe dumponnx \
  -model kata1-b28c512nbt-xxx.bin -out b28_orig.onnx -nn-x-len 19 -nn-y-len 19

# 2) ONNX → f32 dlc
python scripts/conv_wrap.py --input_network b28_orig.onnx --output_path b28_f32.dlc \
  -d InputSpatial 1,22,19,19 -d InputMask 1,1,19,19 -d InputGlobal 1,19,1,1 \
  --out_name OutputPolicy --out_name OutputValue --out_name OutputScoreValue \
  --out_name OutputOwnership --out_name OutputPolicyPass

# 3) 量化（60 校准局面）
#    激活校准必须用 entropy，不能用 min-max：
#    min-max 会让 int8 的 whiteWin 饱和到 0.9999，entropy 回到可用区间（§13）。
qairt-quantizer --input_dlc b28_f32.dlc --output_dlc b28_i8.dlc \
  --input_list <calib.txt> --act_quantizer_calibration entropy \
  --act_quantizer_schema asymmetric --param_quantizer_calibration min-max \
  --param_quantizer_schema asymmetric --apply_algorithms cle \
  --use_per_channel_quantization --target_backend HTP \
  --act_bitwidth 8 --weights_bitwidth 8 --bias_bitwidth 8 --float_bitwidth 32

# 4) 查该模型的实际输出层名（各模型不同，不可照搬 b28，见 Pitfalls §3.19）
snpe-dlc-info -i b28_i8.dlc | grep APP_READ | awk -F'|' '{print $3}'

# 5) 按查到的名字写存根（18 字段：结构 + 层名 + postProcessParams，见 §9.8）
```

- 第 3 步的 `--input_list` 用 `calib/conv-19x19-60/input_list.txt`。
  相对路径按**进程 CWD** 解析，本地跑建议生成绝对路径版本（`Pitfalls §3.20`）。
- 第 4 步必须做：b18 的 pass 层是 `linear_pass`，b28 是 `linear_pass2`，
  写错报 `error_code=204`（`Pitfalls §3.19`）。

### 9.2 一键脚本

```bash
# b18 / b28 通用（全 8-bit）
FULL_ONNX=<dumponnx 导出的 onnx> \
MODEL_NAME=<完整模型名> \
OUT_DIR=<输出目录> \
python scripts/build_full18.py plain
```

脚本会依次做：`conv_wrap.py` → `qairt-quantizer` → 查输出层名 → 写存根。
`BASE_ENC`（混合精度的基准编码）和 `STUB_BASE`（旧版存根骨架）**都不需要**，
存根现在直接从 DLC 自身推导。

需要混合精度时传第二个参数（逗号分隔的子串），并设 `BASE_ENC`：

```bash
BASE_ENC=<encoding.json> python scripts/build_full18.py mix "value_head"
```

### 9.3 可复现性验证

**从官方 `.bin.gz` 开始**（gunzip → `dumponnx` → `build_full18.py`），
与 `go/newfolder/3/` 逐字节对比：

| 模型 | ONNX | f32 dlc | i8 dlc（网络数据） | 存根 |
| --- | --- | --- | --- | --- |
| b18 | ✅ md5 相同 | ✅ 同尺寸 | ✅ 前 26.4 MB 相同 | ✅ **md5 相同** |
| b28 | ✅ md5 相同 | ✅ 同尺寸 | ✅ 前 73.0 MB 相同 | ✅ **md5 相同** |

**DLC 的 md5 不会相同，这是正常的**：DLC 尾部有一段 `dlc.metadata` JSON，
里面存了 `timestamp` 和 `input_list` 的绝对路径，每次跑都不一样。
差异全部落在文件 92%/94% 之后的元数据区，**网络权重和量化编码逐字节一致**。
判断复现是否成功，看「首个差异字节的位置」而不是 md5：
b18 在 26422936/28712536（92.0%），b28 在 73026380/77315744（94.5%），
都在元数据区。

### 9.4 三个容易踩的点

1. **convnet 的 `dumponnx` 不要加 `-skip-scale8`**。
   b18/b28 的官方 `.bin.gz` 是 `scale8Applied=true`，加了会得到不同的图
   （b18 105514063 vs 105548950 字节）。`-skip-scale8` 是 tflite 路线
   （§四）才需要的。
2. **不需要 HTP 离线缓存**。`go/newfolder/3/` 的 b18/b28 都没做过
   `snpe-dlc-graph-prepare`，引擎首次启动现场编译（约 20 秒），之后走缓存。
   脚本里这一步默认跳过，需要时设 `HTP_PREPARE=1`（会把 dlc 撑大近一倍，
   且需要 `hexagon/` skel 目录）。
3. **`input_list` 必须绝对路径**。量化器按进程 CWD 解析相对路径，
   从别的目录调用会报 `Netrun failure while generating activations!`。
   `build_full18.py` 现在会自动转成绝对路径。

### 9.5 已有 ONNX 时的快捷方式

```bash
python scripts/build_b28full16.py plain      # 不带 subs 参数 = 全 8-bit
```

### 9.6 精度指标（单局面 vs float ONNX，HTP）

| 方案 | policy | ownership | value | score | nnEvals/s |
| --- | --- | --- | --- | --- | --- |
| **全 8-bit（定案）** | 0.9848 | −0.0551 | 0.9973 | 0.9885 | 181.3 |

16-bit 各方案的对照表在 `Pitfalls.md` §3.17（结论：ownership 能修到 0.72，
但胜率掉 16%，不划算）。

### 9.7 空盘截断问题

`OutputValue` 的编码上限 3.178 低于空盘实测的 3.240，8-bit 在空盘上会截断
win logit。60 校准局面（含空盘/开局）把范围撑到覆盖空盘，
但输出头范围实测仍不变 —— 因为校准集里的极端值没超过原有范围。
详细分析见 `Pitfalls.md` §3.17 末。

### 9.8 存根格式

完整图用元数据存根（第 5 行**不是** `trunk`）。**18 字段**，每行一个值：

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

| 字段 | 含义 |
| --- | --- |
| 0 | 模型名（与 `.dlc` 同名） |
| 1 | modelVersion（sidecar 用 10008） |
| 2-7 | 通道数：输入 / 全局 / value / score / policy / ownership |
| 8 | 5 个输出**节点**名（不是张量名） |
| 9 | `metaEncoderVersion`（无 InputMeta 写 **0**） |
| 10-17 | `ModelPostProcessParams`：tdScore / scoreMean / scoreStdev / lead / varianceTime / shorttermValueError / shorttermScoreError / outputScaleMultiplier |

**第 9 字段必须写**（无 InputMeta 也要写 `0`）。少写会让第 10 字段起的
postProcess 参数被误读成 `metaEncoderVersion`，引擎报
`model failed to parse varianceTimeMultiplier`。

**第 10-17 字段不能省。** 这些值来自模型文件，导出 ONNX 时写进
`katago.postProcess.*` 元数据。SNPE 后端解析存根时若读不到，就用 ModelDesc 的
默认值（全 1.0），后果是：

* `outputScaleMultiplier` 该是 8（scale8 激活缩放的补偿，`desc.cpp:2886`），
  用 1 会让 policy logits 小 8 倍 → softmax 几乎均匀（峰值 0.007 而非 0.30）
* `noResult` 从 0.0001 涨到 0.12
* score / lead 差 20-40 倍

`scripts/build_full18.py` 会自动从 ONNX 读这些值写进存根；已有存根用
`scripts/stub_add_postprocess.py` 补。

**命名**：`<model-name>.dlc` + `<model-name>.bin.gz` 同名成对，用模型自己的
名字，不要另起短名（`Pitfalls §3.21`）。多变体用子目录区分。

---

## 十、TF3（transformer）走 fp16，不走 int8

TF3 是 transformer 架构（`kata1-tf3-b11c768`，11 block / 768 维），
跟 convnet 的量化路径不同：**int8 精度不够，必须用 fp16**。

原因与实测见 `Pitfalls.md` §3.22。这里只给配方。

### 10.1 完整链路

```bash
# 0) 前置：katago.exe 必须是 RoPE split-half 修复之后的构建
#    （onnxmodelbuilder.cpp, 2026-12-17）。旧 exe 导出的图 fp16 只有 6 nnEvals/s。
cd <repo> && build-win.bat

# 1) 一键构建（解压 → dumponnx → fp16 dlc → 查层名 → 写存根）
python scripts/build_tf3_fp16.py /path/to/kata1-tf3-b11c768-xxx.bin.gz
```

脚本会：

1. 解压 `.bin.gz`（`dumponnx` 不吃 gzip）
2. `katago.exe dumponnx -transformer-nhwc true` 导出 ONNX
3. **数 Gather/Split 验证 RoPE 修复**（b11c768 正确值：Conv 79 / Gather 0 / Split 33；
   b10c512 是 10 层，对应 Conv 73 / Split 30。**Gather 必须为 0**）
4. `snpe-onnx-to-dlc --float_bitwidth 16` 转 fp16 dlc
5. 从 dlc 里查 5 个输出层名（自动去掉中间层 `linear_pass`，只留 `linear_pass2`）
6. 写 8 字段存根

### 10.2 可复现性验证

**从官方 `.bin.gz` 开始**（gunzip → `dumponnx -transformer-nhwc true` →
`build_tf3_fp16.py`），与 `katago-npu-android/build-tf3/` 逐字节对比：

| 模型 | ONNX | Conv/Gather/Split | dlc | 存根 |
| --- | --- | --- | --- | --- |
| b10c512 | 159,105,815 B | 73 / 0 / 30 | 同尺寸，**仅 13 字节不同**（98.47% 处） | ✅ **md5 相同** `ce726d46…` |
| b11c768 | 355,597,311 B | 79 / 0 / 33 | 同尺寸，**仅 18 字节不同**（99.25% 处） | ✅ **md5 相同** `6479901c…` |

dlc 的差异全部落在文件末尾的 `dlc.metadata` JSON（时间戳），
**网络权重与 fp16 编码逐字节一致**。判断复现看「首个差异字节位置」，不看 md5。

存根是 `gzip(mtime=0)` 写的，所以 md5 能完全相同。

### 10.3 存根格式（TF3 专用）

```
kata1-tf3-b11c768-s12652M-d6659M
8            <- modelVersion（必须 < 13）
22           <- numInputChannels
19           <- numInputGlobalChannels
3            <- numValueChannels
6            <- numScoreValueChannels
2            <- numPolicyChannels
1            <- numOwnershipChannels
model.policy_head.conv2p,model.policy_head.linear_pass2,model.value_head.linear_valuehead,model.value_head.linear_miscvaluehead,model.value_head.conv_ownership
```

**两个陷阱**：

1. `modelVersion` 必须 `< 13`。`>= 13` 时引擎会去读 7 个 `postProcessParams`，
   而 9 字段存根只有 4 个通道数，报 `failed to parse varianceTimeMultiplier`。
   写成 `40017` 这类原生版本号的存根在我们的引擎上就是这样失败的。
2. 字段顺序是 `numValue / numScore / numPolicy / numOwnership`。
   部分实现的顺序是 `policy / value / score / ownership`（`2 3 6 1`），
   与本引擎相反，**不可照搬**。

### 10.4 实测（SM8550 / HTP，-v 60 -t 2）

| 版本 | Conv2d | nnEvals/s | policy corr | value |
| --- | --- | --- | --- | --- |
| **fp16（RoPE 修复后，定案）** | **79** | **32.40** | **1.00000** | ✅ 与 float 差 0.01–0.05 |
| int8（新引擎，per-channel） | 79 | 41.37 | 0.9095 | ❌ 错乱 |
| int8（新引擎，per-row） | 79 | 41.52 | 0.9614 | ❌ 错乱 |
| int8（旧引擎） | 13 | 18.99 | — | ❌ 错乱 |
| fp16（RoPE 修复前） | 13 | 6.15 | 1.00000 | ✅ 正确但慢 5 倍 |

**int8 更快（41.37，+28%）但精度不可用**：value 只有 3 个 logit，
0.5 的误差就导致符号反转。11 种挽救方案全试过，见 `Pitfalls.md` §3.22.1。

value 对拍（r2 局面，float32 基准 `[-0.2568, 0.4460, -9.7097]`）：

```
fp16 HTP : [-0.2678, 0.4546, -9.6562]   差 0.01-0.05
int8 HTP : [ 1.1542, -0.9767, -9.9441]  前两个值反转
int8 CPU : [-0.2664, 0.4439, -9.9441]   量化本身正确
```

胜率对拍（r2 局面，300 访）：fp16 HTP `0.7013` vs CPU float `0.7017`，
误差 **0.0004**。

### 10.5 不要做的事

- **不要给 TF3 做 int8** —— 主干 corr 0.698，value 完全错乱（§3.22）
- **不要用旧 `katago.exe`** —— 导出 swap-Gather，fp16 慢 5 倍
- **不要把存根 modelVersion 写成 40017** —— 引擎解析失败
- **不要照抄另一种字段顺序** —— 两者相反

---

## 十一、其他模型：M2 / humanv0 / kata9x9

`go/newfolder/2/` 里除了 b18/b28/tf3，还有三个模型。它们和 b18/b28 同构
（nbt 架构），但各有各的注意点。

### 11.1 M2（b28c512nbt，50 路版）

`M2-b28c512nbt-s40190750-d164645490.bin.gz`，内部名 `Model1-M2-…`（不是
`kata1-` 开头）。28 块 / 512 通道，和 kata1-b28 同构。

**关键：50×50 的 DLC 支持 1–50 全部棋盘**，不是只支持 19–50。

| 层 | 行为 |
| --- | --- |
| DLC 输入 | 固定 `[1,22,50,50]`，内部 reshape 全是 2500 |
| `gtpForceMaxNNSize = true` | `nnXLen = nnYLen = Board::MAX_LEN`（大棋盘引擎 = 50） |
| 小棋盘 | padding 进 50×50，`InputMask` 标实际棋盘 |

实测（SM8550，大棋盘引擎）：

```
Loaded neural net with nnXLen 50 nnYLen 50
= AZ50    (50×50)
= N12     (13×13)
= A5      (9×9)
```

构建：

```bash
# 1) 必须用大棋盘版 exe 导出（build-win 是 19 路上限）
./build-onnx-big/katago.exe dumponnx -model m2.bin -out m2_50.onnx \
    -nn-x-len 50 -nn-y-len 50

# 2) 校准数据要 50×50：把 19×19 的 padding 到 50×50（居中，offset 15）
#    见下面 11.4

# 3) 构建 DLC
BOARD=50 CALIB_IL=<50x50 的 input_list> \
FULL_ONNX=m2_50.onnx OUT_DIR=out MODEL_NAME=M2-b28c512nbt-s40190750-d164645490 \
    python scripts/build_full18.py plain
```

`build_full18.py` 的 `BOARD` 环境变量控制输入尺寸（默认 19）。

**部署注意**：50×50 的图需要**大棋盘引擎**（`libkatago_large_boards.so`），
标准版引擎的 `Board::MAX_LEN = 19` 会拒绝。

### 11.2 humanv0（b18c384nbt-humanv0，人谱权重）

`b18c384nbt-humanv0.bin.gz`，version 15 + `metaEncoderVersion = 1`。

**这是唯一带 `InputMeta` 的模型**：ONNX 多一个 `InputMeta [1,192,1,1]`，
经 `model.sgf_metadata_encoder` 三层 Conv+Softplus+Tanh 后加到
`trunk/initmetabias`。

#### 必须配 humanSLProfile

`NNEvaluator::fillRowBufs`（`nneval.cpp:545`）：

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

`SGFMetadata::getProfile()`（`sgfmetadata.cpp:265`）支持的档位：

| 格式 | 范围 | 含义 |
| --- | --- | --- |
| `proyear_YYYY` | 1800 – 2023 | 历史/现代职业 |
| `rank_Xd` / `rank_Xk` | 9d – 20k | 段位/级位 |
| `preaz_Xd` | 9d – 20k | AlphaGo 之前 |
| `rank_5d_3k` | 任意两档 | 黑白不同档 |

```ini
# gtp.cfg
humanSLProfile = proyear_2020
```

不配的话 `fillRowBufs` 直接 `fatalError`，模型加载失败。

#### 引擎侧

SNPE 后端原来不认 `InputMeta`，会走到
`does not match a KataGo export input` 直接失败。现在（`snpebackend.cpp`）：

- Stage 1 从 `inputBufs[row]->rowMetaBuf` 拷 meta（NNEvaluator 已按 profile 算好）
- 输入绑定按名字匹配 `"Meta"`，通道数从 DLC 自己的 dims 读

```cpp
auto& meta = computeHandle->metaBuf;
meta.clear();
if (in->hasRowMeta && !in->rowMetaBuf.empty()) {
    meta.assign(in->rowMetaBuf.begin(), in->rowMetaBuf.end());
}
```

#### 构建

```bash
# humanv0 有 InputMeta，校准数据要 4 列（mask spatial global meta）
# meta 列必须是真实分布，不能是全 0 —— 见 §11.4
python scripts/make_calib_meta.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta
FULL_ONNX=hv0.onnx CALIB_IL=calib/conv-19x19-60-meta/input_list.txt \
OUT_DIR=out MODEL_NAME=b18c384nbt-humanv0 \
    python scripts/build_full18.py plain
```

`build_full18.py` 会自动检测 ONNX 里的 `InputMeta` 并读出通道数（不写死 192），
并据此把第 10 字段 `metaEncoderVersion=1` 写进存根。

**不要折掉 meta 编码器** —— 折掉就等于废掉元数据条件化，模型退化成普通 b18。

### 11.3 kata9x9（9 路小棋盘）

`kata9x9-b18c384nbt-20231025.bin.gz`，version 12，18 块 / 384 通道。

**按 19×19 构建**，不要按 9×9。

原因：DLC 输入形状固定，一个 DLC 只对应一个尺寸。按 19×19 构建 + 
`gtpForceMaxNNSize`，9/13/17/19 路共用一个图（padding 进 19×19）。

按 9×9 构建反而只能用于 9×9。

```bash
./build-win/katago.exe dumponnx -model k9.bin -out k9_19.onnx \
    -nn-x-len 19 -nn-y-len 19
FULL_ONNX=k9_19.onnx OUT_DIR=out MODEL_NAME=kata9x9-b18c384nbt-s6603587840-d252232394 \
    python scripts/build_full18.py plain
```

### 11.4 校准数据

`calib/conv-19x19-60/` 只有 19×19 的三列（`mask spatial global`）。
两个脚本按需生成：

**50×50（M2 等）**：

```bash
python scripts/make_calib_board.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-50x50-62 --board 50
```

把 19×19 的 spatial/mask padding 到 50×50（**居中**，offset `(50-19)//2 = 15`，
和引擎的 `NNPos::getLoc` 一致），global 原样复制。

> **重要限制**：这套 padding 数据只等价于「小棋盘下到 50 路 DLC 里」的推理
> （mask 只有 361 个 1，其余 2122 格全 0）。**真实 50 路对局完全不同** ——
> mask 是 2500 个 1、每个位置都可能落子，激活分布差一个量级。
> 用它量化出的 M2 tap 模型实测 `whiteWin` 偏 0.40、`whiteLead` 偏 +18 目（见 §11.5）。
> 真要跑 50 路，必须用真实 50 路局面校准。

**4 列（humanv0 等带 InputMeta 的模型）**：

```bash
python scripts/make_calib_meta.py \
    --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta --channels 192
```

加一列 `meta_NNNN.raw`（`[192]` float32）。**这一列不能是全 0。**

`InputMeta` 是人谱先验的唯一入口：引擎按 `humanSLProfile` 把段位、时间控制、
日期、来源编码成这 192 维，再经 `model.sgf_metadata_encoder` 加到
`trunk/initmetabias`。全 0 校准会让量化器把这条支路的激活范围压成退化值：

| 校准数据 | `InputMeta` 编码范围 | scale | 后果 |
| --- | --- | --- | --- |
| 全 0（旧） | [0, 0.0001] | 3.92e-7 | 推理时真实值 {0,1} 全部顶格截断，meta 支路输出常数 |
| 真实分布（新） | [-0.996, 1.004] | 7.84e-3 | 覆盖 {0,1} 与 ±1 的 cos/sin |

现象是**段位完全不起作用**：`kata-set-param humanSLProfile rank_9d` 与
`rank_15k` 的 `kata-raw-human-nn` 输出逐点相同（实测 top-5 仅因噪声重排）。

`make_calib_meta.py` 按 `SGFMetadata::fillMetadataRow`（`sgfmetadata.cpp:135`）
逐字段复刻，默认用 23 个档位铺满 9d–20k、`preaz_*` 与 `proyear_*`，
黑白各半覆盖"行棋方/对手"两种编码。

字段布局与引擎逐位对齐，任何一处偏移都会让整条 meta 支路读到错位数据：

| 通道 | 含义 |
| --- | --- |
| 0 / 1 | 行棋方 / 对手是人类 |
| 2 / 3 | 行棋方 / 对手无段位 |
| 4 / 5 | 行棋方 / 对手段位未知 |
| 6..39 / 40..73 | 行棋方 / 对手段位前缀 one-hot（长度 = inverse rank） |
| 74 | 对局无段位（0.5 = 未知） |
| 75..81 | 时间控制 one-hot（unknown/none/absolute/simple/byoyomi/canadian/fischer） |
| 82..85 | 时间常数（0.4·log(main+60)−6.5 等四项） |
| 86 | 0.5·log(boardArea/361) |
| 87..150 | 日期的 cos/sin（32 个频率） |
| 151..166 | 来源 one-hot（16 类） |
| 167..191 | 恒为 0 |

脚本已按此表与引擎源码逐字段核对；若日后引擎侧改动 `fillMetadataRow`，
这张表与脚本需同步更新。

**两个都要（50×50 + meta）**：先 padding 再补 meta，或者反过来，
`input_list.txt` 的列顺序始终是 `mask spatial global [meta]`。

`input_list.txt` 的列顺序**不能换** —— 量化器按列顺序绑输入。

### 11.5 50 路（M2）必须用真实 50 路局面校准

**结论先行**：把 19×19 数据 padding 到 50×50 得到的校准集，只能反映「小棋盘 downcast 到
50 路」的分布。真实 50 路对局里 `InputMask` 是 2500 个 1、每个位置都可能落子，激活分布
完全不同 —— 用它量化，M2 的 tap 模型 `whiteWin` 会偏 0.4 以上。

**采集方法**（在真机上，用**原版模型**跑，`KATAGO_DUMP_INPUTS` 会把**实际喂给 DLC 的字节**
逐行落盘，正是量化器需要的）。全程两个脚本：

```bash
# 1) 生成采集脚本。无 50 路棋谱时用 --random（随机落子，够做量程统计）
python scripts/make_calib_gtp.py --random 60 --board 50 --out cal50.gtp
#    有棋谱时：--sgf-dir ./sgfs50 --board 50 --every 12

# 2) 推到设备
adb push cal50.gtp /data/local/tmp/
adb push scripts/collect_calib.sh /data/local/tmp/

# 3) 真机上跑（必须 root）。NN_MAX=1 打开 gtpForceMaxNNSize ——
#    50 路 DLC 不开会报 "InputMask expects 2500 elements, engine has 361"
adb shell su -c 'KATAGO_APP=/data/data/com.wenqiugo.app/files/app \
    MODEL_DIR=/data/local/tmp/mm2 \
    MODEL_NAME=M2-b28c512nbt-s40190750-d164645490 NN_MAX=1 \
    sh /data/local/tmp/collect_calib.sh \
    /data/local/tmp/libkatago_large_boards.so /data/local/tmp/cal50.gtp \
    /data/local/tmp/dump'

# 4) 拉回来
adb pull /data/local/tmp/dump/ calib/tap-50x50-m2/
```

每个 eval 落一行，得到 `spatial_NNNN.raw`（55000 = 22×50×50）、`mask_NNNN.raw`（2500）、
`global_NNNN.raw`（19）；tap 分支还会多写一列 `gembed_NNNN.raw`（见下）。

> **`dumpCounter` 有上限**：单次运行采到的局面数有限（19 路约 14 组）。
> 想凑 60 组就换 `--seed` 多跑几轮，把各轮 dump 目录按 `0000..` 顺序重编号后合并。

**tap 模式的 `ginputresult` 列**是 `W @ global`（cTrunk 维），不是 19 维 global。
用 tap 引擎跑时 dump 会自动多写 `gembed_NNNN.raw`；如果只有 `global_*.raw`，用脚本补：

```bash
python scripts/make_gembed_calib.py \
    --onnx m2_50_ns8.onnx --cal-dir calib/tap-50x50-m2 --out calib/tap-50x50-m2
```

`input_list_c.txt` 的列顺序按 DLC 输入名排序，即 `mask spatial gembed`。
仓库里的 `calib/tap-50x50-m2/` 就是这套流程的产物（61 组）。

**补齐存根**（`POST_PROCESS` 尾部标记，见 Pitfalls 3.35）：

```bash
python scripts/stub_add_postprocess.py --tap --stub go/newfolder/3/M2-....bin.gz
```

**实测对比**（M2，50 路，`boardsize 50` 星位局面）：

| 校准集 | whiteWin | whiteLead | scoreSelfplay | policyPass |
| --- | --- | --- | --- | --- |
| 19×19 padding（62 组） | 0.179 | +9.30 | +75.6 | 0.000716 |
| 真实 50 路（14 组） | 0.393 | −1.23 | −4.26 | 0.000005 |
| 真实 50 路（61 组） | **0.478** | **−2.86** | −5.08 | 0.000005 |
| 原版 16-bit 完整图（参考） | 0.575 | −8.74 | −3.32 | 0.000459 |

三个 tap 与 ORT 浮点的相关性也同步恢复（`KATAGO_HEAD_DBG` dump 头中间量后对比）：

| tap | padding 校准 | 真实 50 路（61 组） |
| --- | --- | --- |
| conv1p | 0.441 | **0.982** |
| biasg | 0.657 | **0.960** |
| conv1（value） | 0.905 | **0.981** |

另需注意：`raw` 缓冲区的偏移曾按 19×19 硬编码，50 路会越界踩坏堆（Pitfalls 3.34）；
修复前同一个模型能出结果但进程必然 abort。

### 11.6 三个模型的产物

| 模型 | dlc | 存根 | 输入 |
| --- | --- | --- | --- |
| `M2-b28c512nbt-s40190750-d164645490` | 152,471,576 | 836,206 | 3（50×50，tap-split） |
| `b18c384nbt-humanv0` | 56,535,752 | 473,799 | 4（含 InputMeta） |
| `kata9x9-b18c384nbt-s6603587840-d252232394` | 55,684,424 | 338,606 | 3（19×19） |

### 11.7 引擎选择

| 棋盘 | 用哪个引擎 |
| --- | --- |
| ≤19 路 | `libkatago.so`（标准，`Board::MAX_LEN = 19`） |
| 20–50 路 | `libkatago_large_boards.so`（大棋盘，`Board::MAX_LEN = 50`） |

每个 release 提供 4 个文件（2 个 stripped 生产版 + 2 个调试版）：

| 文件 | 大小 | 用途 |
| --- | --- | --- |
| `libkatago.so` | 8,523,400 | 标准棋盘（HYBRID：Eigen + LiteRT + SNPE），stripped |
| `libkatago_large_boards.so` | 8,513,848 | 20–50 路（HYBRID），stripped |
| `katago` | 98,979,792 | 标准棋盘，**调试版**（保留符号，崩溃回溯用） |
| `katago_large_boards` | 94,495,328 | 20–50 路，**调试版** |

HYBRID 已包含 Eigen 后端，CPU 回退不需要单独构建。

M2 的 50×50 DLC 配 `libkatago_large_boards.so` 使用，实测 50/13/9 路全部正常。

**从哪下载**：引擎随每个有版本号的 release 发布，例如
[`0.3.0`](https://github.com/Fly143/katago-npu-android/releases/tag/0.3.0)。
运行库 `runtime.7z`（SNPE/QNN + Hexagon skel）也在同一批 release 里。

跑 50 路除了大棋盘引擎，还需要 `gtpForceMaxNNSize = true`（否则引擎按 `nnXLen = 19` 喂，
报 `SNPE input 'InputMask' expects 2500 elements, engine has 361`）。

---

## 十二、量化模型的三个适用边界

固定形状 + 定范围量化必然会带来一些「这条模型只在这个范围里有效」的限制。

### 12.1 小棋盘：不是量化的锅，缺一个配置项

`.dlc` / `.tflite` 是**固定 19×19 的图**（输入 `[1,22,19,19]`，内部 reshape 全是
361）。而 GTP 默认 `nnXLen = boardXSize`，所以 `boardsize 13` 时引擎按 13×13=169
准备输入，撞上图要求的 361：

```
Neural net: SNPE input 'InputMask' expects 361 elements, engine has 169
```

**修法是上游自带的 config 项**：

```ini
gtpForceMaxNNSize = true    # nnXLen/nnYLen 固定为 Board::MAX_LEN，小棋盘 padding 到 19×19
```

实测：加上后 13×13 正常落子；`requireExactNNLen` 同时被置 false。
KataGo 用 spatial 的 mask（棋盘外的点置 0）表达棋盘大小，全局特征里**没有**
棋盘尺寸字段，所以 19×19 的图服务小棋盘是设计内行为。

### 12.2 超大棋盘：当前构建是编译期上限 19

`cpp/game/board.h` 的 `COMPILE_MAX_BOARD_LEN` 默认 19，`Board::MAX_LEN` 取它，
`NNPos::MAX_BOARD_LEN` 和 `MAX_NN_POLICY_SIZE`（= 面积+1）都从它派生——**全部是
编译期常量，运行时改不了**。

```
? unacceptable size (Board::MAX_LEN is 19, consider increasing and recompiling)
```

上游为此提供了两个档（`cpp/CMakeLists.txt`）：

| 选项 | 上限 | 备注 |
| --- | --- | --- |
| 默认 | 19 | — |
| `-DUSE_BIGGER_BOARDS_EXPENSIVE=1` | **50** | 19 路也一起变慢、内存变大 |
| `-DCOMPILE_MAX_BOARD_LEN=N` | N | 手写值 |

**所以「支持 50 路」的代价是 19 路也一起变慢、内存变大。** 实践上应该**编译两份引擎**
（19 路标准版 + 50 路大棋盘版），按场景选。

而且引擎支持 ≠ 能用：大棋盘还需要**对应尺寸的加速图**（19×19 的固定 dlc 装不下
25×25 的 buffer），以及**针对大棋盘训练的模型**。

**棋盘尺寸实测矩阵**（固定 19×19 int8 图 + `20b`）：

| boardsize | 无 `gtpForceMaxNNSize` | 加该配置 |
| --- | --- | --- |
| 9 | ✗ `expects 361, engine has 81` | ✓ 正常落子 |
| 13 | ✗ `expects 361, engine has 169` | ✓ |
| 17 | ✗ `expects 361, engine has 289` | ✓ |
| 19 | ✓ | ✓ |
| **20 / 21** | ✗ `unacceptable size (MAX_LEN is 19)` | ✗ 同样拒绝（编译期）|

即：**任意 ≤19×19 共用一个模型**（padding 进 19×19），>19 才需要重编引擎+重导图。

### 12.3 komi：tap-split 方案下不单独量化

komi 是归一化输入：`rowGlobal[5] = selfKomi/20`（`fillRowV7`，version 40017 起用
/20；V3-V6 用 /15），`selfKomi` 先 clamp 到 `±(棋盘面积+1)`。

**关键区别在输入契约**：

| 方案 | 图输入 | komi 的量化路径 |
| --- | --- | --- |
| 旧（完整图） | `InputGlobal[19]` | 直接量化 → InputGlobal 区间 = komi 可用范围 |
| **新（tap-split）** | `ginputresult[384]` | 经 `ginputw` 融合进 384 维 → 与 global 其他通道一起量化 |

tap-split **没有 `InputGlobal` 输入**，所以旧方案那套「InputGlobal 区间 = komi 范围」
和 `--global-fill` 修法都不适用。

实测（当前部署的 `ginputresult` 区间 `[-1.4628, 1.4514]`，10 个真实对局 × 4 个 komi）：

| komi | gIR 范围 | 截断分量 | 截断率 | meanCorr | L1(TV) |
| --- | --- | --- | --- | --- | --- |
| 0.5 | `[-0.35, 0.56]` | 0 | 0% | 0.9621 | 0.1429 |
| 6.5 | `[-1.27, 1.18]` | 0 | 0% | **0.9713** | **0.1219** |
| **7.5** | `[-1.46, 1.36]` | **0** | **0%** | 0.9663 | 0.1276 |
| 8.0 | `[-1.55, 1.46]` | 2/384 | 0.5% | — | — |
| 20.5 | `[-3.91, 3.76]` | 7/384 | 1.8% | 0.9610 | 0.2216 |
| 50.0 | `[-9.60, 9.14]` | 10/384 | 2.6% | — | — |

**komi ≤ 7.5 零截断**；8 以上开始截断，但增长很慢（komi 50 时只有 2.6%），
因为 `W[:,5]` 的分布高度集中——只有少数分量的 `|W[:,5]|` 大（最大 3.83、中位数 0.04），
极端 komi 只影响这几个分量。

精度影响：komi 20.5 的 meanCorr 0.9610 vs 7.5 的 0.9663，差 0.005，与 1.8% 的
截断率匹配。**不需要任何校准侧的补偿**。

**komi 的实际分辨率**（投影反推 `k' = (w·(x_q − W·g_other))/(w·w) × 20`）：

| 输入 komi | 量化后等效 | 误差 |
| --- | --- | --- |
| 7.5 | 7.4938 | 0.006 目 |
| 7.0 | 6.9928 | 0.007 目 |
| 6.5 | 6.4997 | 0.0003 目 |

量化台阶 0.011428，最敏感分量 `|W[:,5]| = 3.83` → **1 个台阶 = 0.0596 目**。
komi 分辨率约 0.06 目，比输入侧的 0.5 目（半整数约束）小一个数量级。

**顺带说明 spatial 侧**：InputSpatial/InputMask 的量化区间是 `0..1`（特征本身
就归一到这个范围），不受棋盘大小或 komi 影响；小棋盘的差异只体现在 mask 的 0
更多，仍在区间内。

---

## 十三、已验证无收益的方向（不要重试）

| 方向 | 结果 |
| --- | --- |
| CLE 开/关 | **逐字节相同**（0.9755），对该图无作用 |
| 对称激活 schema | 量化器直接失败 |
| 逐通道 tap 编码 | 量化器报 `Invalid bitwidth: 0`，覆盖格式不支持 |
| bias_bitwidth 32 | 更差（0.8966） |
| weights_bitwidth 16 | HTP 对 `conv_spatial` 报 3110；避开后仍更差（0.9849） |
| act 校准 mse / percentile | 更差（0.8729 / 0.8152） |
| act 校准 sqnr / entropy | 更差（0.9462 / 0.9388） |
| tap 输出 16-bit | 与 gpsum16 逐位相同，无可测影响 |
| 单个 trunk block 16-bit | block 11 只 +0.09 点（0.9764） |
| 扩大标定集（660 / 1761 局面） | 更差（0.9547 / 0.9414），min-max 下量程被拉宽 |
| 图内 mish（post-mish tap） | SNPE 把输出名解析成该层的**输入**，无法取到激活后的张量 |
| 删掉 gpsum 的 ×361 / ÷361 | 图改写数值等价（max\|diff\| 7.6e-6），但量化后反而更差（0.9518 → 0.9216） |
| 主干单输出 + 引擎 CPU 算头 | 本地验证 +0.022，但设备端三种切点全部低于整图（0.887 / 0.877 / 0.836 vs 0.910） |
| b60 的 gpsum 归一化 | gpsum 步长从 26.4 降到 1.42（18 倍），但精度反而从 0.8835 降到 0.8771 |
| b60 的 DLC 路径 | b60 是旧架构（Relu 版），走 tflite，不做 DLC |

---

## 十四、部署

```sh
adb push <name>.tflite  /data/data/<pkg>/files/app/
adb push <name>.bin.gz  /data/data/<pkg>/files/app/
adb shell su 0 chown <uid>:<uid> /data/data/<pkg>/files/app/<name>.*
```

`-model` 指向 `.bin.gz`，引擎自动找同名的 `.tflite` 或 `.dlc`。

### 14.1 已知限制

- **只对 19×19 满盘有效**（mask_sum 折成了常量 361）
- b40/b60 精度（0.9144/0.8835）低于 b20，大模型 int8 量化损失更大；
  如需更高精度可用 float16（精度无损但速度慢约 30%）
- **激活 16-bit 在 HTP 上能跑**，但慢约 3 倍（`act16` 132.7 vs int8 420.6）；
  定案用 `gpsum16`（只升 10 个 gpsum 张量，速度不变）
- **权重 16-bit 不行**（HTP 对 `conv_spatial` 报 3110）
- **b60 是旧架构（Relu 版）** —— 走 tflite 路径，不做 DLC
