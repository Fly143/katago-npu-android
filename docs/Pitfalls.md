# 踩坑与经验记录

> 本文从原 README 拆出，记录部署陷阱、测试口径误区、性能定位方法，
> 以及 fp16 速度攻关的变量排除全过程。

### 部署陷阱：App 重装会同时打断三件事（发版必看）

App 重新安装后引擎突然不能用 SNPE/QNN，排查下来是**三个独立问题叠在一起**，
而且前两个的报错都指向"skel 加载失败"，很容易误判：

| 变化 | 症状 | 修法 |
| --- | --- | --- |
| UID 从 `u0_a389` 变成 `u0_a390` | 我们推到 `files/` 下的文件属主不对，App 读不到 | 脚本里**动态取** `stat -c %u:%g <appdir>`，不要硬编码 UID |
| `files/app/hexagon/` 只剩 QNN 的 skel | `libSnpeHtpV73Skel.so` 不见了（原版 App 走 QNN，不带 SNPE skel）| 补 SNPE skel；QNN 路径不受影响 |
| `gtp.cfg` 被重置 | `gtpForceMaxNNSize` 丢失，小棋盘又崩 | 重装后重新写入 |

**最隐蔽的一个**：`ADSP_LIBRARY_PATH` 在 HYBRID 构建里会被**重置**。
实测日志顺序（同一个进程）：

```
line 2  HYBRID: ADSP_LIBRARY_PATH = /data/data/<pkg>/files/app/hexagon  (我们设的)
line 5  SNPE: incoming ADSP_LIBRARY_PATH = ;/system/lib/rfsa/adsp;...    (两行后就被改回去了)
```

原因是 LiteRT/QNN 的 `globalInitialize()` 在 dlopen 时会触发 **FastRPC 的一次性
初始化**，它读完 `ADSP_LIBRARY_PATH` 就把变量**重写成平台默认值**；之后 SNPE 后端
再设已经太晚，DSP 永远找不到 skel（`loadRemoteSymbols failed with err 4000`）。
对比实验证明与 skel 本身无关：**同一个 skel（md5 相同）用 `snpe-net-run` 能正常加载**。

现在的处理（`hybridbackend.cpp`）：
- `resolveHexagonDir()` 优先**从自身库路径推导** App 的 hexagon 目录
  （`/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so` → `/data/data/<pkg>/files/app/hexagon`），
  不再信任被改写过的继承值；
- 一个 `__attribute__((constructor))` 在 **main 之前**设置一次（FastRPC 可能在
  任何显式初始化之前就碰 DSP）；
- `globalInitialize()` 里在 LiteRT 之后、SNPE 之前**再恢复一次**。

**另有两条环境事实值得记住**：
- **运行引擎的 UID 会影响 DSP 访问**：同一份配置用 root 跑报 568 条 skel 错误，
  换成 App 自己的 UID 跑降到 2 条。测试必须用 App 的 UID 才有意义。
- **`files/` 下新建目录的 SELinux label 会缺 App 的 MLS categories**
  （App 自己的是 `app_data_file:s0:c134,c257,c512,c768`，新建的是 `s0`），
  `restorecon` 也补不回来——这类文件应当由 App 自己创建，或用
  `chcon` 复制 App 的完整上下文。

**对发版的结论**：引擎必须**自包含**或**完全由 App 提供环境**，不能依赖
"用户设备上恰好存在某个 skel"。具体是两条路：
1. **发布包自带运行库**（SNPE 全套约 125MB：`libSNPE.so` + `libSnpeHtpPrepare.so` +
   stub + skel，模型包解压到 App 私有目录时由 App 创建，label 自动正确）；
2. **主推 tflite/QNN 路径**——App 本来就自带完整 QNN 栈且日常在用，
   零额外依赖，而且 20b 上 QNN 本来就比 SNPE 快（1098 vs 944 nnEval/s）。

**发版前必须做的验收**：在一台**干净安装**的设备上跑完整回归（重装 → 部署 →
实际对局），因为在开发机上"看起来好的"环境往往已经被手工改过。

### 最耗时的一个假象：`su <uid>` 测试 ≠ App 真实环境

排查"为什么 dlc 加载不了"时，`su <AppUid>` 起的引擎报了几千条
`library "libcdsprpc.so" not found ... in namespace (default)` + skel err4000，
据此追了 FastRPC、ADSP_LIBRARY_PATH、SELinux label 一整轮。**这些失败是测试
方法本身造成的**：

- `libcdsprpc.so`（FastRPC 客户端）**本来就在** `/vendor/etc/public.libraries.txt`
  里，真实 App 的 linker namespace 可以按名访问它。证据是时间线：用户在 `00:52`
  报告"App 跑 20b tflite 正常"，而我们把 `libcdsprpc.so` 复制进 App lib 目录是
  `01:09` 的事——**那之前 App lib 里没有这个库，App 照样跑通了 QNN/DSP**。
- `su <uid>` 派生的进程用的不是 App 的 classloader namespace：按名搜不到 vendor
  公开库，绝对路径 `/vendor/lib64/...` 也会被拒。同样的二进制、同样的模型，
  `su` 起来满屏报错，App 里跑得好好的。
- 由此，之前那条 `t12`（`SNPE inference execution failed`，00:41）也是 `su`
  测试的产物，不能当作"App 会失败"的证据；`00:48:59` 那次"一直初始化"更可能是
  **11b 首次 HTP 编译慢**（86MB transformer，1–2 分钟），不是崩溃。

**给引擎加的自愈**（`snpebackend.h: snpeEnsureFastrpcLoaded()`）：启动时先按名
`dlopen("libcdsprpc.so")`，失败再试 `/data/data/<pkg>/files/lib/`（release 包可把
库解压到这里）和 `/vendor/lib64/` 绝对路径，都不行才打 WARNING；幂等，且在第一次
QNN/SNPE 初始化之前跑。注意 **Android 不允许从 App 私有数据目录 dlopen**——实测
`files/lib` 下即使 owner 和 SELinux label 全对也加载失败，所以这条只是兜底，
真正的保证是真实 App namespace 对公开库的访问。

**测试规程**（避免再浪费时间）：
- 验证"App 会不会坏"必须**在 App 里操作**，`su <uid>` 只能验证引擎自身逻辑；
- 首次加载要给 HTP 编译留1–2 分钟，别把"编译中"当成"卡死"；
- App lib 目录（`/data/app/...`）root 可写但**重装即丢**——凡放这里的文件都要
  假设它会消失。

### 性能：已反超 BadukAI 原版（同机同模型同场景）

同机对照（小米 13 Pro / SM8550 / **20b 权重**，双方都是 App 内置的那份 `20b.tflite`）。
**CPU 频率已锁死**（`performance` governor，min=max，温度 27°C 无降频），
口径为**空盘、8 线程、每手思考 8 秒、连续 10 手**（GTP `time_settings 0 10 1`）：

| | BadukAI 原版 | 我们 |
| --- | --- | --- |
| 空盘首手 | 1670 v/s | **2018 v/s（1.21×）** |
| 10 手平均 | 1670 v/s | **3112 v/s（1.86×）** |
| NN evals/s | — | 1066 |

原始数据（`Root visits` / `Time taken`，来自 `logSearchInfo`）：

```
手  时间(s)  visits  NN rows   v/s
 1   8.007   16157     8577   2018   ← 空盘首手，与原版同场景
 2   8.008   16169     8540   2019
 3   8.007   13315     8576   1663
 4   8.008   17070     8578   2132
 5   8.007   23508     8568   2936
 6   8.007   24430     8572   3051
 7   8.007   28788     8475   3595
 8   8.006   39324     8520   4912
 9   8.008   45978     8465   5742
10   8.008   24435     8501   3051
合计 80.072  249174    85372
```

**自研量化 b20 全 int8 实测（K90 Pro Max / 骁龙 8 Elite Gen 5 / HTP v81 / App 内）**：
用本仓库管线转出的 `b20c256x2` 全 int8（22.7MB，int8 权重+激活、float32 IO）在 App 里
10 秒分析约 **25000 visits → ≈2500 v/s**（空盘，单 NN 线程，QNN delegate 缓存已生效）。
首启会编译一次 HTP 图（`cache_dir` 默认开，落在模型目录上一级），之后 RESTORE 秒开。

> 注意：上面 SM8550 那组数（2018/3112 v/s）来自**另一台设备**（小米 13 Pro / 骁龙 8 Gen 2 /
> v73）配 App 内置 20b；本组 2500 v/s 是 K90 Pro Max + 自研 int8，**两台机器、两代 HTP、
> 两种模型格式，不能直接横比**。可比的是同一台 K90 上：早先的 dynamic-range 版（fp32 激活）
> 数值错误无法用，全 int8 版既正确又达到 ~2500 v/s——**在 v81 上全 int8 是唯一可行形态**。

**怎么读这些数**：

- **`v/s` 含缓存复用**，同一手的 `visits ÷ NN rows` 从 1.88 涨到 5.43（局面越不对称、
  重复子树越少，比值越高）。所以 v/s 的波动（1663 → 5742）**不是速度变了**，是缓存命中率变了。
  同模型同搜索算法下原版的缓存行为一致，**v/s 对比才是公平的**。
- **`NN evals/s` 才是硬件指标**：十手全部稳定在 1066（每手 8465~8578 行 ÷ 8s），
  正好顶着 `runMutex` 锁内 `input 0.01 + invoke 0.88 + read 0.02 = 0.91ms` → 1099/s 的天花板。
  说明 8 个 NN 线程已把 NPU 打满。

**为了让原版的 1670 可比，注意它测的也是 v/s**（不是 nnEval/s）。早期 README 里
"1637 evals/s" 与 "544 evals/s" 的对照把两个不同口径混在一起了，已作废。


---

## 量化相关踩坑（2026-12-19）

这一组是 tap-split int8 量化（`scripts/rewrite_mask_fold.py` + `scripts/build_t8pc.py`）
从头到尾踩过的坑，按"会不会让人白干一天"排序。

### 1. 删掉 mask 乘 = 精度直接崩到 0.81（最贵的一个坑）

v3 为了提速，把图里 114 个 `Mul(x, InputMask)` 全删了，想着"mask 恒为 1，乘了也白乘"。
结果 60 局面 meanCorr 从 **0.9746 掉到 0.8105**。

根因：`Mul` 的输出张量在量化图里是**独立编码的物化边界**。删掉它之后 SNPE 会把
`Identity` 消掉、mish 张量失去自己的 int8 编码、被 HTP 融进相邻算子，
激活量程重新标定 —— 精度就崩了。**它不是冗余计算，是量化边界。**

正确做法不是删，而是把 broadcast 换成逐张量常量：

```python
# Mul(x, InputMask) -> Mul(x, const 1.0)
# 保留量化边界，去掉 [1,1,19,19] broadcast
if n.op_type == "Mul" and (n.input[0] == "InputMask" or n.input[1] == "InputMask"):
    other = n.input[1] if n.input[0] == "InputMask" else n.input[0]
    new_nodes.append(helper.make_node("Mul", [other, "fold/one_c"], n.output,
                                      name=n.name + "/cmul"))
```

三种写法实测（同一验证集）：

| 写法 | meanCorr | nnEval/s |
| --- | --- | --- |
| v3 删掉 mask 乘 | 0.8105 | 455.3 |
| v4 保留 broadcast mask 乘 | 0.9755 | 361.6 |
| **v6 换成 `Mul(x, const 1.0)`** | **0.9755** | **420.6** |

v6 精度与 v4 **逐字节相同**，速度 +16%。注意 `InputMask` **不能**从图输入删掉 ——
还有 10 个 `Add(x, InputMask)`（gpmaskshift）在引用它。

### 2. `SetOutputLayers` 接受算子名，不接受张量名

SNPE 的 `SetOutputLayers` 传张量名（如 `conv1p`）不会报错，而是**静默返回该张量的输入**，
于是你读到的是 mish 之前的值，精度凭空掉几个点。必须传**算子名**。

同理，KataGo 的原始名（`model.policy_head.conv1p`）在官方 release dlc 里不存在，
要用 `PartitionedCall/OutputOp*` 这类图内名。

### 3. DLC 输入顺序按"图内首次使用"排序，不是 ONNX 顺序

`snpe-onnx-to-dlc` 重排了输入。`--input_list` 的列序必须按 DLC 实际顺序写，
否则数据喂错通道、精度莫名掉。用 `snpe-dlc-info` 打印实际顺序再对齐。

### 4. 保留的输入必须显式声明形状

折叠脚本里如果保留某个输入却不给形状，转换器会按默认形状推断，
导致后面 `Add(x, InputMask)` 广播错位。保留几个输入，就显式声明几个。

### 5. DLC 缓存与 HTP 固件版本绑定

设备重启后**所有**模型突然报 error 3110，包括之前跑得好的。
原因是 `<dlc>.cache` 是上一次固件编译的产物。修法：

```bash
rm -f <model>.dlc.cache
```

### 6. HTP skel 路径重启后会失效

重启后 app 自带的 hexagon skel 与固件不匹配，`ADSP_LIBRARY_PATH` 必须补系统路径：

```
ADSP_LIBRARY_PATH = nativeLib ; HOME/hexagon ; /system/lib/rfsa/adsp ; /system/vendor/lib/rfsa/adsp ; /dsp
```

### 7. 这些量化方向实测无收益，不要重试

| 方向 | 结果 |
| --- | --- |
| CLE 开/关 | 逐字节相同，对该图无作用 |
| 对称激活 schema | 量化器直接失败 |
| 逐通道 tap 编码 | 量化器报 `Invalid bitwidth: 0` |
| bias_bitwidth 32 | 更差（0.8966） |
| weights_bitwidth 16 | HTP 报 3110；避开后仍更差（0.9849） |
| act 校准 mse / percentile | 更差（0.8729 / 0.8152） |
| 扩大标定集（660 / 1761 局面） | 更差（0.9547 / 0.9414） |
| post-mish tap | SNPE 把输出名解析成该层输入，取不到激活后张量 |

### 8. 精度损失的分解

| 阶段 | meanCorr |
| --- | --- |
| ORT float32（基准） | 1.0000 |
| 官方 app b18 f16 | 0.9972 |
| 本仓库 int8 v6 | 0.9755 |

即：int8 相对 float 的损失约 2.5 个点，其中 f16→int8 占 2.2 个点。
靠混合精度（前 12 块 16-bit）可以把 0.9755 拉到 0.9927，代价是速度从 420 降到 168。


## 待办（2026-11-28 记录，按用户指令）

   **fp16 速度攻关的变量排除记录（2026-11-29 上午，b11，h2h11 协议，同引擎同机）**：

   | 配置 | nnEval/s |
   | --- | --- |
   | 官方 dlc（fp16，2.39 工具）| **21.9** |
   | 我们 qairt f32 / fp16 |6.1 /6.1 |
   | 我们 snpe-onnx-to-dlc f32（2.51 同款工具）|6.1 |
   | NHWC I/O 布局、transformerNHWC trunk |各6.1 |
   | **官方配方复刻**（`--float_bitwidth16` + `--optimization_pass_mode ir_optimizer_disable`，隐藏参数）|6.1 |
   | **rope 旁路探针**（删66个 Gather，输出作废只测速）| **10.3** |
   | act16（4种量化参数）|3.9（恒定，与编码无关）|

   **split-half rope 落地后（2026-11-29 中午，已提交5a9f993d）与逐层 profiling 定位**：

   修复链（b11, h2h11 协议, fp16, 同引擎同机）：
   swap-Gather rope **6.1** → split-half+Q/K权重置换 **9.0**（+48%，ORT 等价
   1.9e-6，金标准=官方四点）→ NCHW trunk+全 Conv 投影 **9.5** → 官方 **21.9**。

   两个结构性修复（都已验证等价）：
   1. **rope**：applyRope/applyRopeHeadLast 改 split-half（Split→X1*cos-X2*sin,
      X1*sin+X2*cos→Concat），Q/K 投影输出通道做块内 even-odd 置换
      （permuteRopeOutChannels，x'[i]=x[2i], x'[i+D/2]=x[2i+1]），split 对 i
      = 原交错对 i 同角 θ_i，Q'K'^T=QK^T 精确。**故意不融合**（b11 learnable
      rope，pass 切 head0 缓存给所有头 = 数值错）；官方也是分解式（Split 在，
      Gather=0）。注意：融合探针证明 rope 曾占~40%（旁路10.3）。
   2. **投影**：NCHW trunk（-transformer-nhwc false）走 buildMatMul→ONNX Conv
      →dlc Conv2d（FC253→0）；NHWC trunk 的 projMatMulNhwc 发 MatMul→FC。
      但官方是 FC187+Conv79 混合——FC/Conv 不是决定因素（我们 FC 版6.1、Conv 版9.5、
      官方 FC 版21.9）。

   **逐层 profiling（snpe-diagview→chrometrace，linting 级，两边同条件）**：
   - 总量：官方91.9s vs 我们230.2s（2.5×）；**均匀**变慢（中位层19.8→35.6μs，
     热点不集中——不是个别算子），全 fp16 ✓，注意力核心算子计数逐项相同
     （MatMul66/Softmax33/RmsNorm66/Transpose232 全等）。
   - **#1 剩余目标：`/scores`（QKᵀ）单层 ours~2950ms vs official~470ms（6×）**，
     ×33 层 ≈ 总差距60%。**Wait 层** ours8997 vs official729ms（同步等待爆炸）。
   - transpose 形态差异：官方每注意力 `qh/transpose`+`kh/transpose`（两个），
     我们只有 `qT/transpose`（一个）；`svT/transpose` 两边相同(~230ms)。
     官方另有独有层 `InputMask/bias/reshapeExpand`(3.5s) 和
     `ffn_linear*/nhwc_post_reshape`（他们多341个 Reshape 的去处）。
   - 我们独有：`qT/transpose`、`rope_y2`、`scoresscaled`（命名差异+结构差异，
     官方-only417 名 vs 我们-only649 名）。
   - 官方 CREATE（HTP 首次编译）31.9s vs 我们103.6s（3.25×，与历史 runlist
     525K vs67K 一致——编译慢的图执行也慢）。

   下一步（按性价比）：改 scores 的操作数布局实验（对齐官方双 transpose 形态 /
   排查 Wait 来源——怀疑 qT Transpose 物化后 HTP 读取停顿），目标把 /scores
   从2950ms 拉到~470ms ≈ 直接到官方水平。
   已排除：转换器工具（qairt vs snpe-onnx-to-dlc 同为6.1）、I/O 布局、trunk
   布局、float_bitwidth、ir_optimizer 开关、5输出绑定（官方+5输出仍21.8）。
   **两个真凶**：
   1. **分解式 rope**：我们的导出用 swap-Gather 变体（上游 KataGo 写法，
      `rope_swap`×66），Qualcomm 的 FuseRotaryEmbedding pass 只认 split-half
      模式（`Split→X1*cos-X2*sin→Concat`），融合静默失败；官方 dlc 里
      Gather=0、Split=33。旁路探针证明它占~40%时间（6.1→10.3）。
   2. **投影层结构**：官方 qkv/ff = Conv2d×66（4D直算），我们 =
      flatten+FullyConnected×253（+33 Reshape、-66 Conv）——旁路 rope 后
      仍差2.1×，主要嫌疑。
   **速度攻关终局记录（2026-11-29 下午，结构路线全部证伪）**：

   rope 形态全家桶（b11, h2h11 协议, fp16, 全部 ORT 对拍等价 + 金标准=官方四点）：
   swap-Gather(原版)6.1 → 轴1-Gather9.2 → split-half9.5 → **Conv置换(官方形态)9.4** →
   rope 旁路上限10.3 → **官方21.9**。所有形态聚在9.2-9.5 ⇒ rope 已不是瓶颈。

   结构匹配到极限也没用：NHWC trunk+FC 投影+Conv-swap rope+E7 顺序（reshape→transpose→
   rope→scores 双新转置来源，与官方层名 khT/transpose 逐一对齐）= **算子直方图98%对齐**
   （14类中8类精确相等：Conv2d79/Concat2/MatMul66/RmsNorm66/Softmax33/Reduce4/
   ElementWise61/Eltwise_Unary1 全等；总1896 vs1862），速度**仍然9.2**。
   剩余差异 = 官方融合 QKV（FC187+Split33，我们 q/k/v 分开=+66FC）、Reshape -33。

   全部排除项：转换器73个 flag 逐项 diff 只差2个无关项（rope_fusion 默认/input_dim）、
   MAC 总量+5%、稳态内存341.6MiB 全同、无嵌入缓存、I/O 维度全同、复用相同
   （avg_batch1.2 vs1.2）、纯吞吐 batches/s7.5 vs18.7（2.5×，单 eval EXEC~2×，
   8线程并发故 sum(EXEC)>墙钟）、逐层均匀1.8×（中位19.8→35.6μs，热点分散）。

   **唯一存活假设 = 转换器版本**：官方 converterVersion=2.39.0.250925215840_163802，
   我们2.51.0.260929；同一个运行时 HTP 编译器（App 的2.51）对两份 dlc 的 IR 编译质量
   不同（CREATE32s vs103s、历史 runlist67K vs525K）。2.39 SDK 社区仓只有2.40+（实测
   NoSuchKey），Windows 版需高通应用中心登录——**需要高通账号下载 QAIRT2.39 才能验证**。
   次级未测项：融合 QKV（官方 Split33 形态，鉴于98%对齐无效，先验低）。


   **2.39 验证 + 融合 QKV（2026-11-29 下午第二轮）**：

   QAIRT2.39 免登录直链拿到（社区仓包名是 `2.39.0.250926` 不是 converterVersion
   串；apigwx 直链 `https://apigwx-aws.qualcomm.com/qsc/public/v1/api/download/
   software/sdks/Qualcomm_AI_Runtime_Community/All/2.39.0.250926/v2.39.0.250926.zip`）。
   **包里有 x86_64-windows-msvc 版转换器，不用 WSL**。重要坑：2.39 的 pyd 只支持
   Python3.6/3.8（`libPyQnnModelTools38.pyd`），用3.10 跑会 ABI 错位——症状是
   Reduce 轴读成随机垃圾值（每次运行都变：-1751070028/643/15…），**换 py3.8
   venv 后一切正常**（连最小模型的"垃圾轴"都是这个原因，差点误改图）。
   Windows 版缺 pandas（qnn-onnx-converter 需要），pip 被代理 TLS 拦，
   **uv 装即可**。

   决定性实验（全部证伪）：
   - **官方同版本转换器2.39 + 官方 recipe =9.2**（与2.51 完全相同）→ 版本假设死
   - 静态 batch=1（官方 input_dim=None 对齐）=9.1 → 死
   - 同检查点官方版 s12382M_dec =**21.9**（与 s12002M 的21.8 相同）→ 检查点死
   - **融合 QKV**（列拼接权重+三路 Split，ORT 逐位精确0误差）：算子直方图
     **13类中11类与官方精确相等**（FC187/Reshape474/Split33/Conv79/MatMul66/
     RmsNorm66/Softmax33/Concat2/Reduce4/Neuron61/Unary1 全等），仅剩
     Eltwise+34、Transpose-66；速度9.2→**9.8**

   最终状态：**同检查点、同转换器版本、同 flags、98%+算子直方图、同运行时——
   官方21.9 vs 我们9.8**。所有可测变量（版本/布局/rope形态/顺序/来源/检查点/
   batch/复用/形状）全部受控排除，差距在现有工具看不见的 IR 层（张量步长标注/
   节点次序/子图划分）或官方 ONNX 本身。今天全程：6.1→9.8（+61%）。


   **同结构 fp16 vs int8 受控对比 + int8±362 达标（2026-11-29 晚）**：

   同一张图（b11_fqkv：NHWC trunk + 融合QKV + Conv置换rope + 官方recipe）、同引擎、
   同 h2h11 协议：

   | 变体 | nnEval/s | v/s |
   | --- | --- | --- |
   | **int8（88新鲜样本校准）** | **41.4 /41.4（两场复测）** |54-55 |
   | fp16（同结构） |9.9 |12.3 |
   | 官方 fp16 |21.8 |25.6 |
   | folder3 int8（旧结构） |19.4 |24.0 |

   **结论翻转：图不是慢在结构，是慢在 HTP 对我们图的 fp16 代码生成**——同一张图
   int8 是 fp16 的4.2倍、官方 fp16 的1.9倍。int8 路径（HVX8bit 单元）健康。
   旧结构→新结构也把 int8 从19.4提到41.4（融合QKV大GEMM + 无Gather）。

   **int8±362 = 最初需求达标件**（`b11_fqkv_i8_362.dlc`，86MB）：
   - 速度 **41.1 nnEval /51.5 v/s = 官方1.9倍** ✓（act16±362 只有3.9）
   - komi 覆盖 [-363.4,+360.6] ✓，实测响应扫描通过、**2.84目台阶与理论逐位吻合**
     （k7.5/8/9 输出逐位相同，k10.4/11/12 相同）
   - **无塌缩**：spearman0.977、点位在中央区域（旧±362 是 row1 垃圾）
   - 校准：cal_dump.sh 现场60手自对弈→88 dump（超40地板），`--global-fill 362`
     +2条极值行，**纯 min-max 不用 enhanced**（README 老教训）
   - 旧±362 塌缩根因 =27样本旧校准集（README 已记录的"27样本塌层"问题）
   - 保留的妥协：komi 分辨率2.84目（极端场景无所谓，README 有论证）；空棋盘
     top4 与 f32 不完全一致（spearman0.977 排序完好，KL1.5 是 logit 缩放假象）
   - snpe-net-run 三个坑：输入序按各 dlc 声明（NHWC 版=mask,spatial,global）、
     golden 空间要用 spatial_nhwc、只写第一个输出需 `--set_output_tensors="图名 OutputPolicy"`

   **wFxp_actFP16（fp16激活+int8权重）路线证伪**：snpe-dlc-quant4种 flag 组合
   全部产不出（float_fallback 直接禁用量化器，dlc_quantizer.py:590；参数编码保不住），
   文档还注明运行时支持存疑——纯 int8 达标后此路线不再必要。

   另：27样本校准的 int8（同结构）也会塌（row1垃圾），88样本正常——
   校准样本地板40+ 的教训再次验证。

   **校准源/样本量对照实验（2026-11-30 凌晨，留出测试=全新一局自对弈83局面，
   所有模型均未见过）**：

   | 校准集 | KL mean | KL med | spearman | top1一致 |
   | --- | --- | --- | --- | --- |
   | 自对弈 ×68 |0.1577 |0.1238 |0.920 |52/83 |
   | 自对弈 ×88 | **0.1496** | **0.1165** | **0.924** |48/83 |
   | 自对弈 ×88 +fill362 |0.1668 |0.1397 |0.920 |45/83 |
   | 评级谱 ×150（katagoarchive）|0.2930 |0.2411 |0.892 |42/83 |
   | 评级谱 ×150 +fill362 |0.2600 |0.2376 |0.895 |44/83 |

   三个结论：
   1. **分布 > 数量**：同源自对弈68个完胜异源评级谱150个（KL差近2倍）。
      katagotraining/katagoarchive 的评级谱是高访问强棋，与引擎低访问自对弈
      的激活分布差异，盖过了样本量优势——**跑谱不适合直接做本部署的校准**。
      （同源68→88只挤出 KL-5%、top1 持平——同源已进边际递减区。）
   2. **fill362 的代价很小**（88样本下）：KL+0.017、spearman 持平、top1 -4pp
      ——±362 可以常驻携带，之前的"妥协"担忧在足量样本下不成立。
   3. 同局相邻位置会虚高（a68 同局测试 KL0.093 vs 全新局0.158）——
      **校准/测试必须跨局**，教训记录。

   管线打通记录：katagoarchive.org 官方批量源（每日 tar.bz2，最近8天7288局，
   采样24局）→ 设备端单进程 `writetrainingdata`（-max-visits1，KATAGO_DUMP_INPUTS
   直出引擎输入 dump）→ 配置三键 dataBoardLen/maxApproxRowsPerTrainFile/
   allowedBoardSizes=19-19 + -config 单文件（多 config 触发 include 绝对路径禁令）+
   -what-data-source go4go（ogs 要评分属性、rating 非法值）+ SGF 补 DT[日期] 否则
   SimpleDate 空串崩 + 训练数据写出断言会在中途崩（dump 已落盘不受影响）。
   另：su 内联命令引号会被 adb 吞，一律用脚本文件；app 目录读取需 setenforce0
   （完事 setenforce1 恢复）。

   **样本量/校准方法终局实验（2026-11-30 凌晨，同一留出集 fresh2=83局面）**：

   | 校准 | KL mean | spearman | top1 |
   | --- | --- | --- | --- |
   | 自对弈 minmax ×68 |0.1577 |0.920 |52/83 |
   | **自对弈 minmax ×88** | **0.1496** | **0.924** |48/83 |
   | 自对弈 minmax ×425（5局新样本）|0.1891 |0.900 |47/83 |
   | 自对弈 minmax ×425 +fill362 |0.2177 |0.900 |49/83 |
   | 自对弈 **percentile** ×425 |0.2095 |0.913 |50/83 |
   | 评级谱 minmax ×150 |0.2930 |0.892 |42/83 |

   **结论：样本量不是杠杆，min-max 在几十个样本就饱和、多了反而有害**——
   样本越多观测极值越宽→量化区间被撑大→常见局面分辨率变粗（425比88差26%）。
   percentile（默认分位）也没优势。**minmax×88 是该族最优点**，工程上按
   「88样本+fill362」出货（KL0.167/spear0.920/top145，±362+41速度）；
   追求极限精度用不带 fill 的88版（KL0.150）。评级谱（分布错）与超大样本
   （极值撑宽）两条路都已实验证伪。

   **fp16 之谜破解（2026-11-30 上午）——真正的原因是我们自己多做的33个逐元素乘法**：

   算子直方图对比发现官方 `Eltwise_Binary` 624 vs 我们 658（多34），正好对应我们
   33 个 `scoresscaled`（注意力 `scores × 1/sqrt(headDim)`）。这个 Mul 作用在
   `[1,12,361,361]` 全注意力矩阵上，**在 fp16 下每个层要 ~3M 单位（int8 只要
   0.34M）**——33个层就是 fp16 总时间的大头。官方没有这个 Mul（把缩放折进了权重）。

   修法（数学精确）：把 `1/sqrt(hd)` 折进 Q 投影权重（缩放与投影、RoPE 都可交换，
   Q 只被 QKᵀ 用），删掉 scores 后的 Mul。ORT 对拍 2.8e-5（float32 噪声）。

   实测（同协议 h2h11）：

   | 配置 | 改前 | 改后 | vs 官方21.8 |
   | --- | --- | --- | --- |
   | **fp16** |9.9 | **32.9**（+232%）| **1.51×** |
   | **int8 ±362** |41.1 | **42.3** | **1.94×** |

   精度（fresh2 留出83局面 vs f32）：int8±362 改前 KL0.167/spear0.920/top1 45，
   **改后 KL0.178(中位0.112↓)/spear0.935/top1 53** —— 精度反而更好（Q权重变小
   使量化区间更贴合）。f16/f32 空棋盘金标准 = 官方四点，精确命中。

   算子直方图现在 **13类里12类精确相等**，仅剩 `Eltwise_Binary +1`、
   `Transpose -66`（官方多66个转置）。**"图差距"至此关闭**：此前 2.4x 的
   fp16 差距全部来自这一处冗余算子，而非转换器/版本/布局/结构。

   出货配置更新：int8±362 = **42.3 nnEval/s（官方1.94倍）**，komi±362，
   top1 64% / spearman 0.935。

   **交付批次的两个坑（2026-11-30 上午，用户实测发现）**：

   1. **存根第1字段（模型名）不能带点**。用文件名 `xxx.bin.gz` 当 name 会让任何引擎
      在加载时报 `Model name must contain only alphanumeric characters, underscores,
      and hyphens`（KataGo 校验模型名）。必须传模型 stem（不含扩展名）。
      `make_snpe_stub.py` 已加校验直接拒绝带点名字。
   2. **存根第4字段是 `numInputGlobalChannels`（19），不是棋盘尺寸**。
      脚本参数历史名 `--spatial` 有误导性；19×19 时两值相同所以一直没暴露，
      大棋盘（50）传 50 会让引擎认为需要 50 个全局特征 → 报
      `SNPE input 'InputGlobal' has no data to run`。参数 help 已澄清。

   **komi 填充范围必须匹配棋盘**（9×9 实测）：同一 kata9x9 int8，在 171 个真实
   9 路局面上对比 f16：

   | fill | komi 覆盖 | KL | spearman | top1 |
   | --- | --- | --- | --- | --- |
   |82（9×9 clamp）|±82 |**0.058** |**0.984** |**147/171 =86%** |
   |170（13×13 clamp）|±170 |0.280 |0.969 |125/171 =73% |
   |362（19×19 clamp）|±362 |2.601 |0.773 |82/171 =48% |

   结论：komi clamp = 棋盘面积+1，填充值按目标棋盘选。9×9 权重用 fill82；
   标准 19×19 权重沿用 fill362（需求要求 ±362，代价约 -4pp top1）。

   **大棋盘（50×50）**：M2 的 50 路图在 HTP 上**单次推理正常**，但引擎多线程+
   批处理跑自对弈会崩（`QnnDsp exits ..., undefined m_mutex handle`）；
   加 `-override-config "numSearchThreads=1,nnMaxBatchSize=1"` 后稳定（可正常出 dump）。
   另：50 路 NHWC 导出会在 `blocks.0/pre/mask` 广播失败，NCHW 路径正常。

   **交付批次定稿（2026-11-30 下午）—— 回滚 BadukAI 兼容路线，走自己的方案**：

   用户决定不再兼容 BadukAI 原版引擎（其 dlc 必须 50 字节 XOR 混淆、且引擎硬编码
   5 个输出层名含 `linear_pass2`），改为把我们自己的引擎打进 BadukAI APK。因此：
   - dlc 全部恢复为**明文 ZIP**（XOR 已撤销），导出器里为兼容而加的
     `linear_pass`→`linear_pass2` 改名已回滚（`git checkout`）。
   - APK 只替换 `lib/arm64-v8a/libkatago.so`（我们 8.09MB 引擎），其余条目原样
     复制（同样顺序/压缩方式），uber-apk-signer 签名（v1+v2+v3 验签通过）。

   **folder3 交付清单**（5 模型 × f16/int8 + 存根，全部明文 dlc）：
   b11c768-s12382M、b28c512nbt-s13255194368、b18c384nbt-s9996604416、
   kata9x9-b18c384nbt（19 图支持 ≤19，校准 9路48+13路48，komi fill82）、
   M2-b28c512nbt（50×50 大棋盘，校准 9/19/30/50 各24，komi fill362）。

   **komi 填充必须按模型定标（新发现的硬约束）**：同一 b18c384nbt，int8 在 83 个
   真实局面上对比其 f16：

   | fill | KL | spearman | top1 |
   | --- | --- | --- | --- |
   |362 |3.383 |**0.435（崩）** |3/83 |
   |100 |0.312 |0.908 |51/83 |
   |**20** |**0.111** |**0.945** |**62/83** |
   |无 |0.113 |0.947 |58/83 |

   原因：b18 是 BatchNorm+Softplus 老架构，±362 的极值行把内部激活区间撑爆。
   对比 b28（同 fill362）spearman 0.959 正常，b11 0.920 正常——**只有老架构受影响**。
   故 b18 的 int8 改用 fill20（komi ±20，分辨率 0.157 目）；需要更宽 komi 时用其 f16
   （零量化误差、无窗口限制）。

   引擎内实测（我们引擎 + 明文 dlc）：b28/b18/kata9x9 的 int8 均正常加载走子；
   kata9x9 int8 在 9 路与 13 路都正常（校准含两种棋盘）。

   **两个关键修复（2026-11-30 下午，用户实测反馈后）**：

   1. **"计算不太对"= 存根通道数写错**。对比官方 dlc：`OutputValue 1,1,1,3`、
      `OutputScoreValue 1,1,1,6`、`OutputPolicy 1,19,19,2`。我们所有存根一直写着
      `value=3 score=4 policy=1` —— **score 按 4 通道解码 6 通道数据、policy 按 1
      解码 2**，症状就是满盘 `-11.0` 的分数。已按各自 dlc 的真实输出维度重新生成
      全部 5 套存根（`value=3 score=6 policy=2 own=1`）。
      踩坑：`qairt-dlc-info` 在**中文路径**上直接崩溃（返回 0xC0000005、输出为空），
      必须先复制到 ASCII 路径再读。

   2. **初始化 1-2 分钟 = 我们没落盘 HTP 缓存**。原版 App 首次编译后把编译结果存进
      模型旁的缓存记录，之后十几秒；我们因为 `ValidateCache` 在本机恒返回 0
      （明明没有缓存），干脆 `SetInitCacheMode(false)` 关掉缓存，于是每次都全量编译。
      改为按**缓存文件是否存在**决策：
      - 无 `<dlc>.cache` → `SetInitCacheMode(true)` 让 SNPE 记录编译产物，Build 后
        `DlContainer_Save` 落盘（实测 ~347MB，b11c768）；
      - 有缓存 → 直接**加载该缓存文件作为容器**（`SetInitCacheMode(false)`）。
      实测 b11c768 f16：冷启动 **19s → 热启动 7s**。
      另一坑：App 是 `chdir` 到模型目录再用**相对路径**传两个 `-config`；我们的配置
      解析器对"多个 -config + 绝对路径"会报
      `Absolute paths in the included files are not supported yet`，命令行复现时必须
      先 cd 到该目录。

   APK 重新打包签名（引擎 8,090,112 字节），已放桌面 `BadukAI_1.24_KataGoNPU.apk`。

   **量化精度问题的定量结论（2026-11-30 下午，83 个真实局面）**：

   "分析数字不对"量化后确认是 **komi 填充过宽把 value/score 头撑坏**，不是权重错：

   | b11 int8 的 fill | OutputValue（首局面） | maxΔ vs f16 |
   | --- | --- | --- |
   |362（原交付）| [2.34, -2.34, -8.24] | **2.15** |
   |**100（已改为交付）** | [1.76, -1.84, -5.96] | **0.37** |
   |20 | [2.07, -2.12, -6.98] | 0.88 |
   |f16 基准 | [1.51, -1.47, -6.09] | — |

   0.82 的 winlogit 偏差 ≈ 9 个百分点胜率，用户看到的"满盘 -11.0 分"就是这个
   放大效应叠加上 score 通道数写错（存根 score 4→6、policy 1→2，已修）。
   结论：**±362 komi 的 int8 必然以 value/score 精度为代价**；int8 用
   fill100（覆盖 komi ±100，实际对局足够），需要更宽 komi 或最高精度时用 f16。

   **速度慢的根因（已定位，未修）**：`getBatchPolicy` 返回 CpuLocal（批大小钉在
   2），且 `getOutput` 对每一行单独 `ExecuteUserBuffers` —— 8 个搜索线程在 DSP 上
   完全串行，吞吐 = 1/单次延迟 ≈ 42 nnEval/s（用户机 80 v/s，对应 24ms/次）。
   参考实现的 320 v/s 只能是批量推理（3.1ms/visit）。修法：按 batch N 编译 dlc
   （`-d InputSpatial N,19,19,22`）+ 引擎把 N 行装进同一 buffer、一次 Execute 后
   切片输出；KataGo 侧需要把 batch policy 从 CpuLocal 换成 FixedShape 并设定
   maxBatchSize。预期可达 AQ 同量级。

   **选点正确性系统验证（2026-11-30 晚，用户报"选点乱"后）—— 当前交付栈全部正确**：

   用单/多线程、GTP 复现用户局面，逐模型出子对照（局面 {黑Q16, 白D4} 黑先，8 线程 10s）：

   | 模型 | 出子 | 评价 |
   | --- | --- | --- |
   | b11 f16 | D16（星位）| = 官方 top1 反对称后的点 ✓ |
   | b11 int8 ±20 | D17（小目）| 正规开局 ✓ |
   | b28 f16 | Q3（小目）| 正规 ✓ |
   | b18 f16 | D17（小目）| 正规 ✓ |
   | kata9x9 f16（19路）| F3（挂角）| 正规 ✓ |

   单线程/8 线程同局面都出 D16（多线程推理无竞争问题）；官方 dlc 与我们的
   f16/int8 在同一 dump 上 policy 一致（top3 ~30/30/24%）。空盘出 R4 不是 bug：
   官方 dlc 自己在空盘 dump 上的 prior 就是平的（top6 全在0.083-0.088，星位仅0.04），
   KataGo 空盘选点靠 value+搜索而非尖锐 prior，R4 就在官方 top5 内。

   **dump 撞文件名的解释**：KATAGO_DUMP_INPUTS 的计数器是 per-ComputeHandle，
   8 个 server 线程各自计数 → 写同名文件 → 多线程跑出的 dump 是"不同局面的
   混合体"（看起来像凭多出的棋子），**仅诊断假象，不影响推理**（每线程独立
   buffer）。单线程 dump 干净可用。**结论：多线程跑的 dump 不要直接拿去做校准**。

   **存根实况更正**：`fix_stub_pol2.py` 的打印字符串写死 "policy=1"（误导），
   实际传给工具的是 dlc 真实 OutputPolicy 维数=2 → **交付存根 = score6/policy2**，
   上表即用此存根验证 = 正确。此前"policy=1 已修正"的说法作废。

   用户19:55 截图的乱选点在本机无法复现（同栈全部正确）→ 高度怀疑其手机上
   文件是旧拷贝（如 ±20 之前的 fill362 int8：value 头偏差2.15 会让搜索 value
   全乱、visits 均摊成13-31% 的平顶分布，正是截图形态）→ 需整套重新拷贝。

   **"胜率/选点不对"根因与修复（2026-12-01 凌晨）**：

   根因：BadukAI 的原版 libkatago.so 是作者魔改版，接受 `kata-analyze b25
   ownership true`（颜色+上报间隔**连写**）；我们的引擎 = 上游 KataGo 源码，
   parseAnalyzeCommand 只认分开的两个可选参数 → `b25` 落进 key/value 循环 →
   parseFailed → **kata-analyze 永远返回空/错误，App 拿不到任何分析数据，
   界面上显示的是回退占位值（"乱七八糟的选点、异常胜率"）**。PC 同源复现确认，
   与 DSP/量化/后端无关（genmove 一直正常）。

   修复：gtp.cpp parseAnalyzeCommand 开头新增连写 token 拆分：首字符 b/w 且
   其余全是数字/点 → 玩家=颜色、interval=数字（厘秒），消费该 token。手机实测：
   info 行41条、回调82次、空盘选点 C4/Q4/Q16 全星位、无解析错误。

   测试方法论教训（已验证的坑）：
   - analyze 是异发的，喂命令必须等 "GTP ready" 后再发（FIFO + 就绪轮询），
     否则 sleep 在模型加载期（冷启可达5分钟）耗尽，analyze 刚启动就被下一条
     命令掐死 → 表现为"零 info"（此前多次假阴性都是这个）。
   - diagE 类脚本的 sleep 在 feeder 里不延后管道中已缓冲的命令。

   **附带发现（待修）**：空盘 value 头对照（snpe-net-run 同输入）：
   官方 winrate33%、我们 f16 **32%（一致 ✓）**、我们 int8(±20) **80%（✗）**。
   即 f16 的 value 完全正常，**±20 int8 在空盘/序盘 OOD 输入上 value 头跑偏**
   （校准集全是中盘局面，零棋盘输入的激活超出 min-max 区间）。mid-game 上
   int8 仍可用（value maxΔ0.48）；修法 = 校准集补空盘/序盘局面。
   此前手机截图里空盘67%一类数值 = 解析失败期的占位显示，不代表引擎输出。

   KATAGO_SKIP_LITERT=1 环境开关（诊断用，跳过 LiteRT 全局初始化）；ANALYZE-START/
   ANALYZE-CB stderr 诊断行保留（默认日志级别下不干扰 App）。

   **校准数据集改造：评级对局 + 空盘（2026-12-01 早）**：

   针对"int8 空盘/序盘 value 头跑偏"（空盘胜率0.80 vs 官方0.33，根因=校准集
   全是中盘局面，空盘输入的激活超出 min-max 区间），按用户方案改用
   katagoarchive.org 评级对局：下载2026-10-30~11-27 共16天10547局
   （每天约1-1.5MB tar.bz2，最新存在日=2026-11-27），DT 属性修复后跑
   writetrainingdata（max-visits1，新引擎+setenforce0，trainingwrite 断言崩
   但 dump 先落盘，按3批×40局收得2730个 raw=910样本）。

   两个候选校准集（都 fill20，混合含40个空盘 dump）实测对比（fresh2 83 局：
   value maxΔ / policy KL / spearman / top1；空盘 value 胜率）：

   | 校准集 | 空盘胜率 | maxΔ | KL | spear | top1 |
   | --- | --- | --- | --- | --- | --- |
   | 旧±20（纯中盘88-500）|0.80 |0.482 |0.143 |0.942 |61/83 |
   | A=评级910+空盘40 |**0.54** |0.497 |0.234 |0.955 |66/83 |
   | B=评级350+空盘40 |0.72 |0.564 |**0.141** |**0.963** |**72/83** |

   **采用 B**（选点87% top1、KL 与旧版持平、空盘0.80→0.72）；A 的空盘更准但
   中盘 KL 退化明显。空盘 int8 仍到不了 f16 的0.315——value 头小 logit 的
   精细差（±0.3）在粗步长下损失，属 int8 固有极限；f16 空盘=官方值。
   评级对局确实自带空盘/序盘评估（dump0=空盘局面），分布对症。

   b11/b28/b18 的 int8 已用 cal_b 重量化并入 folder3（走子正常，{Q16,D4} 后
   b11/b28 共识 C3=对星位的3-3 接近）。kata9x9/M2 的 int8 仍是旧±20（需各自
   棋盘的校准 dump，待做）。f16 全部不动（无需校准）。

   备注：writetrainingdata 在测试机必须用 engine_new（App 内旧11/28 引擎在
   重启后的设备上 DSP 起不来 err4000→RmsNorm 校验失败→崩溃）；setenforce0 仍
   必需。
   **2026-12-01 定稿：放弃 int8，f16 为唯一正式交付，folder3 清空重建**：

   决策与理由（用户拍板）：
   - int8 实测仅比 f16 快 **29%**（42.3 vs 32.9 nnEval/s），却带一串校准地雷：
     ±362 komi 校准会毁 value 头（被迫缩到 ±20）、空盘/序盘 OOD（旧校准空盘
     胜率 80%、评级对局校准后仍 72%，官方 33%）、校准集分布敏感（样本变宽
     KL 0.141→0.234）。
   - 原版同为 fp16（官方 dlc 输出全部 `Float_16`），fp16 **无需校准、无 OOD、
     komi 天然无窗口**——显然原版作者算过这笔账。
   - f16 完整满足最初需求三项：**komi ±无限 ✓、速度 1.5× 官方（32.9 vs 21.8）✓、
     精度=官方（空盘 31.5% vs 33%）✓**。

   近期引擎修复（均已入桌面/手机 APK，2026-12-01 09:09 版）：
   - **stale 输出守卫**：约2% 的 SNPE Execute 成功但输出缓冲未写入（全零码→
     value 全解码为张量最小值 -8.44、lead -126），污染搜索的胜率/目差显示
     （用户截图空盘 97% 胜率的根因）。守卫检测 value 张量全零码即重 Execute：
     实测垃圾 4-6→0（retries=5），analyze 胜率 0.97→0.40、scoreLead +16.5→-0.32。
     判定为引擎侧而非权重的证据：同 dlc 同输入 snpe-net-run 永远正确。
   - `kata-analyze b25`（颜色+间隔连写）解析兼容——BadukAI 原版引擎是魔改版，
     上游源码不认此语法导致 analyze 永远返回空，App 显示回退占位乱值。
   - HTP 缓存持久化：冷启 19s→热启 7s。

   int8 实验存档（不再维护，供日后参考）：
   - 评级对局校准管线：katagoarchive.org 最新存在日 2026-11-27，取16天10547局，
     DT 修复→writetrainingdata（max-visits1，新引擎+setenforce0，trainingwrite
     断言崩但 dump 先落盘，3批×40局=910样本）+空盘40；
   - B 方案（评级350+空盘40，fill20）最好：fresh2 top1 72/83、KL 0.141、
     spear 0.963，但空盘 value 仍 0.72（int8 粗步长固有极限）；
   - f16 不需要任何校准，永远与官方一致。

   **下一步：f16 批量推理提速**（komi 已无限制，唯一目标是速度）：
   - dlc 按 batch8 重转：`-d InputSpatial 8,19,19,22 -d InputGlobal 8,19,1,1
     -d InputMask 8,1,19,19`；
   - 引擎 getOutput 从"逐行 Execute"改为"一次 Execute 装载 N 行、输出切片"，
     batch policy 从 CpuLocal 改为跟随 numSearchThreads（用户设置8→每批8行）；
   - 预期 f16 batch8 ≈ 200-300 nnEval/s（当前32.9，官方21.8）。

   **batch>1 探索最终判决（2026-12-01 中午，SNPE2.51 + Hexagon v73）—— 死路，放弃**：

   | 配置 | 转换 | 运行实测 |
   | --- | --- | --- |
   | batch1 NCHW | ✓ | ✓ ~24-30ms/行；DSP 即瓶颈，引擎开销仅几 ms |
   | batch2 NCHW | ✓ | ⚠️ 能跑通（600s 长超时下 exit0），但**首次编译 ~20 分钟**（150s 内的"挂死"全是编译超时假象），storage 复用无效，热跑100行仍1247s——**执行速度无增益甚至更差** |
   | batch4 / batch8 NCHW | ✓ | ✗ DSP invoke 失败（error0x80000414 method3；b4 卡死、b8 编译96s后 SIGABRT）= batch≥4 显存/规模硬天花板 |
   | NHWC batch>1 | ✗ | mask 广播失败（内部形状烧死 batch1；`-transformer-nhwc` 语义与预期相反，符号 batch 重导出仍为 NCHW 输入）|

   方法论教训（已入会话记录）：`adb push dir target`（target 已存在）会嵌套一层 → input_list 找不到，曾伪装成"batch 全灭"；`date +%s%N` 在 toybox 不可靠，计时用 shell `time`；DSP 首编译分钟级，短超时会把"慢编译"误判为"挂死"。

   **结论：f16 batch1 即为本路线速度上限 = 官方 1.5×（32.9 vs 21.8 nnEval/s），满足原始需求"不低于原版"**。batch 提速需换栈：
   ① 接受现状（推荐，需求已达标）；② QNN 后端直连（QNN HTP 原生 batch API = 挂起的"QNN 后端链路测试"，以天计）；③ 多流 batch1 重叠（HTP 可能内部串行，收益不确定）。

   **数据更正（2026-12-02）**：K90PM 上"原版320"是软件界面控盘计算的显示值，**不准确**；benchmark 实测原版 = **65 v/s**。我方同机80（nnEval/s 口径需对齐后再比较）。

   **QNN 直连试验（2026-12-02 上午）**：

   - **关卡1 正确性：PASSED** —— qnn-onnx-converter → 手动模型库 → qnn CPU 后端，空盘 value 与 ONNX Runtime **逐位一致** `[-0.298,0.453,-5.064]`、policy top5 与 f16 参考全同。
   - 关键坑（已实证）：
     - `qnn-net-run`（旧）与 `qairt-net-run`（新）接口不兼容：QairtHtp 导出 `QairtInterface_getInterface`，旧 runner 找 `QnnInterface_getProviders` → "Function is unavailable"；新 runner 只收 `--input_dlc` / `--input_context_binary`，**不收 model .so**。
     - **qnn-onnx-converter 强制 NHWC 输入**（cpp 内 `dims={1,19,19,22}` 无视 NCHW `-d`）——喂 NCHW 数据 = 尺寸相同、静默错位、输出全乱；必须喂 NHWC 原始 dump。
     - 模型库 Windows 路径三连坑：缺 ClangCL 工具集（生成器硬编码 `-T ClangCL`，已打补丁去掉）；转换产物 line14 硬写 `__attribute__((visibility))`（MSVC 不认，替换 `__declspec(dllexport)`）；llvm-objcopy 无 COFF 输出 → 用 SDK 自带 `object-generator.exe`。
   - **batch 经 SystemDlc 在 QNN 运行时下复测：与 SNPE 完全同构的天花板** —— b1✓(200行/40.8s) b2✓(188s/10行,编译主导) b4✗(600s超时) → **batch≥4 的墙在 HTP 层，两个封装都翻不过**；`.serialized` 原生 context binary 路线继续验证中。
   - 计划：QNN 直连 20b（b20c256x2）在测试机 benchmark，对比 BadukAI 内置 20b 原版（原版引擎+原版权重）速度；随后 TF3-b11 同样对比。

   **引擎级速度基准（2026-12-02，小米13 Pro/SM8550 测试机，kata-analyze 10 秒，bench.sh 方法）**：

   | 我们的引擎跑 | v/s | nnEval/s |
   | --- | --- | --- |
   | **b11 f16 dlc**（SNPE/HTP，`b11_cur_f16` 锚+dlc 配对、HTP cache 热载） | **34.6**（末次报告 visits 合计 381/11s） | **30.4**（gtp 日志 `processed rows`=334） |
   | **b20 tflite**（自量化：fp32 头 + int8 权重 dynamic_range，22.6MB；LiteRT + QnnTFLiteDelegate/HTP） | **1366**（合计 15030/11s） | **1382**（关 NN 缓存，visit=真实评估） |

   - 方法：`engine_new` + 156 字节锚 `.bin.gz` 与 `.dlc`/`.tflite` 兄弟文件配对（bench.sh 同款环境），v/s=末次 info 报告 visits 求和÷时长，nn/s=gtp 日志 `processed N rows`（tflite 后端无该打印时用关缓存的 v/s 代替）。
   - 交叉验证：b11 历史值 32.9 nnEval/s ≈ 今日 30.4；b20 tflite/QNN 历史 1098 ≈ 今日 1382；此前 snpe-net-run 裸跑 ~100 evals/s 为异常值（输出落盘污染），引擎级口径可信。
   - 量化产物：`onnx2tf -oiqt` 动态范围版即"fp32 头 + int8 权重"（另有 float32/float16 版）；校准数据 = dumpfresh2 真实局面83盘按通道 mean/std；全 int8（激活也量化）被 onnx2tf conv 通道 bug 挡住，且无需求。

   **量化管线复现（分发后可直接跑通）**——仓库 `scripts/`：

   1. **校准数据**：`python scripts/make_calibration.py --dumps <dump目录> --out <calib目录>`
      （输入为 `spatial_*.raw / global_*.raw / mask_*.raw` 的真实局面 dump，输出 sp/gl/mk 的 npy 与按通道 mean/std）
   2. **批量转换**：`powershell -File scripts/quantize.ps1 -Mode dlc|tflite -InDir <权重目录> -OutDir <输出目录> [-CalibDir <calib目录>] [-Board 19]`
      - `dlc` → `<名字>_f16.dlc`（fp16，`snpe-onnx-to-dlc --float_bitwidth16`）
      - `tflite` → `<名字>_i8.tflite` + `<名字>_i8.bin.gz` 存根（**全 int8**：int8 权重+int8 激活，float32 输入输出）
      - 依赖：QAIRT SDK2.51（`-QnnSdk`）、两个 python 环境（`-PySnpe` 装 onnx/onnxruntime/protobuf、`-PyTf` 装 onnx2tf+tensorflow 2.16+）、本仓库编译出的 `katago.exe`（dumponnx 导出器）
   3. tflite 模式内部四步（全部踩过坑，照做即可）：
      a. `flatten_global_input.py`：把 ONNX 的 `InputGlobal` 从 `[batch,19,1,1]` 改成 `[batch,19]`，全局投影由 Conv1x1 改成 MatMul。否则量化器的内部模型会把 NCHW 的 `[N,19,1,1]` 当 NHWC 读成 C=1，直接 `conv.cc: input_channel % filter_input_channel != 0 (1 != 0)` 失败。
      a'. 老架构（b10/b15/b40/b60，2026-12-08 重做）：`InputGlobal` 本身就是 rank2、全局投影还是 Conv1x1 时，用 `conv1x1_to_matmul.py` 把 1x1 Conv 改写成 MatMul，再把 `InputGlobal` 声明成 rank4 `[1,1,1,19]`、图内 Reshape 回 `[1,19]`。否则 onnx2tf 的校准器分别报 `conv.cc input->dims->size != 4` 和 `TRANSPOSE ... perm 4 != dims 2`。引擎按顺序写 19 个 float，输入 rank 不影响结果。
      b. `quantize_tflite_int8.py --cind-raw`：用 onnx2tf `-oiqt` 做全 int8。校准数组必须**已经是 NHWC 布局**（onnx2tf 把数组原样喂给 NHWC 模型，传 NCHW 会在 conv prepare 报 `19 % ...` 失败），且**归一化必须是单位映射（mean 0 / std 1）**——网络吃原始特征（棋子 ±1、mask 0/1），按 mean/std 归一化会把 mask（std≈1e-6）放大到 1e6，量化图里的 DIV 会被量化成 0 而 invoke 失败/输出 NaN。
      c. `reorder_tflite_outputs.py`：int8 转换会重排图输出（`PartitionedCall:*` 顺序不稳定），而引擎按位置解读，必须把输出顺序恢复成规范序 `[policyPass, policy, value, scoreValue, ownership]`（float/fp16 转换一般已是规范序，脚本用形状自动识别，`--order` 可手工指定）。
      d. `make_snpe_stub.py`：tflite 分支的 `.bin.gz` 必须用**纯元数据存根（约 86 字节）**。用 `make_stub.py`（带 ginputw + 头部权重的拆分存根）会让引擎判定为“主干+头部拆分”格式、用存根里的头部权重重算头部，与全头 tflite 冲突 → 选点全错。
   - 脚本内部先拷贝到 ASCII 临时路径再喂 katago.exe（导出器不认非 ASCII 路径）；路径全部由参数传入，调用方中文路径无碍。
   - 已验证产物：b20c256x2 全 int8 = 22.7MB，PC 端与 ORT 浮点基准对拍 policy top5 一致（量化误差 ~0.3 logit），K90 Pro Max 上 App 内选点 Q16/D16 星位、胜率 ~40%，无 NaN。

   **引擎侧两个配套修复**（同批，缺一不可）：
   - `program/setup.cpp`：编译了 Eigen 后端时，若配置显式给了 `numNNServerThreadsPerModel` 则必须优先采用（此前走 Eigen 分支按搜索线程数=8 建 8 个 NN 线程，每个线程各建一套 LiteRT+QNN delegate 并重复编译 HTP 图，表现为启动慢/推理抢占）。
   - `neuralnet/litertbackend.cpp`：QNN delegate 默认开 `cache_dir`（缓存落模型目录上一级，App 的 files 目录不会被模型导入清掉）；首次启动编译一次，之后 RESTORE 秒开。

      **int8 dlc（SNPE 量化）实验记录（2026-12-04，未定稿）**：
   - **🎯 校准布局 bug（当天定位）**：`KATAGO_DUMP_INPUTS` dump 出的 spatial 是 **NCHW**，而 SNPE dlc 输入声明为 **NHWC**（1,19,19,22）。把 dump 直接喂量化器 = 校准器看到转置特征 → 激活范围全错 → 价值头崩溃（胜率 33%→89%+、output 范围变成 ±600）。**校准集必须先把 spatial 转成 NHWC**（raw 文件转置或 npy `transpose(0,2,3,1)`）。修复后 PC 验证：int8 与 float32 的 OutputValue 差 <0.1、policy maxdiff≈1.2、胜率 0.725 vs 0.744。tflite 线此前已转置所以无此问题。
   - 正确流程：`snpe-onnx-to-dlc` 出 **float32** dlc（fp16 dlc 喂量化器会 0xC0000005 崩溃）→ `snpe-dlc-quant 或 qairt-quantizer --input_dlc <f32.dlc> --input_list <calib_nhwc.txt> --output_dlc <i8.dlc>`。
   - `calib.txt` 每行 = 一个样本的三份 raw，**顺序必须与 dlc 的输入张量序一致**（`snpe-dlc-info` 的 tensor 表：本模型 **mask → spatial → global**；顺序错会报 `populateInputTensorFromFiles failed`）。
   - **设备侧 HTP 执行仍挂起**：GPU/CPU runtime 数值正常（PC 验证 ✓），但 v73/v81 的 HTP 上在线执行 int8 dlc 时 NN 评估**挂起**（5 分钟无任何输出、不报错）；离线 `snpe-dlc-graph-prepare` 缓存方案在 v73 对 b11 有效（113 v/s）但 b18 缓存校验失败、K90（sm8850）缓存被拒。SNPE2.51 对这批 int8 dlc 的 HTP 在线支持存疑 → 需换 QAIRT 版本或改纯 QNN context binary 路线。**在此之前 dlc 交付用 fp16**（已验证），新机型用 **tflite int8**（已验证，b20 ≈2500 v/s）。
   - 参考样本：用户提供的 `Weight-Internet-28B-11165`（zip 内 = 主干-only int8 dlc + 902KB 侧车，版本 20015，原作者用 `snpe-tensorflow-to-dlc` + `qairt-quantizer act_bitwidth=8`）——主干+头部拆分的另一套引擎设计，我们的 dlc 路径要求完整网络5输出，无法直接加载（`SNPE stub parse failed`）。
   - **komi 支持**：tflite int8 输入为 float32 → komi 不受量化限制（受引擎 ±(面积+1) 限幅与模型训练分布约束）；int8 dlc 的 `InputGlobal` 量化范围是校准集决定的（实测 [0,0.5]，引擎 komi 特征 = komi/15）→ **komi ≤ 7.5 才在范围内**，更大的 komi 会被截断。
   - **tflite int8 校准集配方（2026-12-04 定稿）**：**83 个开局局面 + 313 个中盘局面**（`--min-move 10 --max-move 120`）的混合集是当前最优。全用开局（原 83 盘）→ 价值头范围偏窄但开局准、选点略偏；全用中盘/残局 → 激活范围被拉宽，空盘价值偏移（胜率 40%→62%）。混合后 PC 实测：VALUE [2.027,2.385,-4.293] vs float32 [2.024,2.444,-4.389]，胜率 **0.411 vs 0.396**，选点前二一致（D16/Q16）。生成器：`scripts/make_calib_gtp.py --min-move/--max-move`。
   - **设备验证（2026-12-04）**：混合校准版 b20（`_i8mx`）在 K90 上实测**胜率/选点正确**，与 PC 参考一致。tflite int8 主线（b10/b15/b20/b40/b60 全部混合校准）交付完成，`newfolder\\3\\` 为最终产物。
- **今天回退掉的性能实验**：给每个 NN 线程建独立 TFLite interpreter + QNN delegate 会让 delegate 创建失败（QNN 是进程级单例），失败的线程静默回退 CPU，int8 图上 CPU DIV 内核直接断言崩溃（`data[i] != zero_point`），原版 trunk 模型也从 1600 掉到个位数 evals/s。litert 后端已恢复「共享 interpreter + runMutex」（e41bdfd0）。App 的 `gtp.cfg` 里 `numNNServerThreadsPerModel = 1`，本来也没有并行度可用。
- **🎯 拆分模式的正确导出方法（2026-12-05 设备验证通过）**：截断点必须取**带 mask 的**完整图里 trunk/norm **之前**的张量，即 `b20_g2.onnx` 里的 `rconv20/281`（产出 `trunk/norm/scale` 的那个 Add）。
  - ❌ **不能用 `--require-exact-nnlen`（maskless 图）**：maskless 导出的 trunk 激活值本身就与完整模型不等价（实测 max=3.3 vs 正确的 26.6），加上 norm 后喂头算出的 value 是 [-10, 20, -10] 这种垃圾。设备表现：winrate 0.9999、scoreMean 353。
  - ✅ 正确链路：`export_trunk_onnx.py --onnx b20_g2.onnx --trunk-output rconv20/281` → `quantize_tflite_int8.py`（InputGlobal 已是 rank2，flatten 会跳过）→ int8 tflite + `make_stub.py` 存根。PC 验证 value/policy/pass 与完整模型**逐位一致**；设备实测选点 D16/Q4/D4/Q16、胜率 38.9%、目差 -0.9，全部正确。
  - 截断点的定位方法：在 ONNX 里找 p1/g1/v1 三个头的共同输入（`trunk/tip/mask/285`），再往上找它的 producer 链直到 `trunk/norm/scale` 的输入（即 norm 之前那一层）。
  - 引擎侧无需改动：`computeNNHead` 自己做 NHWC→CHW 转置 + trunk/norm(BN)+ReLU + 头部计算，实测与完整模型一致（存根权重、norm 参数 scale=1/beta 与 ONNX 初值逐位吻合）。
- **速度优化的完整 A/B 结果（2026-12-05，K90 / SM8850 / 拆分 b20 / 4 NN 线程）**：
  计时写在 `files/app/kt_timing.txt`（App 的日志界面只收 logger 输出，stderr 不落盘，
  分阶段耗时在设备上原本拿不到）。**先说口径**：App 界面上的大数字是**搜索访问数**（含
  NN 缓存复用），`kt_timing` 里的 `rate` 是**真实 NN 评估数**——两者不是一回事，
  之前"实测 2500 vs 锁上限 1538"的矛盾就是这么来的。
  | 配置 | NN eval/s | invoke 墙钟 | 备注 |
  |---|---|---|---|
  | 基线：perf=2 + 共享解释器+锁 | **1490** | 0.64ms | 持锁 0.65ms → 上限 1538，吻合 |
  | 每线程独立解释器（去锁）| 1369 | 2.34ms | DSP 自己串行，队列从 mutex 移进 DSP，无净收益 |
  | 每线程 + `htp_use_conv_hmx=1` | 1447 | 2.17ms | HMX 约 +6% |
  | `htp_performance_mode=1` / `3` | ~1143 | 2.7~2.9ms | 都比默认 2 差 |
  | NNAPI（原版的 delegate 路径）| 很慢 | — | trunk 图带 3 个 Div，NNAPI 不支持 |
  - **`AllocateTensors` 每次都调，但耗时 0.00ms** —— 跳过它毫无意义（原假设证伪）。
  - **头部不是瓶颈**：head 0.41~0.58ms，4 线程并行后容量 >6000/s。
  - **原版的图确实更瘦**：同一引擎下原版权重 invoke 0.46ms / head 0.41ms，
    我们的 trunk 0.64 / 0.58ms —— 原版把 `sqrt(sum(mask))`、`1/sum(mask)` 当**图输入**
    （引擎算好喂进去），图里没有 Div/ReduceSum/Sqrt；我们的 trunk 有 3 Div + 4 ReduceSum。
  - **同引擎同模型 1184/s vs 原版引擎 2800/s**：2.4× 差距在执行路径（多解释器流水线 /
    调度），不在模型。要追平需把图对齐原版（mask 标量化成输入）后重测。
  - 调参旋钮（App 不给环境变量，全部走 `files/app/` 下的文件，改完重启 App）：
    `kt_nn_threads`（读模型目录上一级，因为 App 每次启动重写 gtp.cfg，而 FUSE 会改写
    `/storage/emulated/0` 下文件的属主）、`kt_skip_alloc`、`kt_htp_perf`、`kt_htp_hmx`、
    `kt_exec`(qnn|nnapi|cpu)。
- **🎯 int8 trunk 在设备上输出退化的根因（2026-12-06，已修复）**：
  症状是拆分模式满屏 `50.0/0.0`、着法全是边线，而 fp16 正常、PC 上 int8 也正常。
  逐层对拍（设备 dump vs PC `snpe-net-run`）定位到**不是** HTP 执行错、也**不是**
  反量化读错，而是 **`snpe-dlc-quant` 给输出张量分配的量化范围太宽**：
  | | min | max | scale | 实际用到的码 |
  |---|---|---|---|---|
  | 默认（`min-max`、无算法）| -1433.06 | 909.44 | **9.186** | **7 / 256** |
  | `--act_quantizer_calibration mse --algorithms cle` | -71.56 | 60.67 | **0.519** | **66 / 256** |
  真实数据只有 ±27 —— 7 个码意味着每个码跨 9.2 个单位，trunk 特征直接被压成常量，
  头部随之算出无意义的 policy。修好后设备 code 与 PC 浮点的 **spearman rho 从 ≈0 升到 0.744**。
  - 校准数据本身是干净的（`spatial∈[0,1]`、`global∈[-0.5,0.5]`，无离群值），锅在量化器选项。
  - 这个 SDK 的 `--algorithms` **只认 `cle`**（`bc`/`tf`/`enhanced` 都报 Invalid optimization），
    `--use_encoding_optimizations` 已废弃；`--act_quantizer_calibration` 取值
    `min-max(默认)/sqnr/entropy/mse/percentile`。
  - **查编码**：`snpe-dlc-info -i x.dlc` 里搜输出层名，形如
    `model.blocks.17/911 encoding : bitwidth 8, min .., max .., scale .., offset ..`。
  - **设备上验证码数**：`KATAGO_SNPE_CODE_DUMP=<file>` 落盘 header `{n, stepFor0, signed}` +
    原始字节；码只落在十来个值上就说明范围又宽了。
  - **dump 必须来自同一次 eval（2026-12-07）**：`KATAGO_RAW_DUMP` 只写第一次 eval，而
    `KATAGO_HEAD_DBG` 原来每次 eval 都覆盖，拿两者对比会把「不同局面/对称」误判成
    「raw 下标布局坏了」（实测 base 与 POL 相关只有 0.715、opt 看似整体错位一格）。
    两个 dump 都加「只写一次」后，同一次 eval 里 `POL == raw base == raw opt`
    （corr 1.000000，最大差 0），说明 raw 布局本身是正确的；文件尾部每次 eval 追加
    policy 的写法也已去掉（原来一个 dump 会涨到 1.6MB）。
- **拆分 trunk-dlc 的完整重建管线（官方权重 → 可用 int8 dlc）**：
  ```
  # 1. 官方权重 → ONNX（PC 上的 onnx 后端构建才有 dumponnx）
  build-onnx/katago.exe dumponnx -model m.bin.gz -out m_full.onnx \
      -nn-x-len 19 -nn-y-len 19 -skip-scale8
  # 2. 截断到 trunk/norm 之前（不能用 --require-exact-nnlen，那是 maskless 的错图）
  python scripts/export_trunk_onnx.py --onnx m_full.onnx --trunk-output <pre-norm张量> --out m_prenorm.onnx
  # 3. 转 float32 dlc（NCHW 声明，SNPE 自己转 NHWC；nbt 的 InputGlobal 是 rank4，不用 flatten）
  snpe-onnx-to-dlc -i m_prenorm.onnx -o m_trunk_f32.dlc \
      -d InputSpatial 1,22,19,19 -d InputGlobal 1,19,1,1 -d InputMask 1,1,19,19 \
      --out_node <同上>
  # 4. int8 量化 —— 必须带 mse，否则输出范围会宽 50 倍（见上一节）
  snpe-dlc-quant --input_dlc m_trunk_f32.dlc --input_list <NHWC校准清单> \
      --output_dlc m_trunk_i8.dlc --act_quantizer_calibration mse --algorithms cle
  # 5. 存根（完整模型文件，含头部权重）与 .dlc 同名配对
  python scripts/make_stub.py <官方.bin.gz> <base>.bin.gz
  ```
  b18 参考数据：`dumponnx` 100.6MB → 截断 897 nodes → f32 dlc 100.8MB → int8 25.7MB；
  截断点是 `model.blocks.17/911`（`model.norm_trunkfinal/scale` 的第一个输入）。

- **nbt 系模型（b18/b28/kata9x9/M2，version 14）的 sidecar 与拆分（2026-12-05）**：
  这一族的官方权重文件与标准 KataGo 格式有四处不同，`loadNNHeadWeights` 和
  `make_stub.py` 都已适配（commit `4573978e` / `c72fa9a0` / `7b3dee47` / `d292c2b0`）：
  1. **没有 `ginputw` 块** —— 主干内部自己做全局投影，CPU 头也用不到它
     （拆分导出时 `gEmbedInputIdx=-1`，`computeGlobalEmbedding` 根本不会被调用）。
     解析器按**字节**扫 `ginputw` / `trunk/norm` / `model.norm_trunkfinal`，取先出现的那个；
     注意 `c.line()` 已经越过了换行，所以搜索**不能带前导 `\n`**（`7b3dee47` 修的就是这个，
     否则每个 nbt sidecar 都报"标记缺失"，拆分静默失效）。
  2. **`trunk/norm` / `trunk/actv` 叫 `model.norm_trunkfinal` / `model.act_trunkfinal`**，
     而且位于主干块**之后**（离 dims 可能有 100MB+），不能用 32 行窗口扫。
  3. **所有头部层名不同**（架构完全一致，只是名字换了）。`mapLayerName()` 里有 18 条别名：
     `model.policy_head.conv1p`→`p1/intermediate_conv/w`、`conv1g`→`g1/w`、`biasg`→`g1/norm`、
     `linear_g`→`matmulg2w`、`bias2`→`p1/norm`、`conv2p`→`p2/w`、`linear_pass`→`matmulpass`、
     `model.value_head.conv1`→`v1/w`、`bias1`→`v1/norm`、`linear2`→`v2/w`、`bias2`→`v2/b`、
     `linear_valuehead`→`v3/w`、`bias_valuehead`→`v3/b`、`linear_miscvaluehead`→`sv3/w`、
     `bias_miscvaluehead`→`sv3/b`、`conv_ownership`→`vownership/w`。
     权重形状逐一对过：`linear_g` [144,48]=cP1×3、`linear2` [144,128]=cV1×3，与标准的
     `matmulg2w`/`v2/w` 完全一致。注意 `conv2p`/`linear_pass` 是 **2 通道**（base+optimism），
     CPU 头只取 base 通道。
  4. **激活是 MISH 不是 ReLU**（sidecar 里有 `ACTIVATION_MISH` 标记行）。`bnRelu` 与 value 头
     的 `v2` 激活都会按 `NNHeadWeights::useMish` 切到 `mishScalar(x)=x*tanh(softplus(x))`。
     **这是"选点/胜率全错"的根因**：修之前空盘首着给边线，完整模型给角落。
  - 侧车产物：`make_stub.py official.bin.gz out.bin.gz`（无 ginputw 时自动省略该块）。
  - 拆分 `.dlc` 产物：`export_trunk_onnx.py --trunk-output <norm前的张量>` →
    `snpe-onnx-to-dlc`（NCHW 声明，SNPE 会转成 NHWC，实测 `1,19,19,C`）→
    `snpe-dlc-quant --input_list <NHWC校准>` → 存根与 `.dlc` 同名配对（`_dsplit` 后缀）。
  - 引擎侧：`snpebackend.cpp` 识别完整模型存根（第 5 行 `trunk`）→
    `createComputeHandle` 里 `loadNNHeadWeights` → `getOutput` 里唯一输出且元素数 =
    `area*cTrunk` 就走 `computeNNHead`（`computeNNHead` 内部会把 NHWC 转 CHW）。
  - **CLI 验证方法**（测试机，不走 App）：
    ```
    # 1) 必须把 APK 的 native lib 目录放进 LD_LIBRARY_PATH，否则 DlContainer_OpenBuffer FAIL
    APKLIB=$(ls -d /data/app/*/net.kir.baduk_ai*/lib/arm64)
    # 2) DSP 端 skel 版本要和宿主 SNPE 匹配：系统 /vendor/lib/rfsa/adsp 里的是旧版，
    #    要把 QNN SDK 的 hexagon-v73/unsigned/libSnpeHtpV73Skel.so 放进 ADSP_LIBRARY_PATH
    LD_LIBRARY_PATH="$PWD:$APKLIB:/vendor/lib64:/system/vendor/lib64" \
    ADSP_LIBRARY_PATH="$PWD:$APKLIB:/vendor/lib64" \
    KATAGO_NO_DELEGATE=1 ./katago gtp -model xxx.bin.gz -config gtp.cfg
    # 期望日志：
    #   SNPE: full-model sidecar (split mode): name=... ver=10008 ...
    #   SNPE: split model detected, head weights loaded: cTrunk=384 cP1=48 ...
    #   SNPE: split model, head computed on CPU (cTrunk=384)
    ```
  - **设备端 CLI 环境（2026-12-06 实测，K90 PM）**：App 里的引擎跑得通、CLI 却段错误，
    差别全在环境。**最可靠的办法是直接读正在运行的引擎进程**：
    ```
    # 找到引擎进程（App 跑分析时才有）
    for p in /proc/[0-9]*; do tr '\0' ' ' < $p/cmdline 2>/dev/null | grep -q katago && echo $p; done
    tr '\0' '\n' < /proc/<pid>/environ | grep -E 'LD_LIBRARY_PATH|ADSP'
    ```
    K90 PM 实测到的两行（**照抄即可**）：
    ```
    LD_LIBRARY_PATH=<APKLIB>:/data/data/net.kir.baduk_ai/files/app/hexagon:/vendor/lib64:/system/vendor/lib64
    ADSP_LIBRARY_PATH=<APKLIB>;/data/data/.../app/hexagon;/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp
    ```
    两个坑：
    1. **`ADSP_LIBRARY_PATH` 用分号 `;` 分隔，`LD_LIBRARY_PATH` 用冒号 `:`** —— 混用会导致
       SNPE 找不到 skel（`Failed to load skel, error: 1002` → `QnnBackend_DeviceCreate()
       failed` → 段错误）。脚本里写 `su ... -c "A=B;C=D cmd"` 还会被 shell 当成分号断句，
       要把路径放进脚本文件的变量里。
    2. **`files/app/hexagon/` 才是 skel 目录**（191MB，`libQnnHtpV68~V81Skel.so`）。SNPE 2.51
       内部走 QNN，要的是 **Qnn**Htp skel，不是 SnpeHtp skel —— 推错文件会报
       `Undefined symbol snpe_2_51_0_skel_handle_invoke_uri`（系统 vendor 里的是旧版）。
    其它踩过的：
    - `/sdcard` 是 `noexec`，二进制要放 `/data/local/tmp` 或 app 自己的 files 目录
    - `export LD_LIBRARY_PATH` 之后，脚本里的 `printf`/`grep` 会被 vendor libc++ 弄坏
      （`cannot locate symbol _ZNSt3__113__hash_memoryEPKvm`）—— 引擎自身有
      `pinSystemLibcxx()` 兜底，shell 工具没有；要么内联设置，要么用完立刻 `unset`
    - 模型放 `/sdcard` 时 app uid 读不到，放 `/data/data/<pkg>/files/` 下并 chown
    - 早前用 `su <appuid>` 走 `/storage/emulated/0/Android/data/...` 会因 FUSE 改写属主失败
  - 中间量对拍：`KATAGO_HEAD_DBG=<file>` 会落盘 T/P1/G1/GP/V1/VP/POL（每块 = 8字节tag +
    int64 元素数 + float32 数据），用来定位是哪一层算错。

- **拆分方案（储备优化）**：`scripts/export_trunk_onnx.py` 把 ONNX 截断到 trunk 输出（p1/g1/v1 共用张量，如 `trunk/tip/mask/285`），int8 量化后与带头部权重的 `.bin.gz` 存根配对；引擎 split 路径（`litertbackend hasHead` / `computeNNHead`，`KATAGO_HEAD_DUMP` 可导出 trunk 特征调试）在 NPU 跑 trunk、C++ float32 算头——原版结构，价值头完全不经过量化。

**打包产物**：APK 见 GitHub Release 与 `newfolder\katago-npu-android\`（repack 见 `scripts/repack_apk.py`，同时替换 `libkatago.so` 与 `libkatago_without_snpe.so` 两个槽位；`libtensorflowlite.so` 保留原版——`libimgToSgf.so`/`libleelaz.so` 对它带版本节点依赖，C-API 运行时改为部署在 App 的 `files/app/libtensorflowlite.so`，litertbackend 的回退搜索会找到它）。

   剩余选项：①QNN 后端链路测试（qnn-onnx-converter→context binary→qnn-net-run，
   验证是否 SNPE 前端特有）②向 BadukAI(aki65) 索取 ONNX/导出配方（唯一能看见
   "看不见差异"的途径）③接受9.8（int8 percentile25.3 v/s 已≥官方24.5）。   下一步选项：①拿到 QAIRT2.39 重转验证（决定性）②向 BadukAI/社区要转换配方或 ONNX
   ③接受现状（fp16=9.4；int8 percentile 已25.3 v/s ≥ 官方24.5）④继续结构挖掘。

   **修复路线**（rope，数学等价可证）：interleaved rope 对 (2i,2i+1) 用角θ_i
   ⟺ 先做固定的 even-odd 置换 x'=[evens,odds] 再做 split-half rope（split 对
   (i,i+d/2) 同样用θ_i，Q/K 同置换则 QKᵀ 不变）——把置換折进 Q/K 投影权重行
   （W·Pᵀ），导出 split-half 形态 → 过融合 pass → 单个 RotaryEmbedding op。
   需要数值对拍（ORT 随机输入 allclose）后才能用。投影层 FC→Conv2d 是第二步。

   fp16 生产配方（已验证）：`snpe-onnx-to-dlc --float_bitwidth16
   --optimization_pass_mode ir_optimizer_disable --out_node <5个输出>`，
   官方元数据对照全同（`optimization_pass_mode` 是隐藏参数，help 里没有）。
1. **dlc 的 float32 I/O + int8 内部**（2026-11-29 凌晨实测，路线走通一半后卡住）：
   - 已验证可行的部分：`snpe-dlc-quant --dump_encoding_json` 导出编码 → 删8个
     I/O 张量编码 → `qairt-converter --quantization_overrides` →
     `snpe-dlc-quant --override_params --float_fallback`（不带 input_list）。
     产物 `b11_fio.dlc` 的 I/O 确实是 `Float_32`、内部4534个 `uFxp_8` ✓。
   - 卡住的点：**HTP 校验拒绝 `RmsNorm`（error1002 "Layer parameter value is
     invalid"）**，因为 float32 边界沿输入前处理链（InputMask/sum、biasshift、
     conv_spatial…）传播，RmsNorm 的输入成了 float32。
   - 尝试过且失败的映射修复：编码 dump 用量化器内部张量名（带 `/42_fc`、`/0`
     后缀），转换器按图张量名查——按节点名重命名（fio3：1910 float，更糟）、
     按张量名剥后缀（未完成验证）都对不齐；`212` 个 float 节点的张量名**精确
     命中 JSON 却仍 float**（float_fallback 的边界传播规则压过了编码）。
   - **结论倾向**：SNPE 侧没有 tflite 那种原生 float-I/O 支持
     （`--act_bitwidth32` 直接报错 only8 or16），override/fallback 路线被
     转换器的传播语义挡住。**dlc 要 ±362 komi 的现实答案是 act16**
     （uFxp_16，实测 KL0.043 / ±362 @0.011目 / 约半速）；float32 I/O 是
     tflite 路径的固有优势。若要继续攻 dlc float-I/O，下一抓手是搞清
     float_fallback 的边界传播规则（或给 RmsNorm 前插 Quantize 屏障）。
   - 产物（可复用）：`b11_ns_enc2/3/4.json`（编码各版本）、`b11_fio{,2,3}.dlc`、
     `b11_ns.dlc`（未简化 float 图）、`b11_ns_q.dlc`（未简化正常量化，**HTP 可跑**）。

2. **humanv0 第4输入 `InputMeta`**（sgf 元数据，192维）：`b18c384nbt-humanv0.bin.gz`
   的 ONNX 有 `model.sgf_metadata_encoder`，qairt-converter 报
   `Node model.sgf_metadata_encoder.mul1: 'InputMeta'`。原版引擎能直接加载该权重
   （未量化），需查反汇编确认原版如何喂第4输入（`katago_full_disasm.txt` 中
   `InputMeta`/`sgf_metadata` 字符串计数为0——可能在字符串段外或名字被裁剪，
   需换法查），再给引擎加第4输入支持。
3. **9×9 单独处理**：`kata9x9-b18c384nbt-20231025.bin.gz` → dumponnx `-nn-x-len 9
   -nn-y-len 9` → board=9 的 dlc/tflite；且9×9 运行时**不能**开
   `gtpForceMaxNNSize`（会把9×9 pad 到19×19 图），需要独立配置或自动检测。
4. **50×50 大棋盘引擎**（2026-11-29 凌晨：**引擎已编好并验证**）：
   `build-android/arm64-v8a-big/libkatago.so`（`-DUSE_BIGGER_BOARDS_EXPENSIVE=1`，
   `EXTRA_CMAKE_ARGS` 由 build-android.sh 新增支持），设备实测
   `boardsize 9/13/19/21/30/50` 全接受、51 拒绝（`MAX_LEN is 50`）✓；
   宿主导出工具 `build-onnx-big/katago.exe`（`USE_ONNX_EXPORT=ON` + 同 flag，
   需 vcvars64 + zlib.dll）也已编好。`M2-b28c512nbt` 已按50×50 导出
   （`M2_50.onnx`278MB → `M2_50_f32.dlc`279MB → stub `M2_50.bin.gz`），
   **剩余：设备自弈校准 → int8 → 空50/21路金标准 → 大棋盘引擎实测对局**。
   原版 BadukAI 的大棋盘引擎 `libkatago_large_boards_cpu.so`（7871400字节）
   在 APK lib 目录，尚无其反汇编（`katago_full_disasm.txt` 是主库的）。

5. **打包交付**：编译完引擎后，引擎 + 完整运行库放到
   `D:\DS\go\新建文件夹\katago-npu-android`，尽可能覆盖高通机型，
   **最低从骁龙888（Hexagon v68）开始**——stub 需 v68/v69/v73/v75/v79/v81/v85
   全套 + 对应 skel + libSNPE/libSnpeHtpPrepare/libcdsprpc 等 FastRPC 依赖。
6. **棋盘尺寸切换的正确性验证**（用户提出，必须实测）：加速图是固定19×19，
   小棋盘靠 `gtpForceMaxNNSize=true` 填充进图——**要验证的不是"能不能开"，而是
   "分析选点是否越界"**：显示9路棋盘时，引擎/权重是否仍按19路分析、给出的选点
   是否落在9路之外（如 D16）。验收标准三条：
   (a) `boardsize9` 被接受；(b) 每手 `genmove` 都在 A1..H9/J9 内（KataGo 跳过 I 列）；
   (c) `kata-raw-nn` 的 policy 在盘外区域概率≈0（mask 生效）。
   `boardsize>19` 直接被 `Board::MAX_LEN=19` 拒绝——超过19路必须走第4项的大棋盘引擎。
7. **小棋盘上 int8 校准退化**（第6项实测的新发现）：9路填充输入喂 int8 dlc，
   policy 内部7×7 **完全相同（bit-exact 常数）**——校准数据全是19×19 满盘，
   OOD 的填充输入让中间激活饱和。对照：同一输入 f32 dlc 有结构（distinct=42），
   但其峰值落在盘外墙区（19×19 训练的模型看到角落孤岛本身就是 OOD），
   被 mask 挡掉后盘内质量也一般。**功能正确**（genmove 全在界内、policy 打印
   就是9×9 网格、盘外≈0），**但分析质量降级**。修法：校准集掺入小棋盘填充样本
   （`boardsize9` 自弈 + `KATAGO_DUMP_INPUTS`，即 dump9 那套），让 int8 覆盖
   OOD 激活范围；f32 的盘外峰值属于模型本身 OOD，无解但被 mask 无害。
   **（用户决定：小棋盘切换先记录、暂停推进。）** 相关已知事实：
   - folder2 有9×9 专用权重 `kata9x9-b18c384nbt-20231025.bin.gz`（待办3），
     比拿19×19 权重填充更对路——9×9 专用权重的图本身就是9×9，
     不需要填充，但 `gtpForceMaxNNSize` 与它的交互未验证；
   -13×13 没有专用权重，只能走19×19 填充（同第7项的 OOD 退化问题）；
   - `gtpForceMaxNNSize` 的确切语义还没在源码里定位到
     （`grep gtpForceMaxNNSize cpp/*.cpp` 无命中，可能宏名不同）。





## SNPE 版本不匹配（2026-12-20）

**症状**：`SNPE: DlContainer_OpenBuffer -> FAIL` → `SNPE load failed` → 回退 Eigen。

**根因**：`libSNPE.so` 版本与 DLC 生成时的 `snpe-tensorflow-to-dlc` 版本不匹配。

| 库 | 大小 | 结果 |
|---|---|---|
| `bench/snpe/libSNPE.so` | 18.5 MB（SNPE 2.39） | FAIL |
| `kata7/snpe251/libSNPE.so` | 27.5 MB（SNPE 2.51） | OK |

**正确配置**：
```sh
LD_LIBRARY_PATH=/data/local/tmp/kata7/snpe251:/data/local/tmp/bench/hexagon:/system/lib64:/vendor/lib64
ADSP_LIBRARY_PATH=/data/local/tmp/bench/hexagon:/vendor/lib/rfsa/adsp:/vendor/dsp/cdsp
```

`14001: Failed to parse platform config` 也是同一根因，不是缺 `sodId` 系统属性。

## 官方存根格式不兼容（2026-12-20）

官方 release 的 `.bin.gz` 是完整模型格式，但行结构与我们的引擎不同：

| 行 | 官方 | 我们的引擎 |
|---|---|---|
| 0-3 | name / version / inCh / globCh | 同 |
| 4-10 | postProcessParams（7 行浮点） | **trunk** |
| 11 | trunk | 18（块数） |
| 18 | `model.linear_global` | `ginputw` |

**修正三步**：
1. 删掉第 4-10 行（7 行 postProcessParams）
2. `model.linear_global` → `ginputw`（格式相同）
3. 尾部追加 `SNPE_OUTPUT_LAYERS=<节点名,逗号分隔>`

**注意：`SNPE_OUTPUT_LAYERS` 必须填 NODE 名，不能填 tensor 名**（tensor 名报 error 204）。

官方 DLC 的节点名是 `PartitionedCall/OutputOp*`；
我们自己的完整图 DLC 节点名是：

```
model.policy_head.conv2p
model.policy_head.linear_pass
model.value_head.linear_valuehead
model.value_head.linear_miscvaluehead
model.value_head.conv_ownership
```

查节点名：`qairt-dlc-info -i <dlc>`，找 `APP_READ` 那些行的第 2 列。

## HTP 只支持 8-bit 权重 + 8-bit 激活（2026-12-20）

实测 b60 的两种 16-bit 尝试都失败：
- `--act_bitwidth 16` → `No backend could validate Op=InputSpatial_converted_QNN_DATATYPE_UFIXED_POINT_16`
- `--weights_bitwidth 16` → `No backend could validate Op=conv1 Type=Conv2d`

16-bit 只能在 CPU（Eigen）上跑（165 nnEvals/s），DSP 上不可用。

## 官方 b40/b60 的位置（2026-12-20）

`https://github.com/aki65/aki65.github.io/releases`（共 150 个版本，15 页）：

| 模型 | 版本 | 文件 |
|---|---|---|
| b40 | v1.17.1 | `kata1-b40c256-s11101799168-d2715431527.tflite`（197 MB） |
| b60 | v1.15.0 | `kata1-b60c320-s5830413056-d2821299197.tflite`（117 MB） |

官方 b40/b60 也是 **tap-split 结构**（输出只有 1 个 trunk，head 在 CPU），不是完整图。

## 运行目录必须有 hexagon/ 子目录（2026-12-20）

**症状**：
```
No backend could validate Op=model.conv_spatial Type=Conv2d error code=3110
SNPE: Build -> FAIL
```

**根因**：引擎不只看 `ADSP_LIBRARY_PATH`，**还会从 cwd（当前工作目录）找 `hexagon/` 子目录**。
目录里没有 `hexagon/`，skel 加载失败。

| 目录 | cwd 下有 hexagon/ | 结果 |
|---|---|---|
| `/data/local/tmp/bench/` | 有 | `Build -> OK` |
| `/data/local/tmp/n1/` | 没有 | `Build -> FAIL` |

**这不是模型问题，也不是环境问题** —— 同一个 DLC、同一个 bin.gz，换目录结果不同。

**解法**：
```sh
ln -s /data/local/tmp/bench/hexagon <运行目录>/hexagon
```

加完软链接后立即 `Build -> OK`。

**排查要点**：换目录测试时，先确认新目录有 `hexagon/`。
不要误判成「环境炸了」或「DLC 无法重新 build」。
