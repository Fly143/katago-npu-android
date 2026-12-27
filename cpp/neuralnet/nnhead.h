#pragma once

#include <string>
#include <vector>

namespace kago {

// 拆分式模型的头权重。
//
// 背景：有些转换工具（如 BadukAI）会把 int8 量化后的主干放进 .tflite，而把 float32 的
// 头留在 .bin.gz 里。这类模型的 .tflite 只有 1 个输出（主干特征图），引擎必须自己算头。
// 完整 5 头图（policy/pass/value/score/ownership 直接作为 tflite 输出）不走这里。
//
// 格式来源：KataGo 官方 python/export_model_pytorch.py 定义的 .bin.gz 语法，
// TF 风格层名。每层的形状都写在文本里，按语法逐层切分即可，见 nnhead.cpp。
struct NNHeadWeights {
  int cTrunk = 0;       // 主干通道数，通常是 256
  int cP1 = 0;          // policy head 中间通道，48
  int cV1 = 0;          // value head 中间通道，48
  int cV2 = 0;          // value head 全连接宽度，112
  int numScore = 0;     // sv3 输出通道，4 或 6
  int numValue = 0;     // v3 输出通道，3
  int numPass = 0;      // gpoolToPass 输出通道，1
  float epsilon = 1e-20f;
  bool valid = false;

  // 主干末端（trunk/norm + trunk/actv）。
  // .tflite 的输出是最后一个卷积的 bias-add，还没过这一步；头必须吃它的输出。
  // 这两层就在 .bin.gz 里紧跟在 ginputw 之后。
  bool hasTrunkNorm = false;
  // nbt（b18/b28）的头部/主干激活是 MISH 而不是 ReLU；sidecar 里的
  // ACTIVATION_MISH 标记会置起它，bnRelu 据此切换。
  bool useMish = false;
  // Taps are already activated in-graph (official b18 design: the g/v tap
  // tensors carry post-mish values). The CPU tail then only normalises+masks
  // them instead of applying the activation a second time. Declared by the
  // stub marker line TAP_POST_ACT.
  bool tapPostAct = false;
  // Per-tap variants of the above (TAP_POST_ACT=p,g,v). The official b18 model
  // activates g and v in-graph but leaves p pre-activation, so the tail needs
  // per-tap control rather than one global flag.
  bool tapPPostAct = false;
  bool tapGPostAct = false;
  bool tapVPostAct = false;
  // tap 已经过了 BN（但还没过激活）。用于「切点在 BN 之后、激活之前」的图：
  // CLE 是等价变换（conv.W *= k 同时 BN.scale /= k），所以 BN **之后**的尺度
  // 不受 CLE 影响，而 BN **之前**的会。value tap 若切在 conv1 输出（BN 前），
  // CLE 会让 tap 整体乘 k（实测 k 中位 0.63），而存根里的 BN 参数是 CLE 前的，
  // CPU 头用错尺度 → value/ownership 全偏。切到 BN 之后即可绕开。
  bool tapVPostNorm = false;
  bool tapPPostNorm = false;
  bool tapGPostNorm = false;
  std::vector<float> trunkMean, trunkStd, trunkBeta;

  // policy head
  std::vector<float> p1Conv;    // (cP1, cTrunk) 1x1
  std::vector<float> g1Conv;    // (cP1, cTrunk) 1x1
  std::vector<float> g1Mean, g1Std, g1Beta;      // cP1
  std::vector<float> gpoolToBias;                // (cP1, 3*cP1)
  std::vector<float> p1Mean, p1Std, p1Beta;      // cP1
  std::vector<float> p2Conv;                     // (1, cP1) 1x1
  std::vector<float> gpoolToPass;                // (numPass, 3*cP1)
  // modelVersion >= 15 的模型（b28）pass 支路是两层：
  //   gpoolToPass (3*cP1 -> numPass) + gpoolToPassBias + act + gpoolToPass2 (numPass -> 2)
  // version < 15（b18）只有单层 gpoolToPass (3*cP1 -> 2)，这两项为空。
  std::vector<float> gpoolToPassBias;            // numPass
  std::vector<float> gpoolToPass2;               // (2, numPass)

  // value head
  std::vector<float> v1Conv;    // (cV1, cTrunk) 1x1
  std::vector<float> v1Mean, v1Std, v1Beta;      // cV1
  std::vector<float> v2Mul;                      // (cV2, 3*cV1)
  std::vector<float> v2Bias;                     // cV2
  std::vector<float> v3Mul;                      // (numValue, cV2)
  std::vector<float> v3Bias;                     // numValue
  std::vector<float> sv3Mul;                     // (numScore, cV2)
  std::vector<float> sv3Bias;                    // numScore
  std::vector<float> vOwnershipConv;             // (1, cV1) 1x1

  // 全局特征通路。导出的 .tflite 把主干开头切成了外部输入：
  //   in0 = globalFeatures(numGlobal) · ginputw   形状 [1, cTrunk]
  // 引擎只写空间输入的话，这条通路整段缺失，主干算出来是错的。
  bool hasGInputW = false;
  std::vector<float> gInputW;   // (cTrunk, numGlobal)，文件顺序 ic 最快
  int numGlobalFeatures = 0;
};

// 从 .bin.gz / .bin 解析头权重。成功返回 true，失败时 err 里写原因。
// 只解析头（文件里 ginputw 之后的部分），主干不在本文件范围内。
bool loadNNHeadWeights(const std::string& path, NNHeadWeights* out, std::string* err);

// 计算头。
//   trunk    : nnY*nnX*cTrunk 个 float，NHWC（索引 = (y*nnX + x)*cTrunk + c）
//   mask     : nnY*nnX 个 float，1.0 = 有效点，0.0 = 无效（ Padding 或盘外）
//   maskSum  : mask 之和，等于有效点数
//   policy   : 至少 nnY*nnX + 1 个 float，前 nnY*nnX 是落子 logits，最后是虚手
//   value    : 至少 3 个 float
//   score    : 至少 6 个 float（模型只有 4 通道时后 2 个填 0）
//   ownership: 至少 nnY*nnX 个 float
void computeNNHead(
  const NNHeadWeights& w,
  int nnX, int nnY,
  const float* trunk,
  const float* mask, float maskSum,
  float* policy,
  float* value,
  float* score,
  float* ownership
);

// 计算头（tap 模式，对应原版 BadukAI/zhizi 的切法）。
//
// 与上面 computeNNHead 的区别：图不再输出主干特征图，而是输出头部第一层卷积之后的
// 三个张量，主干末端的 norm/激活、conv1p、conv1g(+biasg norm)、value conv1 都已在
// 图内算完。这样图边界张量的动态范围只有 ~10，int8 量化步长落在 0.08 级；若在主干
// 原始输出处切图（量程上千），int8 步长会到 ~8，特征被整片压平。
//
//   p1Tap : (nnY*nnX*cP1) NHWC，conv1p 输出（还没加 gpbias、没过 bias2 norm）
//   g1Tap : (nnY*nnX*cP1) NHWC，conv1g 输出且已在图内做过 biasg 的 (scale, bias)，
//           还没过 MISH —— 所以这里只补 MISH + mask，不能再做一遍归一化
//   v1Tap : (nnY*nnX*cV1) NHWC，value conv1 输出（还没过 bias1 norm）
void computeNNHeadTaps(
  const NNHeadWeights& w,
  int nnX, int nnY,
  const float* p1Tap,
  const float* g1Tap,
  const float* v1Tap,
  const float* mask, float maskSum,
  float* policy,
  float* value,
  float* score,
  float* ownership
);

// 全局特征通路：out[oc] = Σ_i global[i] * gInputW[i*cTrunk + oc]
// 导出的 .tflite 把主干开头的 initialMatMul 切成了外部输入，引擎必须自己算这个
// 嵌入再喂回去，否则主干缺一整条通路（对应 eigenbackend 的 initialMatMul +
// addNCBiasInplace）。成功返回 true。
bool computeGlobalEmbedding(
  const NNHeadWeights& w,
  const float* globalFeatures, int nGlobal,
  std::vector<float>* out,
  std::string* err
);

// 供测试与调试：把一份头权重的形状信息打印出来。
std::string describeNNHead(const NNHeadWeights& w);

}  // namespace kago