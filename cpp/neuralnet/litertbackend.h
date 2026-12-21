#ifndef NEURALNET_LITERTBACKEND_H_
#define NEURALNET_LITERTBACKEND_H_

#include "../neuralnet/nninterface.h"
#include "nnhead.h"

#ifdef USE_LITERT_BACKEND

#include <memory>
#include <string>
#include <vector>

// 这个后端以前是「LiteRT C API + libLiteRtDispatch_Qualcomm.so」。现在改成
// 「原生 TensorFlow Lite（libtensorflowlite.so）+ libQnnTFLiteDelegate.so」，
// 与 BadukAI / 阿Q 同构。宏名沿用 USE_LITERT_BACKEND，它只用于选中本文件。
//
// 为什么彻底不用 LiteRT：
//   1. 一个进程里只能有一个 TFLite 运行时。libLiteRt.so 是 DT_NEEDED 链进来的、
//      自带 207 个全局 TfLite*，再 dlopen 一份原生 libtensorflowlite.so 就会
//      符号互相打岔 → segfault；bionic 不支持 RTLD_DEEPBIND，无法隔离。
//   2. LiteRT 的 dispatch/compiler 插件各有一个 ABI 坑，两个版本都在这台机器上
//      加载失败并把引擎带崩：2.2.0 的 libLiteRtCompilerPlugin_Qualcomm.so 引用
//      新版 Android 已移除的 android::base::MappedFile::Create；2.3.2 的引用
//      android::BBinder::setTransactionCodeMap（旧设备上没有）。
//   3. QnnTFLiteDelegate 自己实现 TfLiteDelegate 接口，不 import 任何 TFLite
//      符号（未定义 TfLite* 符号数 = 0），所以耦合点只有 TfLiteDelegate 结构体
//      ABI。原生 TFLite 2.12.0 / 2.14.0 / 2.15.0 / 2.16.1 实测都能 191/191
//      全量委托、0.851-0.869 ms/次（SM8550 / 20b）。
//
// 所以只 dlopen 原生 libtensorflowlite.so 拿 TFLite C API，建 interpreter 时挂
// QNN delegate。库全部运行时加载，编译期零外部依赖。

namespace NeuralNetLiteRT {

// 张量元素类型。取值与 TFLite 的 TfLiteType 一致（float32=1 / uint8=3 / int8=9），
// 量化转换逻辑只关心这三类。原来直接用 kLiteRtElementType*，数值不变。
enum TfElementType {
  kElemNone = 0,
  kElemFloat32 = 1,
  kElemUInt8 = 3,
  kElemInt8 = 9,
};

// Every exported KataGo graph emits a single default signature.
constexpr const char* kDefaultSignatureName = "serving_default";

// Normalized output layout in floats, shared by all backends:
//   [0, 362)     policy (361 board points + pass)
//   [362, 724)   optimistic policy (same shape)
//   [724, 727)   value (3)
//   [727, 733)   scoreValue (6)
//   [733, 1094)  ownership (361)
constexpr int kRawOutputs = 1094;
constexpr int kPolicyOffset = 0;
constexpr int kOptimisticPolicyOffset = 362;
constexpr int kValueOffset = 724;
constexpr int kScoreOffset = 727;
constexpr int kOwnershipOffset = 733;

struct LoadedModel {
  ModelDesc desc;
  std::string graphPath;       // sibling .tflite
  std::string descriptorPath;  // the .bin.gz stub that was passed in

  int numValueChannels = 3;
    int numScoreValueChannels = 6;
    int numPolicyChannels = 1;

    // Nonzero when the descriptor was recovered from the leading fields of a sidecar
    // rather than by the full ModelDesc parser. Holds the version the file declares,
    // which may be newer than this engine implements.
    int sidecarVersion = 0;
    // Why the sidecar path was taken, or which values were defaulted. Logged once at
    // context creation; empty when the descriptor parsed normally.
    std::string loadNote;

  // Export convention, probed from the actual tensor names rather than from
  // modelVersion: the descriptors we target (10008, 40017) carry version
  // fields upstream rejects, so the version number cannot select the layout.
  bool pytorchLayout = false;
  std::vector<std::string> inputNames;
  std::vector<std::string> outputNames;
};

struct ComputeContext {
  std::string acceleratorName;  // resolved at create time, for the log

  // 执行层：tfApi 是 dlopen 原生 libtensorflowlite.so 后 dlsym 出来的函数表
  // （见 cpp 里的 TfApi）；其余是 TfLiteModel / TfLiteInterpreter /
  // TfLiteDelegate 的不透明指针。
  void* tfApi = nullptr;      // TfApi*
  void* tfModel = nullptr;    // TfLiteModel*
  void* tfInterp = nullptr;   // TfLiteInterpreter*（创建期校验用；运行走每线程那份）
  void* tfDelegate = nullptr; // TfLiteDelegate*
  void* tfLib = nullptr;      // dlopen 原生 libtensorflowlite.so 的句柄

  // 重建每线程 delegate/解释器所需的参数（delegate 本体是每线程一份，见
  // makeThreadInterp）。
  std::vector<std::string> delKeys;
  std::vector<std::string> delVals;
  int execKind = 2;   // 0=纯CPU 1=NNAPI 2=QNN delegate
  int tfThreads = 4;
  bool perThread = false;   // 每线程解释器创建成功（getOutput 就不用全局锁）
  std::string qnnCacheBase; // 每线程 cache_dir 的公共前缀

  // 可选的免掩码快图（<base>_maskless.tflite）。满盘时主图里 43 个掩码乘法全是
  // 恒等变换（mask 全 1），跳过它们 invoke 0.95 -> 0.81ms；小棋盘仍走主图，
  // 数值逐位一致。文件不存在就保持单图行为。
  void* tfModelFast = nullptr;   // TfLiteModel*
  void* tfInterpFast = nullptr;  // TfLiteInterpreter*


  // Board size is not in ModelDesc: the engine passes it in per context, so the
  // context owns it and handles read it back from there.
  int nnXLen = 0;
  int nnYLen = 0;

  // Resolved from the graph's real tensor names at create time. createComputeContext
    // receives a const LoadedModel, so these cannot be stored back on it.
    std::vector<std::string> inputNames;
    std::vector<std::string> outputNames;
    bool pytorchLayout = false;

    // Channel counts read off the graph's real tensor shapes. The sidecar descriptor does
    // not carry them, and the counts decide how packRaw splits the policy tensor, so they
    // come from the graph rather than from a guess.
    int numPolicyChannels = 1;
    int numValueChannels = 3;
    int numScoreValueChannels = 6;
    int numOwnershipChannels = 1;
  };

// One tensor buffer plus, when the buffer is host-addressable, where its bytes
// live. For buffers the accelerator owns (AHWB / FastRPC), `host` is a mapping
// kept locked for the handle's lifetime so getOutput can memcpy in and out.
// 一个张量的 host 侧视图。TFLite 的 interpreter 张量内存本来就是 host 可寻址的，
// 所以这里只是 {指针, 字节数, 元素类型, 量化参数} 的打包。
struct BufferSlot {
  void* host = nullptr;
  size_t size = 0;
  bool locked = false;
  // Element type of the tensor this slot serves. int8 tensors need the input
  // quantized on the way in and the output dequantized on the way out.
  TfElementType elementType = kElemNone;
  float scale = 1.0f;
  int64_t zeroPoint = 0;
  bool perTensorQuantized = false;
  // Tensor name from the flatbuffer. Two graph inputs can both be 1 element
  // (mask_sum_hw_sqrt and inv_mask_sum_hw), so element count alone cannot tell
  // them apart and they must not be zeroed.
  std::string name;
  // Tensor shape (from TfLiteTensorNumDims/TfLiteTensorDim). Used to detect
  // NHWC vs NCHW: QNN's TFLite delegate requires NHWC, so the engine must
  // feed NHWC when the graph expects it.
  int dims[4] = {0, 0, 0, 0};
  int numDims = 0;
};

struct ComputeHandle {
  ComputeContext* context = nullptr;

  // 本线程自己的解释器 + delegate。有了它们，getOutput 的「写输入→Invoke→读输出」
  // 就只碰自己的张量内存，全局锁可以整个去掉，NPU 推断与 CPU 头部跨线程重叠。
  void* interp = nullptr;      // TfLiteInterpreter*
  void* interpFast = nullptr;  // TfLiteInterpreter*（可选无 mask 快图）
  void* delegate = nullptr;    // TfLiteDelegate*（本线程私有）
  bool ownInterp = false;      // 创建成功；false 时退回共享解释器 + 锁

  int nnXLen = 0;
  int nnYLen = 0;
  int numSpatialFeatures = 0;
  int numGlobalFeatures = 0;
  bool useNHWC = true;

  // Which graph input carries which tensor. The export order is not stable across
  // converters: a TFLite graph converted from a Keras/quantized export can carry extra
  // inputs (a padded global tensor, mask normalisation scalars) ahead of the spatial one,
  // so inputs are matched by element count rather than by position. -1 when absent.
  int spatialInputIdx = -1;
  int gEmbedInputIdx = -1;   // 全局嵌入输入（.tflite 的 in0，cTrunk 个 float）
  int globalInputIdx = -1;
  // Mask-normalisation scalars the export leaves as graph inputs. Zeroing them
  // makes the graph divide by zero and the trunk comes out wrong (measured:
  // cos vs reference 0.47 with zeros vs 0.85 with the real values).
  int maskInputIdx = -1;      // InputMask：官方导出单列，等于 spatial 第 0 通道
  int maskSqrtInputIdx = -1;
  int invMaskInputIdx = -1;

  bool pytorchLayout = false;
  int numPolicyChannels = 1;
  std::vector<std::string> outputNames;

  std::vector<BufferSlot> inputs;
  std::vector<BufferSlot> outputs;
  // 快图的槽位。getOutput 里按当前棋盘是否满盘在两组之间 O(1) swap——
  // 写入/读取代码完全不用知道有两套图。绑定时按张量名校验，对不上就禁用快图。
  std::vector<BufferSlot> inputsFast;
  std::vector<BufferSlot> outputsFast;
  bool hasFastModel = false;   // 快图已加载且 I/O 张量名校验通过
  bool fastActive = false;     // 当前这轮是否正在用快图

  // Host-side scratch, sized once at handle creation.
  std::vector<float> raw;     // kRawOutputs
  std::vector<float> policy;  // nnXLen * nnYLen
  // One float vector per graph output, in graph order, after dtype conversion.
  // Keeping the graph's own tensor boundaries is what lets packRaw tell the
  // policy tensor from the value tensor.
  std::vector<std::vector<float>> outputTensors;
  bool dumpedOutputs = false;

  // 拆分式导出（主干在 .tflite、头在 .bin.gz）才用得上：图只有 1 个输出时，
  // 主干跑完还要在 CPU 上补算 policy/value/score/ownership。完整 5 头图 hasHead 为 false。
  bool hasHead = false;
  kago::NNHeadWeights headWeights;
};

struct InputBuffers {};

void globalInitialize();
void globalCleanup();
void printDevices();
std::string getRuntimeBackendDetail(ConfigParser& cfg);
NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg);
int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread);

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256);
void freeLoadedModel(LoadedModel* loadedModel);
const ModelDesc& getModelDesc(const LoadedModel* loadedModel);

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                    const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                    const LoadedModel* loadedModel, ConfigParser& cfg);
void freeComputeContext(ComputeContext* computeContext);

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx);
void freeComputeHandle(ComputeHandle* computeHandle);

bool isUsingFP16(const ComputeHandle* computeHandle);
bool setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup);
NeuralNet::WarmupConfig getWarmupConfig(const ComputeHandle* computeHandle);

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen);
void freeInputBuffers(InputBuffers* buffers);

void getOutput(ComputeHandle* computeHandle, InputBuffers* buffers, int numBatchEltsFilled,
               NNResultBuf** inputBufs, std::vector<NNOutput*>& outputs);

}  // namespace NeuralNetLiteRT

#endif  // USE_LITERT_BACKEND
#endif  // NEURALNET_LITERTBACKEND_H_