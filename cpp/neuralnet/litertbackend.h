#ifndef NEURALNET_LITERTBACKEND_H_
#define NEURALNET_LITERTBACKEND_H_

#include "../neuralnet/nninterface.h"
#include "nnhead.h"

#ifdef USE_LITERT_BACKEND

#include <memory>
#include <string>
#include <vector>

// LiteRT C API (litert/c/*.h).
//
// Deliberately NOT the C++ API (litert/cc/*.h): those wrappers pull in absl
// (status, statusor, span, strings) and flatbuffers, which would add roughly a
// hundred build targets and a configure-time git clone to every build. The C
// headers are self-contained (libc plus EGL/GLES type declarations), so this
// backend has zero external dependencies and links straight against
// libLiteRt.so, which exports 694 LiteRt* symbols.
//
// libLiteRt.so is Apache-2.0 and ships inside the APK. The Qualcomm dispatch
// library is dlopen'd by libLiteRt at runtime from the directory named by
// kLiteRtEnvOptionTagDispatchLibraryDir; it is SoC specific
// (v69/v73/v75/v79/v81) and is chosen at deploy time via LITERT_DISPATCH_LIB_DIR.
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_tensor_buffer_types.h"

namespace NeuralNetLiteRT {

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
  LiteRtEnvironment env = nullptr;
  LiteRtModel model = nullptr;
  LiteRtOptions options = nullptr;
  LiteRtCompiledModel compiled = nullptr;
  std::string acceleratorName;  // resolved at create time, for the log
  int signatureIndex = 0;

  // 执行层。libLiteRt.so 内部就是 TFLite 运行时，并导出了完整的 TFLite C API
  // （TfLiteModelCreateFromFile / TfLiteInterpreterOptionsAddDelegate / Invoke ...），
  // 所以可以挂 QnnTFLiteDelegate 这条通路。而 LiteRT 自己的 accelerator/dispatch：
  //   - 每次 invoke 都重新 QnnMem_register/deRegister 张量缓冲
  //   - 没有任何 QNN 调优旋钮（Lrt*QualcommOptions 只存在于头文件，发布的
  //     libLiteRt.so / libLiteRtDispatch_Qualcomm.so 都不导出）
  // 实测同一份 20b.tflite：dispatch 17ms/次，delegate 0.85ms/次。
  // KATAGO_EXEC=litert 可回退到 dispatch 通路做对照。
  void* tfApi = nullptr;      // TfApi*
  void* tfModel = nullptr;    // TfLiteModel*
  void* tfInterp = nullptr;   // TfLiteInterpreter*
  void* tfDelegate = nullptr; // TfLiteDelegate*
  bool useTfExec = false;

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
struct BufferSlot {
  LiteRtTensorBuffer buffer = nullptr;
  void* host = nullptr;
  size_t size = 0;
  bool locked = false;
  // Element type of the tensor this slot serves. int8 tensors need the input
  // quantized on the way in and the output dequantized on the way out.
  LiteRtElementType elementType = kLiteRtElementTypeNone;
  float scale = 1.0f;
  int64_t zeroPoint = 0;
  bool perTensorQuantized = false;
  // Tensor name from the flatbuffer. Two graph inputs can both be 1 element
  // (mask_sum_hw_sqrt and inv_mask_sum_hw), so element count alone cannot tell
  // them apart and they must not be zeroed.
  std::string name;
};

struct ComputeHandle {
  ComputeContext* context = nullptr;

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

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen);
void freeInputBuffers(InputBuffers* buffers);

void getOutput(ComputeHandle* computeHandle, InputBuffers* buffers, int numBatchEltsFilled,
               NNResultBuf** inputBufs, std::vector<NNOutput*>& outputs);

}  // namespace NeuralNetLiteRT

#endif  // USE_LITERT_BACKEND
#endif  // NEURALNET_LITERTBACKEND_H_