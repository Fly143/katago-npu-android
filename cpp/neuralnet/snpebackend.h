#include "nnhead.h"
#ifndef NEURALNET_SNPEBACKEND_H_
#define NEURALNET_SNPEBACKEND_H_

#include "../neuralnet/nninterface.h"

#ifdef USE_SNPE_BACKEND

#include <dlfcn.h>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdio.h>
#include <string>
#include <vector>

// The HTP stubs (libSnpeHtpV73Stub.so / libQnnHtpV73Stub.so) declare NEEDED
// libcdsprpc.so -- Qualcomm's FastRPC client. The stock APK does not ship it,
// so on a fresh install it is absent from the app's lib dir, and a bare
// dlopen("libcdsprpc.so") also misses because the app's linker namespace does
// not search /vendor/lib64 by name. Measured result without it:3820
// "library \"libcdsprpc.so\" not found ... in namespace (default)" lines,
// loadRemoteSymbols err4000, every op reporting "DSP not available".
//
// Preloading by absolute path makes the later NEEDED resolution hit an
// already-loaded library instead of searching. Idempotent, and it has to run
// BEFORE the first QNN/SNPE init latches the transport.
//
// Where to look: a copy staged under the app's own data dir works regardless of
// the linker namespace (that dir is always permitted), so a release bundle can
// ship libcdsprpc.so next to the models. /vendor/lib64 is public per
// public.libraries.txt, but a bare-name dlopen still misses it from the app's
// namespace, and the absolute path is refused from a shell-spawned namespace --
// so both are tried, data dir first.
inline void snpeEnsureFastrpcLoaded() {
  static bool done = false;
  if (done) return;
  done = true;
  if (dlopen("libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL) != nullptr) return;

  // /data/data/<pkg>/files/lib/libcdsprpc.so, derived from our own path
  // (/data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so).
  Dl_info di;
  if (dladdr(reinterpret_cast<void*>(&snpeEnsureFastrpcLoaded), &di) != 0 &&
      di.dli_fname != nullptr) {
    std::string libPath = di.dli_fname;
    size_t cut = libPath.rfind("/lib/");
    if (cut != std::string::npos) {
      std::string appRoot = libPath.substr(0, cut);
      size_t slash = appRoot.rfind('/');
      std::string leaf = slash == std::string::npos ? appRoot : appRoot.substr(slash + 1);
      size_t dash = leaf.find('-');
      std::string pkg = dash == std::string::npos ? leaf : leaf.substr(0, dash);
      if (!pkg.empty()) {
        std::string staged = "/data/data/" + pkg + "/files/lib/libcdsprpc.so";
        if (dlopen(staged.c_str(), RTLD_NOW | RTLD_GLOBAL) != nullptr) {
          fprintf(stderr, "SNPE: preloaded %s\n", staged.c_str());
          return;
        }
      }
    }
  }
  static const char* kCandidates[] = {
      "/vendor/lib64/libcdsprpc.so",
      "/system/vendor/lib64/libcdsprpc.so",
      "/vendor/lib/libcdsprpc.so",
  };
  for (const char* p : kCandidates) {
    if (dlopen(p, RTLD_NOW | RTLD_GLOBAL) != nullptr) {
      fprintf(stderr, "SNPE: preloaded %s (absent from the app lib dir)\n", p);
      return;
    }
  }
  fprintf(stderr, "SNPE: WARNING libcdsprpc.so unavailable; DSP will not work\n");
}

// SNPE's flat C API is resolved at runtime by snpeapi.cpp (dlopen + dlsym into a
// function-pointer table). No Qualcomm header is included and no SNPE library is
// linked here: the SDK is proprietary and not redistributable, and the shipped
// engines import exactly the same flat Snpe_* symbols, which is what makes the
// runtime libraries loadable at run time instead of link time.

namespace NeuralNetSNPE {

// SNPE 的 user buffer 是给 HTP/DSP 做 DMA 的，要求 128 字节对齐；std::vector
// 默认只保证 alignof(max_align_t)（16）。snpe-net-run 用原生 TF8 用户缓冲区
// 能正常写回输出，而我们的缓冲区不被写入，对齐就是首要嫌疑。
template <typename T, size_t Align>
struct AlignedAllocator {
  using value_type = T;
  AlignedAllocator() noexcept = default;
  template <typename U>
  AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
  template <typename U>
  struct rebind {
    using other = AlignedAllocator<U, Align>;
  };
  T* allocate(size_t n) {
    void* p = nullptr;
    if (posix_memalign(&p, Align, n * sizeof(T)) != 0) throw std::bad_alloc();
    return static_cast<T*>(p);
  }
  void deallocate(T* p, size_t) noexcept { free(p); }
  template <typename U>
  bool operator==(const AlignedAllocator<U, Align>&) const noexcept { return true; }
  template <typename U>
  bool operator!=(const AlignedAllocator<U, Align>&) const noexcept { return false; }
};
using AlignedBytes = std::vector<uint8_t, AlignedAllocator<uint8_t, 128>>;

constexpr const char* kSignature = "serving_default";

// Normalized output layout in floats, identical to the LiteRT backend's so the
// downstream post-processing code is shared:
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

// Per-layer SNPE metadata captured at context creation from
// GetInputOutputBufferAttributes. Each entry holds the user buffer SNPE
// requires, its element count, and the TF-N quantization parameters.
struct LayerInfo {
  std::string name;
  void* userBuffer = nullptr;   // Snpe_IUserBuffer_t*
  unsigned int elementSize = 1;
  size_t count = 0;
  std::vector<int> dims;        // per-dimension sizes, as the dlc declares them
  float min = 0.0f;   // TF-N minimum
  float step = 0.0f; // TF-N quantized step size
  long stepFor0 = 0;  // TF-N zero point: the code that represents 0.0
  int codeLo = 0;     // code-space bounds:0..255 (unsigned, default) or
  int codeHi = 255;   // -128..127 (signed, KATAGO_SNPE_TF_SIGNED=1)
  bool tfSigned = false;
  bool isInput = false;
  // 张量自己的 encoding 对象（Snpe_IBufferAttributes_GetEncoding_Ref 返回的借用
  // 指针，生命周期跟着 ComputeContext::keptAttrs 里的 attributes）。原版引擎就是
  // 直接把它交给 Util_CreateUserBuffer，而不是自己再造一个 TfN。
  void* encRef = nullptr;
};

struct LoadedModel {
  ModelDesc desc;
  std::string dlcPath;        // the .dlc body the .bin.gz stub points at
  std::string descriptorPath; // the .bin.gz stub that was passed in

  int numValueChannels = 3;
  int numScoreValueChannels = 6;
  int numPolicyChannels = 1;

  // Resolved SNPE input/output layer names, filled in at load time.
  std::vector<std::string> inputNames;
  std::vector<std::string> outputNames;
};

struct ComputeContext {
  std::string acceleratorName;

  // The resident SNPE bundle (snpe handle + container + buffer), stored as a
  // SnpeBundle* cast to void* and released together by freeComputeContext.
  void* handle = nullptr;

  // Board size is not in ModelDesc: the engine passes it in per context, so the
  // context owns it and handles read it back from there.
  int nnXLen = 0;
  int nnYLen = 0;

  // Input layer metadata captured from GetInputOutputBufferAttributes at
  // context creation. Transferred to the ComputeHandle in createComputeHandle.
  std::vector<LayerInfo> inputLayers;
  // Same for the graph's outputs: name + element count + TF-N encoding, read
  // once here so getOutput can size and bind its user buffers every call.
  std::vector<LayerInfo> outputLayers;

  // IBufferAttributes handles kept alive for the whole context: the encoding
  // refs stored in LayerInfo are owned by them. Released in freeComputeContext.
  std::vector<void*> keptAttrs;
};

struct ComputeHandle {
  ComputeContext* context = nullptr;

  int nnXLen = 0;
  int nnYLen = 0;
  int numSpatialFeatures = 0;
  int numGlobalFeatures = 0;
  bool useNHWC = true;

  // Which SNPE layer carries which tensor, matched by element count (the .dlc's
  // export order is not stable across converters). -1 when absent.
  int spatialInputIdx = -1;
  int globalInputIdx = -1;
  int maskInputIdx = -1;
  int gEmbedInputIdx = -1;   // hoisted global-embedding input (ginputw outside the graph)
  int policyOutputIdx = -1;
  int policyPassOutputIdx = -1;
  int valueOutputIdx = -1;
  int scoreOutputIdx = -1;
  int ownershipOutputIdx = -1;

  // Per-layer SNPE metadata captured at context creation from
  // GetInputOutputBufferAttributes. Each entry holds the user buffer SNPE
  // requires, its element count, and the TF-N quantization parameters.
    std::vector<LayerInfo> layers;
    std::vector<LayerInfo> outputLayers;   // same metadata for the graph outputs

  // 拆分模式：.dlc 只有主干（一个输出），头部权重在同名 .bin.gz（完整 KataGo
  // 模型文件）里，由 CPU 侧 computeNNHead 算。与 litertbackend 的 hasHead 对应。
  bool hasHead = false;
  kago::NNHeadWeights headWeights;

  // Raw input/output buffers, held across calls to avoid per-inference allocs.
  std::vector<float> spatial;
  std::vector<float> global;
  std::vector<float> maskBuf;        // area-sized mask, derived from spatial
  std::vector<float> spatialNchw;    // channel-major copy, only when the dlc declares NCHW
  std::vector<float> raw;          // normalized 1094-float output layout
  std::vector<float> policy;       // area-sized, post-optimism
  std::vector<std::vector<float>> outputTensors;

  // Persistent SNPE I/O objects. The maps, encodings, strides shapes and
  // user buffers are created once on the first eval and reused afterwards:
  // creating and destroying them around every Execute left SNPE's internals
  // holding pointers into freed objects (intermittent null+8 SIGSEGV inside
  // Snpe_SNPE_ExecuteUserBuffers), and the per-eval churn is overhead on top.
  // The data the buffers wrap must outlive the buffers too -- that is what
  // the spatial/global/mask/spatialNchw/outputTensors fields above plus the
  // int8 staging below provide.
  bool ioBuilt = false;
  void* ioInMap = nullptr;
  void* ioOutMap = nullptr;
  void* ioFloatEnc = nullptr;
  std::vector<void*> ioBuffers;
  std::vector<void*> ioShapes;   // strides shapes; freed after the buffers
  std::vector<void*> ioTfN;      // per-layer TF-N encodings (int8)
  std::vector<void*> ioFloat16;  // per-layer FloatN encodings (fp16 dlcs)
  int dumpCounter = 0;           // KATAGO_DUMP_INPUTS sample numbering
  AlignedBytes ioSpatialQ;  // int8 input staging -- only used when
  AlignedBytes ioGlobalQ;   // the dlc's inputs are int8
  AlignedBytes ioMaskQ;
  AlignedBytes ioGEmbedQ;   // staging for the hoisted global-embedding input
  AlignedBytes ioScalarQ;   // staging for the original app's 1-element inputs
  AlignedBytes ioScalarQ2;  // (inv_mask_sum_hw / mask_sum_hw_sqrt) -- separate
                            // stores: each input's user buffer wraps its own
  AlignedBytes ioMetaQ;     // staging for InputMeta (version 15 + metaEncoder)
  std::vector<float> scalarBuf{0.0f, 0.0f};  // [0]=1/maskSum, [1]=sqrt(maskSum)
  std::vector<float> gEmbedBuf;  // float form of that embedding (persistent)
  std::vector<float> metaBuf;    // InputMeta 内容（全 0 = 无 SGF 元数据）
  std::vector<AlignedBytes> ioOutQ;  // raw int8 output codes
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

}  // namespace NeuralNetSNPE

#endif  // USE_SNPE_BACKEND
#endif  // NEURALNET_SNPEBACKEND_H_