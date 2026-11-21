#ifndef NEURALNET_SNPEBACKEND_H_
#define NEURALNET_SNPEBACKEND_H_

#include "../neuralnet/nninterface.h"

#ifdef USE_SNPE_BACKEND

#include <memory>
#include <string>
#include <vector>

// SNPE's flat C API is resolved at runtime by snpeapi.cpp (dlopen + dlsym into a
// function-pointer table). No Qualcomm header is included and no SNPE library is
// linked here: the SDK is proprietary and not redistributable, and the shipped
// engines import exactly the same flat Snpe_* symbols, which is what makes the
// runtime libraries loadable at run time instead of link time.

namespace NeuralNetSNPE {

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
  float min = 0.0f;   // TF-N minimum
  float step = 0.0f; // TF-N quantized step size
  bool isInput = false;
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

  // The resident SNPE handle and its container, stored as a pair and released
  // together by freeComputeContext. handle[0] = Snpe_Handle_t*,
  // handle[1] = the Snpe_DlContainer_t* it was built from.
  void** handle = nullptr;

  // Board size is not in ModelDesc: the engine passes it in per context, so the
  // context owns it and handles read it back from there.
  int nnXLen = 0;
  int nnYLen = 0;

  // Input layer metadata captured from GetInputOutputBufferAttributes at
  // context creation. Transferred to the ComputeHandle in createComputeHandle.
  std::vector<LayerInfo> inputLayers;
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
  int policyOutputIdx = -1;
  int policyPassOutputIdx = -1;
  int valueOutputIdx = -1;
  int scoreOutputIdx = -1;
  int ownershipOutputIdx = -1;

  // Per-layer SNPE metadata captured at context creation from
  // GetInputOutputBufferAttributes. Each entry holds the user buffer SNPE
  // requires, its element count, and the TF-N quantization parameters.
  std::vector<LayerInfo> layers;

  // Raw input/output buffers, held across calls to avoid per-inference allocs.
  std::vector<float> spatial;
  std::vector<float> global;
  std::vector<float> raw;          // normalized 1094-float output layout
  std::vector<float> policy;       // area-sized, post-optimism
  std::vector<std::vector<float>> outputTensors;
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

}  // namespace NeuralNetSNPE

#endif  // USE_SNPE_BACKEND
#endif  // NEURALNET_SNPEBACKEND_H_