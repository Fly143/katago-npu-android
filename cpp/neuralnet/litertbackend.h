#ifndef NEURALNET_LITERTBACKEND_H_
#define NEURALNET_LITERTBACKEND_H_

#include "../neuralnet/nninterface.h"

#ifdef USE_LITERT_BACKEND

#include <memory>
#include <string>
#include <vector>

#include "litert/cc/litert_compiled_model.h"
#include "litert/cc/litert_environment.h"
#include "litert/cc/litert_tensor_buffer.h"

namespace NeuralNetLiteRT {

// Tensor names produced by the KataGo ONNX/PyTorch exporters. The hybrid layer
// looks these up by name through the model signature, so a graph that renames
// them fails at load time with a clear error rather than producing garbage.
constexpr const char* kSignature = "serving_default";
constexpr const char* kSpatialInput = "InputSpatial";
constexpr const char* kGlobalInput = "InputGlobal";

// Normalized output layout shared with the other backends (1094 floats):
//   [0   ..361]  policy logits
//   [362 ..723]  policy logits with policyOptimism applied
//   [724..726]   white win / loss / no-result
//   [727..732]   score mean, score mean sq, lead, varTimeLeft, stWinloss, stScore
//   [733..1093]  ownership before tanh
constexpr int kRawOutputs = 1094;
constexpr int kPolicyOffset = 0;
constexpr int kOptimisticPolicyOffset = 362;
constexpr int kValueOffset = 724;
constexpr int kScoreOffset = 727;
constexpr int kOwnershipOffset = 733;

struct LoadedModel {
  ModelDesc desc;
  std::string graphPath;       // .tflite
  std::string descriptorPath;  // stub .bin.gz
  // Graph tensor names, resolved at load time. Empty until loadModelFile runs.
  std::string spatialName;
  std::string globalName;
  std::vector<std::string> outputNames;  // index order matches outputOrder
  std::vector<int> outputSizes;          // element count per output tensor
  // Export convention. Probed from the tensor names, not from modelVersion:
  // the descriptors we target (10008, 40017) carry non-upstream version fields.
  bool pytorchLayout = false;
  int numValueChannels = 0;
  int numScoreValueChannels = 0;
  int numPolicyChannels = 0;
};

struct ComputeContext {
  // Declaration order matters: the environment must outlive every compiled
  // model, and every compiled model must outlive the handles that use it.
  std::unique_ptr<litert::Environment> env;
  std::vector<std::unique_ptr<litert::CompiledModel>> compiled;
  std::string acceleratorName;  // for logging / printDevices
};

struct ComputeHandle {
  ComputeContext* context = nullptr;
  size_t modelIdx = 0;
  std::vector<litert::TensorBuffer> inputs;   // [spatial, global]
  std::vector<litert::TensorBuffer> outputs;  // in outputOrder
  // Shape this handle was created for. Graphs are fixed-shape, so these never
  // change after createComputeHandle.
  int nnXLen = 0;
  int nnYLen = 0;
  int numSpatialFeatures = 0;
  int numGlobalFeatures = 0;
  bool useNHWC = true;
  std::vector<std::string> outputNames;  // copy of LoadedModel::outputNames, for pack
  // Graph layout, resolved at load time from the output tensor names.
  // true = PyTorch export (args_0 / output_*), false = ONNX export (InputSpatial / Output*).
  bool pytorchLayout = false;
  int numPolicyChannels = 1;
  // Per-output scratch, sized once. Outputs are read into these, then
  // postprocessed into NNOutput without allocating.
  std::vector<std::vector<float>> outputScratch;
  std::vector<float> spatialScratch;
  std::vector<float> globalScratch;
  std::vector<float> ownerScratch;
  std::vector<float> raw;     // kRawOutputs
  std::vector<float> policy;  // nnXLen*nnYLen
  bool failed = false;
};

struct InputBuffers {};

// Implemented in litertbackend.cpp. Called by hybridbackend.cpp.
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