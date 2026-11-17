#ifndef NEURALNET_SNPEBACKEND_H_
#define NEURALNET_SNPEBACKEND_H_

#include "../neuralnet/nninterface.h"

#ifdef USE_SNPE_BACKEND

#include <memory>
#include <string>
#include <vector>

// SNPE's C API headers ship with the Qualcomm QAIRT SDK, which is not
// redistributable. Whoever builds with USE_SNPE_BACKEND must point the compiler
// at them:
//   -DSNPE_SDK_DIR=/path/to/qairt/.../include/zdl/SNPE
// The C++ wrapper (zdl::SNPE) is deliberately NOT used: the shipped engines
// import only the flat Snpe_* C symbols, which is what makes dlopen possible.

namespace NeuralNetSNPE {

constexpr const char* kSignature = "serving_default";

struct LoadedModel {
  ModelDesc desc;
  std::string dlcPath;        // .dlc
  std::string descriptorPath; // stub .bin.gz
  int numValueChannels = 0;
  int numScoreValueChannels = 0;
  int numPolicyChannels = 0;
  // Resolved SNPE dimensions, filled in at load time.
  std::vector<size_t> inputDims;
  std::vector<size_t> outputDims;
};

struct ComputeContext {
  void* handle = nullptr;  // Snpe_Handle_t*
  std::string acceleratorName;
};

struct ComputeHandle {
  ComputeContext* context = nullptr;
  int nnXLen = 0;
  int nnYLen = 0;
  int numSpatialFeatures = 0;
  int numGlobalFeatures = 0;
  std::vector<float> spatialScratch;
  std::vector<float> globalScratch;
  std::vector<std::vector<float>> outputScratch;
  std::vector<float> raw;
  std::vector<float> policy;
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