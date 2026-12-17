#ifndef NEURALNET_EIGENBACKEND_FWD_H_
#define NEURALNET_EIGENBACKEND_FWD_H_

#include "../neuralnet/nninterface.h"

// Upstream eigenbackend.cpp has no header of its own. In a HYBRID build it is
// compiled with these renames (see the HYBRID branch of cpp/CMakeLists.txt):
//
//   -DNeuralNet=NeuralNetEigen
//   -DLoadedModel=LoadedModelEigen
//   -DComputeContext=ComputeContextEigen
//   -DComputeHandle=ComputeHandleEigen
//   -DInputBuffers=InputBuffersEigen
//
// The first turns `namespace NeuralNet` into `namespace NeuralNetEigen`; the rest
// rename the four *global* opaque handle types that nninterface.h forward-declares
// before opening that namespace. Both are needed so the Eigen backend can be
// linked into the same binary as the hybrid dispatcher, which owns types with the
// original names. These are the declarations the dispatcher needs; the definitions
// live in eigenbackend.cpp.

#ifdef USE_EIGEN_BACKEND

struct LoadedModelEigen;
struct ComputeContextEigen;
struct ComputeHandleEigen;
struct InputBuffersEigen;

namespace NeuralNetEigen {

LoadedModelEigen* loadModelFile(const std::string& file, const std::string& expectedSha256);
void freeLoadedModel(LoadedModelEigen* loadedModel);
const ModelDesc& getModelDesc(const LoadedModelEigen* loadedModel);

ComputeContextEigen* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                          const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                          const LoadedModelEigen* loadedModel, ConfigParser& cfg);
void freeComputeContext(ComputeContextEigen* computeContext);

ComputeHandleEigen* createComputeHandle(ComputeContextEigen* context, const LoadedModelEigen* loadedModel,
                                        Logger* logger, int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                        int gpuIdxForThisThread, int serverThreadIdx);
void freeComputeHandle(ComputeHandleEigen* computeHandle);

bool isUsingFP16(const ComputeHandleEigen* computeHandle);
bool setIsWarmup(const ComputeHandleEigen* computeHandle, bool isWarmup);
NeuralNet::WarmupConfig getWarmupConfig(const ComputeHandleEigen* computeHandle);

InputBuffersEigen* createInputBuffers(const LoadedModelEigen* loadedModel, int maxBatchSize, int nnXLen, int nnYLen);
void freeInputBuffers(InputBuffersEigen* buffers);

void getOutput(ComputeHandleEigen* computeHandle, InputBuffersEigen* buffers, int numBatchEltsFilled,
               NNResultBuf** inputBufs, std::vector<NNOutput*>& outputs);

}  // namespace NeuralNetEigen

#endif  // USE_EIGEN_BACKEND
#endif  // NEURALNET_EIGENBACKEND_FWD_H_