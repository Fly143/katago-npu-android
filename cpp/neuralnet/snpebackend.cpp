#include "../neuralnet/snpebackend.h"

#ifdef USE_SNPE_BACKEND

#include <stdexcept>
#include <string>

#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"

// SNPE C API. The include path is supplied by the build (SNPE_SDK_DIR); the
// headers are Qualcomm proprietary and are not vendored here.
//
// Only the flat Snpe_* entry points are used. The shipped engines import
// exactly these symbols and no zdl::SNPE C++ symbols, which is what allows the
// runtime libraries to be dlopen'd instead of linked.
//
// The intended call chain, verified against the reference binaries:
//   Snpe_DlContainer_Open / OpenBuffer
//   Snpe_SNPEBuilder_Create
//   Snpe_SNPEBuilder_SetRuntimeProcessorOrder   (DSP first, then GPU, then CPU)
//   Snpe_SNPEBuilder_SetPerformanceProfile
//   Snpe_SNPEBuilder_SetExecutionPriorityHint
//   Snpe_SNPEBuilder_SetUseUserSuppliedBuffers
//   Snpe_SNPEBuilder_SetOutputLayers
//   Snpe_SNPEBuilder_SetInitCacheMode
//   Snpe_SNPEBuilder_SetCacheCompatibilityMode
//   Snpe_SNPEBuilder_ValidateCache
//   Snpe_SNPEBuilder_Build
//   Snpe_SNPEBuilder_Save
//   Snpe_SNPE_ExecuteUserBuffers
//   Snpe_SNPE_Delete / Snpe_SNPEBuilder_Delete / Snpe_DlContainer_Delete
//   Snpe_UserBufferMap_Create / Add / Delete
//   Snpe_UserBufferEncodingTfN_GetMin / GetQuantizedStepSize
//   Snpe_TensorShape_CreateDimsSize
//   Snpe_Util_IsRuntimeAvailable
//   Snpe_StringList_Create / Append / Delete
//   Snpe_RuntimeList_Create / Add / Delete

namespace NeuralNetSNPE {

namespace {

// Every entry point below is a stub until stage 3. They exist so the hybrid
// dispatcher compiles and links, and so the interface is fixed before the real
// implementation lands. Each throws rather than returning a wrong answer: a
// backend that silently produces zeros is worse than one that refuses to run.

[[noreturn]] void notImplemented(const char* fn) {
  throw std::runtime_error(std::string("Neural net: SNPE backend is not implemented yet (called ") + fn + ")");
}

}  // namespace

void globalInitialize() {
  // Nothing process-wide to set up: the SNPE container is opened per context.
  // Deliberately not a notImplemented() stub -- hybrid calls this
  // unconditionally at startup, so throwing here would stop every model from
  // loading, including ones that have nothing to do with SNPE.
}

void globalCleanup() {}

void printDevices() {
  // Deliberately silent: there is nothing to enumerate until the QAIRT runtime
  // libraries are present, and that is decided at context creation.
}

std::string getRuntimeBackendDetail(ConfigParser& cfg) { return "snpe"; }

NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg) { return NeuralNet::BatchPolicy::CpuLocal; }

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) { return 1; }

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  // The descriptor is parsed the same way as the other backends, so the failure
  // mode for a malformed file matches them. Everything after that needs the
  // QAIRT runtime and is stage 3.
  //
  // Stage 3 must switch to the same two-step load the LiteRT backend uses: try the
  // full parser, and on failure fall back to SidecarDesc::readHeader, because the
  // .dlc sidecars declare a version newer than this engine implements.
  (void)expectedSha256;
  auto model = std::make_unique<LoadedModel>();
  ModelDesc::loadFromFileMaybeGZipped(file, model->desc, expectedSha256);
  model->descriptorPath = file;
  model->dlcPath = file.substr(0, file.size() - 7) + "dlc";  // strip ".bin.gz"
  model->numValueChannels = model->desc.numValueChannels;
  model->numScoreValueChannels = model->desc.numScoreValueChannels;
  model->numPolicyChannels = model->desc.numPolicyChannels;
  notImplemented("loadModelFile (container build)");
}

void freeLoadedModel(LoadedModel* loadedModel) { delete loadedModel; }

const ModelDesc& getModelDesc(const LoadedModel* loadedModel) { return loadedModel->desc; }

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                    const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                    const LoadedModel* loadedModel, ConfigParser& cfg) {
  (void)gpuIdxs; (void)logger; (void)nnXLen; (void)nnYLen; (void)homeDataDirOverride;
  (void)useFP16Mode; (void)loadedModel; (void)cfg;
  notImplemented("createComputeContext");
}

void freeComputeContext(ComputeContext* computeContext) { delete computeContext; }

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  (void)context; (void)loadedModel; (void)logger; (void)maxBatchSize; (void)requireExactNNLen;
  (void)inputsUseNHWC; (void)gpuIdxForThisThread; (void)serverThreadIdx;
  notImplemented("createComputeHandle");
}

void freeComputeHandle(ComputeHandle* computeHandle) { delete computeHandle; }

bool isUsingFP16(const ComputeHandle* computeHandle) { (void)computeHandle; return true; }

bool setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) { (void)computeHandle; (void)isWarmup; return false; }

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)loadedModel; (void)maxBatchSize; (void)nnXLen; (void)nnYLen;
  return new InputBuffers;
}

void freeInputBuffers(InputBuffers* buffers) { delete buffers; }

void getOutput(ComputeHandle* computeHandle, InputBuffers* buffers, int numBatchEltsFilled,
               NNResultBuf** inputBufs, std::vector<NNOutput*>& outputs) {
  (void)buffers; (void)numBatchEltsFilled; (void)inputBufs; (void)outputs;
  notImplemented("getOutput");
}

}  // namespace NeuralNetSNPE

#endif  // USE_SNPE_BACKEND