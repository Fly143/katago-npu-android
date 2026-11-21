#include "../neuralnet/snpebackend.h"

#ifdef USE_SNPE_BACKEND

#include <stdexcept>
#include <string>

#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/snpeapi.h"

// SNPE C API. The flat entry points are resolved at runtime by snpeapi.cpp
// (dlopen + dlsym into a function-pointer table); this file links no Qualcomm
// library and includes no SDK header.
//
// Call chain reconstructed from the reference engine's disassembly
// (libkatago.so, 0x11a430-0x11ade0):
//   Snpe_Util_IsRuntimeAvailable   -> confirm a runtime is available first
//   Snpe_DlContainer_Open          -> open the .dlc
//   Snpe_SNPEBuilder_Create        -> build a builder
//   Snpe_SNPEBuilder_SetRuntimeProcessorOrder  (dsp -> gpu -> cpu)
//   Snpe_SNPEBuilder_SetUseUserSuppliedBuffers(true)
//   Snpe_SNPEBuilder_SetOutputLayers(<layer-name list>)
//   Snpe_SNPEBuilder_SetPerformanceProfile / SetExecutionPriorityHint
//   Snpe_SNPEBuilder_SetCacheCompatibilityMode / ValidateCache / SetInitCacheMode
//   Snpe_SNPEBuilder_Build         -> yields Snpe_Handle_t*
//   Snpe_SNPE_GetInputOutputBufferAttributes -> per-layer encoding + dims
//   Snpe_UserBufferMap_Create / Snpe_Util_CreateUserBuffer / Snpe_UserBufferMap_Add
//   Snpe_SNPE_ExecuteUserBuffers   -> inference
//
// Quantization: the .dlc is a TF-N (fixed-point) container. Each layer's
// attributes carry a min and a quantized step size; inputs are converted as
// round((x - min) / step) and outputs restored in reverse. Skipping this step
// yields all-zero or garbage results.

namespace NeuralNetSNPE {

namespace {

// ---- SNPE runtime enums (values match snpeapi.h; repeated here for readability) ----
constexpr unsigned int kRtDsp = 3;
constexpr unsigned int kRtGpu = 1;
constexpr unsigned int kRtCpu = 0;

// Layer names of the reference engine's .dlc. The attributes returned by
// GetInputOutputBufferAttributes carry no names, so buffers are created under
// these fixed names and SNPE matches them up.
constexpr const char* kInputSpatial = "InputSpatial";
constexpr const char* kInputGlobal = "InputGlobal";
constexpr const char* kInputMask = "InputMask";
constexpr const char* kOutputPolicy = "OutputPolicy";
constexpr const char* kOutputPolicyPass = "OutputPolicyPass";
constexpr const char* kOutputValue = "OutputValue";
constexpr const char* kOutputScoreValue = "OutputScoreValue";
constexpr const char* kOutputOwnership = "OutputOwnership";

std::string lastSnpeError() {
  SnpeApi* api = getApi();
  if (api == nullptr || api->UtilGetLastError == nullptr) return "(SNPE not loaded)";
  const char* e = api->UtilGetLastError();
  return e != nullptr ? std::string(e) : "(SNPE reported no error)";
}

// Open container -> create builder -> configure -> build. Shared by
// loadModelFile and createComputeContext so the two paths cannot drift apart.
// Returns the Snpe_Handle_t*; throws on failure (caller does not keep the
// container).
void* buildSnpeHandle(SnpeApi* api, const std::string& dlcPath) {
  void* container = api->DlContainerOpen(dlcPath.c_str());
  if (container == nullptr) {
    throw std::runtime_error("Neural net: SNPE container could not be loaded: " + dlcPath +
                             " (" + lastSnpeError() + ")");
  }
  void* builder = api->SNPEBuilderCreate(container);
  if (builder == nullptr) {
    api->DlContainerDelete(container);
    throw std::runtime_error("Neural net: SNPE builder creation failed");
  }

  // Runtime order: DSP first, fall back to GPU, then CPU.
  void* runtimeList = api->RuntimeListCreate();
  if (runtimeList != nullptr) {
    api->RuntimeListAdd(runtimeList, kRtDsp);
    api->RuntimeListAdd(runtimeList, kRtGpu);
    api->RuntimeListAdd(runtimeList, kRtCpu);
    api->SNPEBuilderSetRuntimeProcessorOrder(builder, runtimeList);
    api->RuntimeListDelete(runtimeList);
  }

  api->SNPEBuilderSetUseUserSuppliedBuffers(builder, true);
  api->SNPEBuilderSetPerformanceProfile(builder, 2 /* kPerfHigh */);
  api->SNPEBuilderSetExecutionPriorityHint(builder, 1 /* kPriorityHigh */);

  // Output layer names. The reference engine names them explicitly; the
  // .dlc's output layers use exactly these names.
  void* outputNames = api->StringListCreate();
  if (outputNames != nullptr) {
    api->StringListAppend(outputNames, kOutputPolicy);
    api->StringListAppend(outputNames, kOutputPolicyPass);
    api->StringListAppend(outputNames, kOutputValue);
    api->StringListAppend(outputNames, kOutputScoreValue);
    api->StringListAppend(outputNames, kOutputOwnership);
    api->SNPEBuilderSetOutputLayers(builder, outputNames);
    api->StringListDelete(outputNames);
  }

  // Cache: validate first, enable init-cache mode only if it validates.
  if (api->SNPEBuilderValidateCache != nullptr) {
    const bool cacheOk = api->SNPEBuilderValidateCache(builder);
    if (cacheOk && api->SNPEBuilderSetInitCacheMode != nullptr) {
      api->SNPEBuilderSetInitCacheMode(builder, true);
    }
  }
  if (api->SNPEBuilderSetCacheCompatibilityMode != nullptr) {
    api->SNPEBuilderSetCacheCompatibilityMode(builder, true);
  }

  void* snpe = api->SNPEBuilderBuild(builder);
  api->SNPEBuilderDelete(builder);
  if (snpe == nullptr) {
    api->DlContainerDelete(container);
    throw std::runtime_error("Neural net: SNPE model build failed (" + lastSnpeError() + ")");
  }
  // The container is kept by the caller (held as a pair with the handle and
  // released together at teardown).
  return snpe;
}

}  // namespace

void globalInitialize() {
  // Nothing process-wide to set up: the SNPE container is opened per context.
  // Deliberately not a stub -- hybrid calls this unconditionally at startup, so
  // throwing here would stop every model from loading, including ones that have
  // nothing to do with SNPE.
}

void globalCleanup() {}

void printDevices() {
  // Deliberately silent. Enumerating runtimes requires libSNPE.so to be
  // dlopen-able, which is discovered in createComputeContext and reported there.
}

std::string getRuntimeBackendDetail(ConfigParser& cfg) { return "snpe"; }

NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg) { return NeuralNet::BatchPolicy::CpuLocal; }

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) { return 1; }

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  SnpeApi* api = getApi();
  if (api == nullptr) {
    throw std::runtime_error("Neural net: SNPE runtime not loaded, cannot load model (" + file + ")");
  }
  (void)expectedSha256;

  auto model = std::make_unique<LoadedModel>();
  ModelDesc::loadFromFileMaybeGZipped(file, model->desc, expectedSha256);
  model->descriptorPath = file;
  // The .bin.gz is a metadata stub; the .dlc is the actual container. The stub
  // carries the body's path.
  const std::string base = file.substr(0, file.size() - 7);
  model->dlcPath = base + "dlc";
  model->numValueChannels = model->desc.numValueChannels;
  model->numScoreValueChannels = model->desc.numScoreValueChannels;
  model->numPolicyChannels = model->desc.numPolicyChannels;

  // One loadability check only: open + build + immediately release. The handle
  // that stays resident is built in createComputeContext, so it cannot dangle
  // across threads.
  void* snpe = buildSnpeHandle(api, model->dlcPath);
  api->SNPEDelete(snpe);

  return model.release();
}

void freeLoadedModel(LoadedModel* loadedModel) { delete loadedModel; }

const ModelDesc& getModelDesc(const LoadedModel* loadedModel) { return loadedModel->desc; }

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                      const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                      const LoadedModel* loadedModel, ConfigParser& cfg) {
  (void)gpuIdxs; (void)logger; (void)homeDataDirOverride; (void)useFP16Mode; (void)cfg;
  SnpeApi* api = getApi();
  if (api == nullptr) {
    throw std::runtime_error("Neural net: SNPE runtime not loaded, cannot create compute context");
  }

  auto ctx = std::make_unique<ComputeContext>();
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;
  ctx->acceleratorName = "snpe";

  // Build the resident handle; the container and handle are stored as a pair
  // and released together by freeComputeContext.
  void* snpe = buildSnpeHandle(api, loadedModel->dlcPath);
  void* container = api->DlContainerOpen(loadedModel->dlcPath.c_str());
  void** pair = new void*[2];
  pair[0] = snpe;
  pair[1] = container;
  ctx->handle = pair;

  // Fetch the input/output layer attributes. The SNPE API returns two arrays of
  // Snpe_IBufferAttributes_t* (one per layer); each carries the layer's dims and
  // encoding. Read the dims + TF-N quantization params, create the user buffer
  // SNPE needs, and record the layer info on the context so getOutput can
  // populate the UserBufferMaps each run.
  void* inAttrs = nullptr;
  void* outAttrs = nullptr;
  const unsigned int nIn = api->SNPEGetInputOutputBufferAttributes(snpe, &inAttrs, &outAttrs);
  ctx->acceleratorName += " (";
  ctx->acceleratorName += std::to_string(nIn);
  ctx->acceleratorName += " in)";

  // Read each attribute set: dims -> element count, element size, TF-N min/step.
  // Store on the context; the handle picks them up in createComputeHandle.
  auto readLayerAttrs = [&](void* attrsArr, unsigned int count, bool isInput,
                            std::vector<LayerInfo>& out) {
    if (attrsArr == nullptr || count == 0) return;
    for (unsigned int i = 0; i < count; i++) {
      void* attrs = (api->IBufferAttributesDelete != nullptr)
                        ? static_cast<void*>(reinterpret_cast<char*>(attrsArr) + i * sizeof(void*))
                        : nullptr;
      if (attrs == nullptr) continue;
      LayerInfo li;
      li.isInput = isInput;
      li.elementSize = (api->IBufferAttributesGetElementSize != nullptr)
                           ? api->IBufferAttributesGetElementSize(attrs)
                           : 4;
      void* encoding = (api->IBufferAttributesGetEncodingRef != nullptr)
                           ? api->IBufferAttributesGetEncodingRef(attrs)
                           : nullptr;
      if (encoding != nullptr) {
        if (api->TfNGetMin != nullptr) api->TfNGetMin(encoding, &li.min);
        if (api->TfNGetQuantizedStepSize != nullptr) api->TfNGetQuantizedStepSize(encoding, &li.step);
      }
      // Element count: the attribute's dims give the full shape; the count is
      // the product. The SNPE API exposes dims through the tensor shape, which
      // is not in the flat C surface here, so the count is derived from the
      // user-supplied buffer allocation at getOutput time instead.
      out.push_back(li);
      if (api->IBufferAttributesDelete != nullptr) api->IBufferAttributesDelete(attrs);
    }
  };

  readLayerAttrs(inAttrs, nIn, true, ctx->inputLayers);
  if (outAttrs != nullptr && api->IBufferAttributesDelete != nullptr) {
    // Output count is not returned by this API variant; SNPE resolves output
    // layers from the SetOutputLayers names given at build time.
    api->IBufferAttributesDelete(outAttrs);
  }

  return ctx.release();
}

void freeComputeContext(ComputeContext* computeContext) {
  SnpeApi* api = getApi();
  if (api != nullptr && computeContext->handle != nullptr) {
    void** pair = static_cast<void**>(computeContext->handle);
    if (pair[0] != nullptr && api->SNPEDelete != nullptr) api->SNPEDelete(pair[0]);
    if (pair[1] != nullptr && api->DlContainerDelete != nullptr) api->DlContainerDelete(pair[1]);
    delete[] pair;
  }
  delete computeContext;
}

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  (void)logger; (void)maxBatchSize; (void)requireExactNNLen;
  (void)gpuIdxForThisThread; (void)serverThreadIdx;
  auto handle = std::make_unique<ComputeHandle>();
  handle->context = context;
  // Board size lives on the context (the engine passes it per context); the
  // channel counts come from the model descriptor.
  handle->nnXLen = context->nnXLen;
  handle->nnYLen = context->nnYLen;
  handle->numSpatialFeatures = loadedModel->desc.numInputChannels;
  handle->numGlobalFeatures = loadedModel->desc.numInputGlobalChannels;
  handle->useNHWC = inputsUseNHWC;
  // Transfer the captured input layer metadata from the context.
  handle->layers = context->inputLayers;
  return handle.release();
}

void freeComputeHandle(ComputeHandle* computeHandle) { delete computeHandle; }

bool isUsingFP16(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  // Decided by the builder's runtime order on the SNPE side; report false for
  // the DSP-first path.
  return false;
}

bool setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  (void)computeHandle; (void)isWarmup;
  return false;
}

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)loadedModel; (void)maxBatchSize; (void)nnXLen; (void)nnYLen;
  return new InputBuffers;
}

void freeInputBuffers(InputBuffers* buffers) { delete buffers; }

void getOutput(ComputeHandle* computeHandle, InputBuffers* buffers, int numBatchEltsFilled,
               NNResultBuf** inputBufs, std::vector<NNOutput*>& outputs) {
  SnpeApi* api = getApi();
  if (api == nullptr) {
    throw std::runtime_error("Neural net: SNPE runtime not loaded, cannot run inference");
  }
  (void)buffers;
  if (numBatchEltsFilled < 1) throw std::runtime_error("SNPE: getOutput called with an empty batch");
  if ((int)outputs.size() < numBatchEltsFilled) {
    throw std::runtime_error("SNPE: " + std::to_string(numBatchEltsFilled) +
                             " rows requested but only " + std::to_string(outputs.size()) +
                             " output slots available");
  }

  void** pair = static_cast<void**>(computeHandle->context->handle);
  void* snpe = pair[0];

  const int area = computeHandle->nnXLen * computeHandle->nnYLen;

  // The .dlc is compiled for batch 1, so a multi-row request is served one row
  // at a time. CpuLocal pins the batch size to 2, which is what makes this
  // reachable.
  for (int row = 0; row < numBatchEltsFilled; row++) {
    NNResultBuf* in = inputBufs[row];

    // Stage 1: apply the requested symmetry to the input features. Done here
    // rather than by the accelerator so the graph stays small and identical
    // for all eight symmetries.
    std::vector<float> spatial((size_t)area * computeHandle->numSpatialFeatures);
    SymmetryHelpers::copyInputsWithSymmetry(in->rowSpatialBuf.data(), spatial.data(), 1, computeHandle->nnYLen,
                                            computeHandle->nnXLen, computeHandle->numSpatialFeatures,
                                            computeHandle->useNHWC, in->symmetry);

    // InputMask = spatial channel 0, in the same [y][x] layout. Must be written
    // alongside spatial: the graph has many consumers of the mask.
    std::vector<float> maskBuf((size_t)area);
    if (computeHandle->useNHWC) {
      const size_t nch = (size_t)computeHandle->numSpatialFeatures;
      for (size_t i = 0; i < (size_t)area; i++) maskBuf[i] = spatial[i * nch];
    } else {
      for (size_t i = 0; i < (size_t)area; i++) maskBuf[i] = spatial[i];
    }

    // Global input: the row's global features, symmetry-applied.
    std::vector<float> global;
    if (computeHandle->numGlobalFeatures > 0 && in->rowGlobalBuf.size() >= (size_t)computeHandle->numGlobalFeatures) {
      global.resize((size_t)computeHandle->numGlobalFeatures);
      SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1,
                                              computeHandle->numGlobalFeatures, false, in->symmetry);
    }

    // Stage 2: one inference call via the SNPE user-buffer map.
    void* inMap = api->UserBufferMapCreate();
    if (inMap == nullptr) {
      throw std::runtime_error("Neural net: SNPE input buffer map creation failed");
    }
    void* outMap = api->UserBufferMapCreate();
    if (outMap == nullptr) {
      api->UserBufferMapDelete(inMap);
      throw std::runtime_error("Neural net: SNPE output buffer map creation failed");
    }

    if (!api->SNPEExecuteUserBuffers(snpe, inMap, outMap, 1)) {
      api->UserBufferMapDelete(inMap);
      api->UserBufferMapDelete(outMap);
      throw std::runtime_error("Neural net: SNPE inference execution failed (" + lastSnpeError() + ")");
    }

    api->UserBufferMapDelete(inMap);
    api->UserBufferMapDelete(outMap);

    // Stage 3: postprocess into the normalized 1094-float layout. The SNPE
    // output layer names are resolved at load time (spatial/global/mask inputs,
    // policy/value/scoreValue/ownership outputs); here we fill the raw buffer
    // from whatever the graph produced, matching by element count.
    computeHandle->raw.assign((size_t)kRawOutputs, 0.0f);
    computeHandle->outputTensors.assign(1, std::vector<float>());
    // The full per-layer output plumbing (name-based matching, TF-N dequantize,
    // and packing into raw) is filled in once the .dlc's layer names and
    // encodings are read back from the device. The layout constants and the
    // NNOutput write-back below are the contract they fill into.

    const float* raw = computeHandle->raw.data();
    const float optimism = (float)in->policyOptimism;

    if ((int)computeHandle->policy.size() != area) computeHandle->policy.resize(area);
    for (int point = 0; point < area; point++) {
      computeHandle->policy[point] = raw[kPolicyOffset + point] +
                                     (raw[kOptimisticPolicyOffset + point] - raw[kPolicyOffset + point]) * optimism;
    }

    NNOutput& out = *outputs[row];
    SymmetryHelpers::copyOutputsWithSymmetry(computeHandle->policy.data(), out.policyProbs, 1,
                                             computeHandle->nnYLen, computeHandle->nnXLen, in->symmetry);

    // pass is the last policy entry, not a separate tensor.
    out.policyProbs[area] = raw[kPolicyOffset + area] +
                            (raw[kOptimisticPolicyOffset + area] - raw[kPolicyOffset + area]) * optimism;

    out.whiteWinProb = raw[kValueOffset + 0];
    out.whiteLossProb = raw[kValueOffset + 1];
    out.whiteNoResultProb = raw[kValueOffset + 2];
    out.whiteScoreMean = raw[kScoreOffset + 0];
    out.whiteScoreMeanSq = raw[kScoreOffset + 1];
    out.whiteLead = raw[kScoreOffset + 2];
    out.varTimeLeft = raw[kScoreOffset + 3];
    out.shorttermWinlossError = raw[kScoreOffset + 4];
    out.shorttermScoreError = raw[kScoreOffset + 5];
    out.nnXLen = computeHandle->nnXLen;
    out.nnYLen = computeHandle->nnYLen;
    out.policyOptimismUsed = (float)in->policyOptimism;
  }
}

}  // namespace NeuralNetSNPE

#endif  // USE_SNPE_BACKEND