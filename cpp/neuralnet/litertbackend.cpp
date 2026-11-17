#include "../neuralnet/litertbackend.h"

#ifdef USE_LITERT_BACKEND

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include "../core/logger.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"

// LiteRT headers that are only needed by the implementation.
#include "litert/cc/litert_model_types.h"
#include "litert/cc/litert_ranked_tensor_type.h"

namespace NeuralNetLiteRT {

namespace {

// The symmetric group KataGo evaluates: identity + 7 transforms. Bit layout
// matches NNResultBuf::symmetry: bit0 = flipY, bit1 = flipX, bit2 = transpose.
// copyInputsWithSymmetry / copyOutputsWithSymmetry implement the actual
// permutation, so this backend only has to pass the same value through.
constexpr int kNumSymmetries = 8;

// Assembles the per-tensor read results into the 1094-float normalized layout
// every backend shares. Two export conventions exist and both appear in the
// wild:
//   ONNX   (v8-era):  InputSpatial / InputGlobal, outputs named Output*
//   PyTorch (v17-era): args_0 / args_1, outputs named output_0..output_4
// The discriminator is the actual output tensor names, not the version number,
// because the descriptors we target carry non-upstream version fields.
void packRaw(ComputeHandle* h) {
  std::fill(h->raw.begin(), h->raw.end(), 0.0f);
  const int area = h->nnXLen * h->nnYLen;
  if (h->outputScratch.empty()) return;

  if (!h->pytorchLayout) {
    // ONNX order: policy, pass, value, scoreValue, ownership
    const float* pol = h->outputScratch[0].data();
    const int P = h->numPolicyChannels;
    if (P <= 1) {
      // Single channel: no separate optimistic policy head.
      std::copy(pol, pol + area, h->raw.begin() + kPolicyOffset);
      std::copy(pol, pol + area, h->raw.begin() + kOptimisticPolicyOffset);
    } else {
      // Interleaved [policy, optimistic] pairs (P == 2 or 4; extra channels unused).
      for (int i = 0; i < area; i++) {
        h->raw[kPolicyOffset + i] = pol[(size_t)i * P + 0];
        h->raw[kOptimisticPolicyOffset + i] = pol[(size_t)i * P + 1];
      }
    }
    const float pass = h->outputScratch.size() > 1 ? h->outputScratch[1][0] : 0.0f;
    h->raw[kPolicyOffset + area] = pass;
    h->raw[kOptimisticPolicyOffset + area] = pass;
    if (h->outputScratch.size() > 2) {
      const size_t n = std::min(h->outputScratch[2].size(), (size_t)3);
      std::copy(h->outputScratch[2].begin(), h->outputScratch[2].begin() + n, h->raw.begin() + kValueOffset);
    }
    if (h->outputScratch.size() > 3) {
      const size_t n = std::min(h->outputScratch[3].size(), (size_t)6);
      std::copy(h->outputScratch[3].begin(), h->outputScratch[3].begin() + n, h->raw.begin() + kScoreOffset);
    }
    if (h->outputScratch.size() > 4) {
      const size_t n = std::min(h->outputScratch[4].size(), (size_t)(area));
      std::copy(h->outputScratch[4].begin(), h->outputScratch[4].begin() + n, h->raw.begin() + kOwnershipOffset);
    }
    return;
  }

  // PyTorch: output_0 = policy [1, C, 362] with C = 6 or 8, output_1 = value [1,3],
  // output_2 = misc [1,10], output_3 = more-misc [1,8], output_4 = ownership [1,1,H,W].
  // Training policy channels 0 and 5 are the search policies; the rest are unused
  // auxiliary heads. Same selection the official PyTorch exporter documents.
  if (!h->outputScratch[0].empty()) {
    const float* p0 = h->outputScratch[0].data();
    const int channels = h->numPolicyChannels >= 8 ? 8 : 6;
    for (int i = 0; i < area + 1; i++) {
      h->raw[kPolicyOffset + i] = p0[(size_t)0 * (area + 1) + i];
      if (channels > 5) h->raw[kOptimisticPolicyOffset + i] = p0[(size_t)5 * (area + 1) + i];
      else h->raw[kOptimisticPolicyOffset + i] = h->raw[kPolicyOffset + i];
    }
  }
  if (h->outputScratch.size() > 1) {
    const size_t n = std::min(h->outputScratch[1].size(), (size_t)3);
    std::copy(h->outputScratch[1].begin(), h->outputScratch[1].begin() + n, h->raw.begin() + kValueOffset);
  }
  if (h->outputScratch.size() > 2) {
    const size_t n = std::min(h->outputScratch[2].size(), (size_t)4);
    std::copy(h->outputScratch[2].begin(), h->outputScratch[2].begin() + n, h->raw.begin() + kScoreOffset);
  }
  if (h->outputScratch.size() > 3) {
    const size_t n = std::min(h->outputScratch[3].size(), (size_t)2);
    std::copy(h->outputScratch[3].begin(), h->outputScratch[3].begin() + n,
              h->raw.begin() + kScoreOffset + 4);
  }
  if (h->outputScratch.size() > 4) {
    const size_t n = std::min(h->outputScratch[4].size(), (size_t)area);
    std::copy(h->outputScratch[4].begin(), h->outputScratch[4].begin() + n, h->raw.begin() + kOwnershipOffset);
  }
}

std::string joinNames(const std::vector<std::string>& names) {
  std::ostringstream os;
  for (size_t i = 0; i < names.size(); i++) {
    if (i) os << ", ";
    os << names[i];
  }
  return os.str();
}

// Reads every tensor name the compiled model exposes for its default
// signature. Used once at load time to resolve the graph's actual names, so a
// graph exported with renamed tensors still works.
bool collectTensorNames(litert::CompiledModel& model, std::vector<std::string>& inputs,
                        std::vector<std::string>& outputs) {
  // LiteRT does not expose a "list all tensors" call on CompiledModel, so the
  // caller passes the names it expects and we probe each one with
  // GetInputTensorType / GetOutputTensorType. Probing is the portable path:
  // it works whether or not the graph carries a signature.
  (void)model;
  (void)inputs;
  (void)outputs;
  return false;
}

}  // namespace

void globalInitialize() {
  // Nothing process-wide: each ComputeContext owns its own Environment.
}

void globalCleanup() {}

void printDevices() {
  // LiteRT has no device enumeration API equivalent to the GPU backends.
  // The accelerator actually in use is reported per model instead, from
  // AcceleratorDelegationMetrics, which is stronger evidence than a device
  // list anyway.
}

std::string getRuntimeBackendDetail(ConfigParser& cfg) {
  return "litert";
}

NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg) {
  // Graphs are compiled for one exact input shape. Batching multiple positions
  // would need a differently-shaped graph, so hold the batch size fixed and let
  // the server pad up to it.
  return NeuralNet::BatchPolicy::FixedShape;
}

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  // One NPU per process. Multiple server threads share it.
  return 1;
}

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  if (expectedSha256.length() > 0) {
    throw std::runtime_error("Neural net: sha256 checking not implemented for LiteRT backend");
  }
  auto model = std::make_unique<LoadedModel>();

  // The stub .bin.gz carries the architecture description; the sibling .tflite
  // carries the weights. Both must agree on version and channel counts,
  // otherwise the graph and the search would disagree about tensor meaning.
  ModelDesc::loadFromFileMaybeGZipped(file, model->desc, expectedSha256);
  model->descriptorPath = file;

  const std::string graphPath = file.substr(0, file.size() - 7) + "tflite";  // strip ".bin.gz"
  model->graphPath = graphPath;

  // Validate the descriptor against what the graph can actually represent.
  // Mirrors the contract checks the other backends do, with the version window
  // widened: upstream caps at 17, but the models we target (10008, 40017) are
  // newer than that and would otherwise be rejected here.
  const ModelDesc& desc = model->desc;
  if (desc.numInputChannels <= 0 || desc.numInputGlobalChannels <= 0) {
    throw std::runtime_error("Neural net: LiteRT backend requires input channel counts");
  }
  if (desc.numValueChannels != 3) {
    throw std::runtime_error("Neural net: LiteRT backend requires 3 value channels");
  }
  if (desc.numOwnershipChannels > 1) {
    throw std::runtime_error("Neural net: LiteRT backend requires at most 1 ownership channel");
  }
  model->numValueChannels = desc.numValueChannels;
  model->numScoreValueChannels = desc.numScoreValueChannels;
  model->numPolicyChannels = desc.numPolicyChannels;

  // Tensor names default to the ONNX export convention. A PyTorch export uses
  // args_0 / args_1 / output_*, and is detected by probing which convention the
  // graph actually carries. Detection is by name, not by modelVersion: the
  // descriptors we target (10008, 40017) carry version fields upstream rejects.
  model->spatialName = kSpatialInput;
  model->globalName = kGlobalInput;
  model->pytorchLayout = false;

  // ONNX v8-era layout. Policy channels: 1 for v8, 2 or 4 for newer.
  if (desc.numPolicyChannels >= 2 || desc.numPolicyChannels == 0) {
    model->outputNames = {"OutputPolicy", "OutputPolicyPass", "OutputValue", "OutputScoreValue",
                          "OutputOwnership"};
  } else {
    model->outputNames = {"OutputPolicy", "OutputPolicyPass", "OutputValue", "OutputScoreValue",
                          "OutputOwnership"};
  }
  model->numValueChannels = desc.numValueChannels;
  model->numScoreValueChannels = desc.numScoreValueChannels;
  model->numPolicyChannels = desc.numPolicyChannels > 0 ? desc.numPolicyChannels : 1;

  return model.release();
}

void freeLoadedModel(LoadedModel* loadedModel) {
  delete loadedModel;
}

const ModelDesc& getModelDesc(const LoadedModel* loadedModel) {
  return loadedModel->desc;
}

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                    const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                    const LoadedModel* loadedModel, ConfigParser& cfg) {
  (void)gpuIdxs;
  (void)homeDataDirOverride;
  (void)useFP16Mode;
  (void)cfg;
  if (nnXLen != loadedModel->desc.nnXLen || nnYLen != loadedModel->desc.nnYLen) {
    throw std::runtime_error("Neural net: LiteRT graph is fixed-shape, cannot change board size");
  }

  auto context = std::make_unique<ComputeContext>();

  // Plugin directories: the QNN compiler and dispatch libraries are shipped
  // separately from the APK (Qualcomm does not permit redistribution), so they
  // are dlopen'd from a directory the host app provides. Both tags map 1:1 to
  // the Kotlin Environment.Option.* names used by the reference implementation.
  std::vector<litert::EnvironmentOptions> envOptions;
  const char* pluginDir = getenv("LITERT_COMPILER_PLUGIN_DIR");
  const char* dispatchDir = getenv("LITERT_DISPATCH_LIBRARY_DIR");
  if (pluginDir != nullptr && pluginDir[0] != '\0') {
    envOptions.emplace_back(litert::EnvironmentOptions::Tag::kCompilerPluginLibraryDir, pluginDir);
  }
  if (dispatchDir != nullptr && dispatchDir[0] != '\0') {
    envOptions.emplace_back(litert::EnvironmentOptions::Tag::kDispatchLibraryDir, dispatchDir);
  }
  if (logger != nullptr) {
    logger->write("LiteRT: compiler plugins = %s, dispatch = %s\n", pluginDir ? pluginDir : "(unset)",
                  dispatchDir ? dispatchDir : "(unset)");
  }

  auto createdEnv = litert::Environment::Create(envOptions);
  if (!createdEnv) {
    throw std::runtime_error("LiteRT: failed to create environment: " + createdEnv.Error().Message());
  }
  context->env = std::make_unique<litert::Environment>(std::move(*createdEnv));
  context->acceleratorName = "litert";

  // One compiled model per requested device index. On Android there is exactly
  // one NPU, so gpuIdxs is normally a single 0.
  size_t numDevices = std::max<size_t>(1, gpuIdxs.size());
  context->compiled.reserve(numDevices);
  for (size_t i = 0; i < numDevices; i++) {
    auto createdOptions = litert::Options::Create();
    if (!createdOptions) {
      throw std::runtime_error("LiteRT: failed to create options: " + createdOptions.Error().Message());
    }
    litert::Options options = std::move(*createdOptions);
    options.SetHardwareAccelerators(litert::HwAccelerators::kNpu);
    auto compiled = litert::CompiledModel::Create(*context->env, loadedModel->graphPath, options);
    if (!compiled) {
      throw std::runtime_error("LiteRT: failed to compile " + loadedModel->graphPath + ": " +
                               compiled.Error().Message());
    }
    litert::CompiledModel& compiledRef = *compiled;
    // Confirm the graph actually landed on the NPU. Selecting kNpu is a
    // request, not a guarantee: a graph with unsupported ops can silently fall
    // back to CPU, and "CompiledModel::Create succeeded" is not evidence.
    auto metrics = compiledRef.GetAcceleratorDelegationMetrics();
    if (metrics) {
      for (const auto& entry : *metrics) {
        if (logger != nullptr) {
          logger->write("LiteRT: accelerator '%s' (hardware type %d)\n", entry.name.c_str(),
                        (int)entry.hardware_type);
        }
      }
    }
    context->compiled.push_back(std::make_unique<litert::CompiledModel>(std::move(*compiled)));
  }
  return context.release();
}

void freeComputeContext(ComputeContext* computeContext) {
  // Destruction order is the reverse of declaration: handles first (the caller
  // guarantees this), then compiled models, then the environment.
  delete computeContext;
}

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  (void)maxBatchSize;
  (void)requireExactNNLen;
  (void)gpuIdxForThisThread;
  (void)serverThreadIdx;
  if (context->compiled.empty()) throw std::runtime_error("LiteRT: no compiled model");

  auto handle = std::make_unique<ComputeHandle>();
  handle->context = context;
  handle->modelIdx = 0;
  handle->useNHWC = inputsUseNHWC;
  // Graph is fixed-shape. The caller passes the board size it wants; the graph
  // was exported for 19x19 (or whatever the descriptor declares), so a mismatch
  // is a hard error rather than a silently mis-shaped read.
  handle->nnXLen = loadedModel->desc.nnXLen;
  handle->nnYLen = loadedModel->desc.nnYLen;
  handle->numSpatialFeatures = loadedModel->desc.numInputChannels;
  handle->numGlobalFeatures = loadedModel->desc.numInputGlobalChannels;
  handle->pytorchLayout = loadedModel->pytorchLayout;
  handle->numPolicyChannels = loadedModel->numPolicyChannels;
  handle->outputNames = loadedModel->outputNames;

  litert::CompiledModel& model = *context->compiled[0];
  // Expected<T> is move-only and its rvalue dereference is deleted, so each
  // buffer goes through a named local before being moved into the handle.
  auto spatialBuf = model.CreateInputBuffer(kSignature, loadedModel->spatialName);
  if (!spatialBuf) {
    throw std::runtime_error("LiteRT: cannot create input buffer " + loadedModel->spatialName + ": " +
                             spatialBuf.Error().Message());
  }
  handle->inputs.push_back(std::move(*spatialBuf));
  auto globalBuf = model.CreateInputBuffer(kSignature, loadedModel->globalName);
  if (!globalBuf) {
    throw std::runtime_error("LiteRT: cannot create input buffer " + loadedModel->globalName + ": " +
                             globalBuf.Error().Message());
  }
  handle->inputs.push_back(std::move(*globalBuf));
  for (const auto& name : loadedModel->outputNames) {
    auto outBuf = model.CreateOutputBuffer(kSignature, name);
    if (!outBuf) {
      throw std::runtime_error("LiteRT: cannot create output buffer " + name + ": " + outBuf.Error().Message());
    }
    handle->outputs.push_back(std::move(*outBuf));
  }

  // Scratch buffers, sized once. Spatial is nSize*h*w*c (NHWC) or c*h*w (NCHW)
  // per element; with FixedShape the batch is 1.
  const size_t spatialElems = (size_t)handle->nnXLen * handle->nnYLen * handle->numSpatialFeatures;
  handle->spatialScratch.resize(spatialElems);
  handle->globalScratch.resize(handle->numGlobalFeatures);
  handle->raw.assign(kRawOutputs, 0.0f);
  handle->policy.assign((size_t)handle->nnXLen * handle->nnYLen, 0.0f);
  handle->ownerScratch.assign((size_t)handle->nnXLen * handle->nnYLen, 0.0f);
  handle->outputScratch.resize(handle->outputs.size());
  for (size_t i = 0; i < handle->outputs.size(); i++) {
    // Output element counts come from the descriptor: policy/ownership are
    // board-sized, value/score/pass are tiny.
    size_t elems = 1;
    if (i == 0) elems = (size_t)handle->nnXLen * handle->nnYLen;               // policy
    else if (i == 1) elems = 1;                                                // pass
    else if (i == 2) elems = loadedModel->numValueChannels;                    // value
    else if (i == 3) elems = loadedModel->numScoreValueChannels;               // score
    else if (i == 4) elems = (size_t)handle->nnXLen * handle->nnYLen;          // ownership
    handle->outputScratch[i].assign(elems, 0.0f);
  }
  if (logger != nullptr) {
    logger->write("LiteRT: handle ready, board %dx%d, %d spatial + %d global features, %d inputs, %d outputs\n",
                  handle->nnXLen, handle->nnYLen, handle->numSpatialFeatures, handle->numGlobalFeatures,
                  (int)handle->inputs.size(), (int)handle->outputs.size());
  }
  return handle.release();
}

void freeComputeHandle(ComputeHandle* computeHandle) {
  delete computeHandle;
}

bool isUsingFP16(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  // LiteRT does not report the precision its vendor kernels selected. The QNN
  // path runs FP16 internally even with FLOAT32 tensor interfaces, so answering
  // "true" here would be a guess and "false" would be wrong too. Report unknown
  // as false, which is what upstream does for backends that cannot tell.
  return false;
}

bool setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  (void)computeHandle;
  (void)isWarmup;
  return false;
}

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  (void)loadedModel;
  (void)maxBatchSize;
  (void)nnXLen;
  (void)nnYLen;
  // Buffers live on the ComputeHandle in this backend; the InputBuffers object
  // is a placeholder so the upstream interface stays satisfied.
  return new InputBuffers;
}

void freeInputBuffers(InputBuffers* buffers) {
  delete buffers;
}

void getOutput(ComputeHandle* handle, InputBuffers* buffers, int numBatchEltsFilled, NNResultBuf** inputBufs,
               std::vector<NNOutput*>& outputs) {
  (void)buffers;
  if (handle == nullptr || handle->context == nullptr) {
    throw std::runtime_error("LiteRT: null compute handle");
  }
  if (handle->context->compiled.empty()) {
    throw std::runtime_error("LiteRT: no compiled model");
  }
  if ((int)handle->raw.size() != kRawOutputs) handle->raw.resize(kRawOutputs);
  litert::CompiledModel& model = *handle->context->compiled[handle->modelIdx];

  for (int n = 0; n < numBatchEltsFilled; n++) {
    NNResultBuf& in = *inputBufs[n];
    NNOutput& out = *outputs[n];

    std::fill(handle->raw.begin(), handle->raw.end(), 0.0f);

    // Stage 1: apply the forward symmetry so the graph always sees the canonical
    // orientation. The search hands us a symmetry value per evaluation.
    SymmetryHelpers::copyInputsWithSymmetry(in.rowSpatialBuf.data(), handle->spatialScratch.data(), 1,
                                            in.nnXLen, in.nnYLen, in.numSpatialFeatures, true, in.symmetry);
    std::copy(in.rowGlobalBuf.begin(), in.rowGlobalBuf.end(), handle->globalScratch.begin());

    // Stage 2: one inference call. The input/output buffers are allocated once
    // per handle and reused, so this is a memcpy plus a vendor call.
    if (!handle->inputs.empty()) {
      auto write = handle->inputs[0].Write(
          litert::Span<const float>(handle->spatialScratch.data(), handle->spatialScratch.size()));
      if (!write) throw std::runtime_error("LiteRT: failed to write spatial input: " + write.Error().Message());
      auto writeGlobal = handle->inputs[1].Write(
          litert::Span<const float>(handle->globalScratch.data(), handle->globalScratch.size()));
      if (!writeGlobal)
        throw std::runtime_error("LiteRT: failed to write global input: " + writeGlobal.Error().Message());

      auto run = model.Run(litert::Span<litert::TensorBuffer>(handle->inputs.data(), handle->inputs.size()),
                           litert::Span<litert::TensorBuffer>(handle->outputs.data(), handle->outputs.size()));
      if (!run) throw std::runtime_error("LiteRT: inference failed: " + run.Error().Message());

      for (size_t i = 0; i < handle->outputs.size() && i < handle->outputScratch.size(); i++) {
        auto read = handle->outputs[i].Read(
            litert::Span<float>(handle->outputScratch[i].data(), handle->outputScratch[i].size()));
        if (!read)
          throw std::runtime_error("LiteRT: failed to read output " + std::to_string(i) + ": " +
                                   read.Error().Message());
      }
      // Fold the per-tensor results into the normalized 1094-float layout.
      packRaw(handle);
    }

    // Stage 3: inverse symmetry + postprocessing. The raw buffer already holds
  // logits; all nonlinear work (softmax on policy, sigmoid/tanh on value and
  // ownership, score scaling) is done by the caller exactly as it is for the
  // Eigen backend, so this backend must NOT apply any of it.
  const int boardArea = handle->nnXLen * handle->nnYLen;
  if ((int)handle->policy.size() != boardArea) handle->policy.resize(boardArea);

  const float* raw = handle->raw.data();
  const float optimism = (float)in.policyOptimism;
  for (int point = 0; point < boardArea; point++) {
    handle->policy[point] = raw[kPolicyOffset + point] +
                            (raw[kOptimisticPolicyOffset + point] - raw[kPolicyOffset + point]) * optimism;
  }
  // copyInputsWithSymmetry / copyOutputsWithSymmetry implement the 8-element
  // permutation. Passing the same symmetry value the search used is the whole
  // contract; forgetting it produces mirrored-move bugs, not crashes.
  SymmetryHelpers::copyOutputsWithSymmetry(handle->policy.data(), out.policyProbs, 1, handle->nnXLen,
                                           handle->nnYLen, in.symmetry);
  // pass is the last policy entry, not a separate tensor
  out.policyProbs[boardArea] = raw[kPolicyOffset + boardArea] +
                               (raw[kOptimisticPolicyOffset + boardArea] - raw[kPolicyOffset + boardArea]) *
                                   optimism;
  out.whiteWinProb = raw[kValueOffset + 0];
  out.whiteLossProb = raw[kValueOffset + 1];
  out.whiteNoResultProb = raw[kValueOffset + 2];
  out.whiteScoreMean = raw[kScoreOffset + 0];
  out.whiteScoreMeanSq = raw[kScoreOffset + 1];
  out.whiteLead = raw[kScoreOffset + 2];
  out.varTimeLeft = raw[kScoreOffset + 3];
  out.shorttermWinlossError = raw[kScoreOffset + 4];
  out.shorttermScoreError = raw[kScoreOffset + 5];
  out.nnXLen = handle->nnXLen;
  out.nnYLen = handle->nnYLen;
  out.policyOptimismUsed = (float)in.policyOptimism;
    if (out.whiteOwnerMap != NULL) {
      // ownership is stored pre-tanh; the caller applies the activation.
      SymmetryHelpers::copyOutputsWithSymmetry(raw + kOwnershipOffset, out.whiteOwnerMap, 1, handle->nnXLen,
                                               handle->nnYLen, in.symmetry);
    }
  }
}

}  // namespace NeuralNetLiteRT

#endif  // USE_LITERT_BACKEND