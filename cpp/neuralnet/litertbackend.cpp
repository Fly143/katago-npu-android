#include "../neuralnet/litertbackend.h"

#ifdef USE_LITERT_BACKEND

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"

namespace NeuralNetLiteRT {

namespace {

// Logger::write takes a std::string and appends the newline itself; there is no
// printf-style overload, so every message is formatted first.
void logLine(Logger* logger, const std::string& s) {
  if (logger != nullptr) logger->write(s);
}

std::string envOrEmpty(const char* name) {
  const char* v = getenv(name);
  return v != nullptr ? std::string(v) : std::string();
}

bool fileExists(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return (bool)f;
}

std::string dirOf(const std::string& p) {
  const size_t pos = p.find_last_of("/\\");
  return pos == std::string::npos ? std::string(".") : p.substr(0, pos);
}

// "kata1.bin.gz" -> "kata1.tflite"
std::string siblingTflite(const std::string& modelPath) {
  std::string base = modelPath;
  if (base.size() > 7 && base.compare(base.size() - 7, 7, ".bin.gz") == 0) base.resize(base.size() - 7);
  else if (base.size() > 3 && base.compare(base.size() - 3, 3, ".gz") == 0) base.resize(base.size() - 3);
  return base + ".tflite";
}

size_t elementSize(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeFloat32:
    case kLiteRtElementTypeInt32:
    case kLiteRtElementTypeUInt32:
      return 4;
    case kLiteRtElementTypeFloat16:
    case kLiteRtElementTypeInt16:
    case kLiteRtElementTypeUInt16:
    case kLiteRtElementTypeBFloat16:
      return 2;
    case kLiteRtElementTypeInt8:
    case kLiteRtElementTypeUInt8:
      return 1;
    case kLiteRtElementTypeInt64:
    case kLiteRtElementTypeUInt64:
    case kLiteRtElementTypeFloat64:
      return 8;
    default:
      return 0;
  }
}

const char* elementTypeName(LiteRtElementType t) {
  switch (t) {
    case kLiteRtElementTypeFloat32: return "float32";
    case kLiteRtElementTypeFloat16: return "float16";
    case kLiteRtElementTypeInt8: return "int8";
    case kLiteRtElementTypeUInt8: return "uint8";
    case kLiteRtElementTypeInt32: return "int32";
    case kLiteRtElementTypeInt64: return "int64";
    default: return "other";
  }
}

const char* bufferTypeName(LiteRtTensorBufferType t) {
  switch (t) {
    case kLiteRtTensorBufferTypeHostMemory: return "host";
    case kLiteRtTensorBufferTypeAhwb: return "ahwb";
    case kLiteRtTensorBufferTypeIon: return "ion";
    case kLiteRtTensorBufferTypeDmaBuf: return "dmabuf";
    case kLiteRtTensorBufferTypeFastRpc: return "fastrpc";
    case kLiteRtTensorBufferTypeOpenClBuffer: return "opencl";
    case kLiteRtTensorBufferTypeGlBuffer: return "gl";
    default: return "other";
  }
}

// Every LiteRt call returns a status; a non-OK status is never recoverable here
// (no partial state to roll back), so turn it into an exception with the
// human-readable string the library provides.
[[noreturn]] void fail(const std::string& what, LiteRtStatus st) {
  std::string msg = "LiteRT: " + what;
  const char* s = (st == kLiteRtStatusOk) ? nullptr : LiteRtGetStatusString(st);
  if (s != nullptr) msg += ": ";
  if (s != nullptr) msg += s;
  throw std::runtime_error(msg);
}

void require(LiteRtStatus st, const std::string& what) {
  if (st != kLiteRtStatusOk) fail(what, st);
}

float quantize(float x, float scale, int64_t zeroPoint) {
  if (scale <= 0.0f) return x;  // unquantized tensor
  const long double q = (long double)x / (long double)scale + (long double)zeroPoint;
  if (q > 127.0L) return 127.0f;
  if (q < -128.0L) return -128.0f;
  return (float)q;
}

// Writes n floats into a slot, converting to the tensor's element type when the
// graph is quantized. Writing floats into an int8 tensor would not error -- it
// would silently produce garbage and an engine that plays like it has no idea
// what it is doing, so the conversion is mandatory, not an optimisation.
void writeFloats(BufferSlot& slot, const float* src, size_t n) {
  if (slot.host == nullptr) throw std::runtime_error("LiteRT: cannot write to a non-host-addressable buffer");
  if (slot.elementType == kLiteRtElementTypeFloat32) {
    if (n > slot.size / sizeof(float)) throw std::runtime_error("LiteRT: input buffer too small");
    memcpy(slot.host, src, n * sizeof(float));
    return;
  }
  if (slot.elementType == kLiteRtElementTypeInt8 || slot.elementType == kLiteRtElementTypeUInt8) {
    if (n > slot.size) throw std::runtime_error("LiteRT: input buffer too small");
    int8_t* d = (int8_t*)slot.host;
    for (size_t i = 0; i < n; i++) {
      const float q = quantize(src[i], slot.scale, slot.zeroPoint);
      d[i] = (int8_t)(q < 0.0f ? q - 0.5f : q + 0.5f);
    }
    return;
  }
  throw std::runtime_error(std::string("LiteRT: unsupported input element type ") +
                           elementTypeName(slot.elementType));
}

void readFloats(const BufferSlot& slot, float* dst, size_t n) {
  if (slot.host == nullptr) throw std::runtime_error("LiteRT: cannot read from a non-host-addressable buffer");
  if (slot.elementType == kLiteRtElementTypeFloat32) {
    memcpy(dst, slot.host, n * sizeof(float));
    return;
  }
  if (slot.elementType == kLiteRtElementTypeInt8 || slot.elementType == kLiteRtElementTypeUInt8) {
    const int8_t* s = (const int8_t*)slot.host;
    for (size_t i = 0; i < n; i++) {
      if (!slot.perTensorQuantized) {
        dst[i] = (float)s[i];
      } else {
        dst[i] = ((float)s[i] - (float)slot.zeroPoint) * slot.scale;
      }
    }
    return;
  }
  throw std::runtime_error(std::string("LiteRT: unsupported output element type ") +
                           elementTypeName(slot.elementType));
}

// Creates one buffer for the tensor at (signature, index) and leaves a host
// mapping in slot.host.
//
// The buffer type is negotiated, not assumed: the Qualcomm dispatch only
// accepts the types it advertises (typically AHWB or FastRPC, not host memory),
// and asking for the wrong one fails at run time rather than here. We take the
// first type the compiled model says it supports, preferring host memory
// because that is the only one that needs no further mapping.
void createSlot(ComputeContext* ctx, int index, bool isInput, LiteRtTensor tensor, BufferSlot& slot) {
  LiteRtRankedTensorType rtt;
  rtt.element_type = kLiteRtElementTypeNone;
  require(LiteRtGetRankedTensorType(tensor, &rtt), "LiteRtGetRankedTensorType");
  slot.elementType = rtt.element_type;

  LiteRtQuantizationPerTensor q;
  q.scale = 1.0f;
  q.zero_point = 0;
  if (LiteRtGetPerTensorQuantization(tensor, &q) == kLiteRtStatusOk) {
    slot.scale = q.scale;
    slot.zeroPoint = q.zero_point;
    slot.perTensorQuantized = (q.scale != 1.0f || q.zero_point != 0);
  }

  LiteRtTensorBufferRequirements reqs = nullptr;
  if (isInput) {
    require(LiteRtGetCompiledModelInputBufferRequirements(ctx->compiled, ctx->signatureIndex, index, &reqs),
            "LiteRtGetCompiledModelInputBufferRequirements");
  } else {
    require(LiteRtGetCompiledModelOutputBufferRequirements(ctx->compiled, ctx->signatureIndex, index, &reqs),
            "LiteRtGetCompiledModelOutputBufferRequirements");
  }

  int numTypes = 0;
  require(LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes(reqs, &numTypes),
          "LiteRtGetNumTensorBufferRequirementsSupportedBufferTypes");

  // Host memory first: no mapping needed, and it is what the CPU path wants.
  static const LiteRtTensorBufferType kPreference[] = {
    kLiteRtTensorBufferTypeHostMemory,
    kLiteRtTensorBufferTypeAhwb,
    kLiteRtTensorBufferTypeDmaBuf,
    kLiteRtTensorBufferTypeFastRpc,
    kLiteRtTensorBufferTypeIon,
  };

  LiteRtTensorBufferType chosen = kLiteRtTensorBufferTypeUnknown;
  for (size_t p = 0; p < sizeof(kPreference) / sizeof(kPreference[0]) && chosen == kLiteRtTensorBufferTypeUnknown;
       p++) {
    for (int i = 0; i < numTypes; i++) {
      LiteRtTensorBufferType t = kLiteRtTensorBufferTypeUnknown;
      if (LiteRtGetTensorBufferRequirementsSupportedTensorBufferType(reqs, i, &t) == kLiteRtStatusOk && t == kPreference[p]) {
        chosen = t;
        break;
      }
    }
  }
  if (chosen == kLiteRtTensorBufferTypeUnknown) {
    throw std::runtime_error("LiteRT: no usable buffer type among the ones the compiled model advertises");
  }

  size_t reqSize = 0;
  require(LiteRtGetTensorBufferRequirementsBufferSize(reqs, &reqSize), "LiteRtGetTensorBufferRequirementsBufferSize");
  size_t tensorSize = 0;
  LiteRtGetNumLayoutElements(&rtt.layout, &tensorSize);
  size_t esize = elementSize(rtt.element_type);
  if (esize == 0) throw std::runtime_error("LiteRT: tensor has an unsupported element type");
  size_t bytes = tensorSize * esize;
  if (reqSize > bytes) bytes = reqSize;

  require(LiteRtCreateManagedTensorBuffer(ctx->env, chosen, &rtt, bytes, &slot.buffer),
          "LiteRtCreateManagedTensorBuffer");
  slot.size = bytes;

  // One lock for the handle's lifetime. Locking per evaluation would re-map on
  // every move; the accelerator path is dominated by the run itself, so the
  // saving is small, but the per-eval lock/unlock pair is not free either.
  void* addr = nullptr;
  require(LiteRtLockTensorBuffer(slot.buffer, &addr, kLiteRtTensorBufferLockModeReadWrite),
          "LiteRtLockTensorBuffer");
  slot.host = addr;
  slot.locked = (addr != nullptr);
}

void destroySlots(std::vector<BufferSlot>& slots) {
  for (size_t i = 0; i < slots.size(); i++) {
    if (slots[i].buffer != nullptr) {
      if (slots[i].locked) LiteRtUnlockTensorBuffer(slots[i].buffer);
      LiteRtDestroyTensorBuffer(slots[i].buffer);
      slots[i].buffer = nullptr;
      slots[i].host = nullptr;
    }
  }
}

// Assembles the per-tensor read results into the 1094-float layout every
// backend shares. Two export conventions exist:
//   ONNX    : inputs InputSpatial/InputGlobal, outputs named Output*
//   PyTorch : inputs args_0/args_1,            outputs named output_0..output_4
// The discriminator is the actual tensor names, not modelVersion: the
// descriptors we target (10008, 40017) carry version fields upstream rejects.
void packRaw(ComputeHandle* h) {
  std::fill(h->raw.begin(), h->raw.end(), 0.0f);
  const int area = h->nnXLen * h->nnYLen;
  if (h->outputTensors.empty()) return;

  const std::vector<float>& pol = h->outputTensors[0];
  const size_t polCount = pol.size();

  auto copyInto = [&](int offset, size_t tensorIdx, size_t maxCount) {
    if (tensorIdx >= h->outputTensors.size()) return;
    const std::vector<float>& src = h->outputTensors[tensorIdx];
    const size_t n = src.size() < maxCount ? src.size() : maxCount;
    std::copy(src.begin(), src.begin() + n, h->raw.begin() + offset);
  };

  if (!h->pytorchLayout) {
    // ONNX order: policy, pass, value, scoreValue, ownership
    const int P = h->numPolicyChannels > 0 ? h->numPolicyChannels : 1;
    if (P <= 1) {
      const size_t n = polCount < (size_t)area ? polCount : (size_t)area;
      std::copy(pol.begin(), pol.begin() + n, h->raw.begin() + kPolicyOffset);
      std::copy(pol.begin(), pol.begin() + n, h->raw.begin() + kOptimisticPolicyOffset);
    } else {
      // Interleaved [policy, optimistic] pairs; extra channels are auxiliary heads.
      for (int i = 0; i < area && (size_t)(i * P + 1) < polCount; i++) {
        h->raw[kPolicyOffset + i] = pol[(size_t)i * P + 0];
        h->raw[kOptimisticPolicyOffset + i] = pol[(size_t)i * P + 1];
      }
    }
    const float pass =
      (h->outputTensors.size() > 1 && !h->outputTensors[1].empty()) ? h->outputTensors[1][0] : 0.0f;
    h->raw[kPolicyOffset + area] = pass;
    h->raw[kOptimisticPolicyOffset + area] = pass;
    copyInto(kValueOffset, 2, 3);
    copyInto(kScoreOffset, 3, 6);
    copyInto(kOwnershipOffset, 4, (size_t)area);
    return;
  }

  // PyTorch: output_0 = policy [1, C, 362] (C = 6 or 8), output_1 = value [1,3],
  // output_2 = misc [1,10], output_3 = more-misc [1,8], output_4 = ownership.
  // Channels 0 and 5 are the search policies; the rest are auxiliary heads.
  const int channels = h->numPolicyChannels >= 8 ? 8 : 6;
  const size_t plane = (size_t)area + 1;
  for (int i = 0; i <= area && (size_t)i < polCount; i++) {
    h->raw[kPolicyOffset + i] = pol[i];
    if (channels > 5 && (size_t)(5 * plane) + (size_t)i < polCount) {
      h->raw[kOptimisticPolicyOffset + i] = pol[(size_t)5 * plane + (size_t)i];
    } else {
      h->raw[kOptimisticPolicyOffset + i] = pol[i];
    }
  }
  copyInto(kValueOffset, 1, 3);
  copyInto(kScoreOffset, 2, 4);
  copyInto(kOwnershipOffset, 4, (size_t)area);
}

}  // namespace

void globalInitialize() {
  // Nothing process-wide: the environment is per-context, so a second context
  // can use different dispatch libraries without ordering constraints.
}

void globalCleanup() {}

void printDevices() {
  // Deliberately silent. Enumerating accelerators requires an environment,
  // which requires the dispatch library, which may not be present; that is
  // discovered in createComputeContext and reported there.
}

std::string getRuntimeBackendDetail(ConfigParser& cfg) { (void)cfg; return "litert"; }

NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg) {
  (void)cfg;
  // Graphs are compiled for one board size, so batching beyond 1 is not free.
  return NeuralNet::BatchPolicy::FixedShape;
}

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  (void)gpuIdxByServerThread;
  return 1;
}

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  auto model = std::make_unique<LoadedModel>();
  ModelDesc::loadFromFileMaybeGZipped(file, model->desc, expectedSha256);
  model->descriptorPath = file;
  model->graphPath = siblingTflite(file);

  if (!fileExists(model->graphPath)) {
    throw std::runtime_error("Neural net: LiteRT backend needs a sibling graph, but " + model->graphPath +
                             " does not exist");
  }

  model->numValueChannels = model->desc.numValueChannels;
  model->numScoreValueChannels = model->desc.numScoreValueChannels;
  model->numPolicyChannels = model->desc.numPolicyChannels > 0 ? model->desc.numPolicyChannels : 1;
  model->pytorchLayout = false;  // confirmed against real tensor names in createComputeContext

  return model.release();
}

void freeLoadedModel(LoadedModel* loadedModel) { delete loadedModel; }

const ModelDesc& getModelDesc(const LoadedModel* loadedModel) { return loadedModel->desc; }

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                    const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                    const LoadedModel* loadedModel, ConfigParser& cfg) {
  (void)gpuIdxs;
  (void)homeDataDirOverride;
  (void)useFP16Mode;
  (void)cfg;

  auto ctx = std::make_unique<ComputeContext>();

  // Where libLiteRt dlopen's the vendor dispatch library from. Default to the
  // model's own directory: on device the model, the dispatch library and the
  // QNN runtime are normally pushed together.
  std::string dispatchDir = envOrEmpty("LITERT_DISPATCH_LIB_DIR");
  if (dispatchDir.empty()) dispatchDir = dirOf(loadedModel->graphPath);

  LiteRtEnvOption opt;
  opt.tag = kLiteRtEnvOptionTagDispatchLibraryDir;
  opt.value.type = kLiteRtAnyTypeString;
  opt.value.str_value = dispatchDir.c_str();

  require(LiteRtCreateEnvironment(1, &opt, &ctx->env), "LiteRtCreateEnvironment");

  require(LiteRtCreateModelFromFile(ctx->env, loadedModel->graphPath.c_str(), &ctx->model),
          "LiteRtCreateModelFromFile");

  require(LiteRtCreateOptions(&ctx->options), "LiteRtCreateOptions");
  // NPU only. CPU is the fallback, and it is reachable without going through
  // this backend at all (hybrid dispatches to Eigen for that).
  require(LiteRtSetOptionsHardwareAccelerators(ctx->options, kLiteRtHwAcceleratorNpu),
          "LiteRtSetOptionsHardwareAccelerators(Npu)");

  require(LiteRtCreateCompiledModel(ctx->env, ctx->model, ctx->options, &ctx->compiled),
          "LiteRtCreateCompiledModel");

  bool fully = false;
  if (LiteRtCompiledModelIsFullyAccelerated(ctx->compiled, &fully) == kLiteRtStatusOk && logger != nullptr) {
    logLine(logger, "LiteRT: compiled " + loadedModel->graphPath + ", fully accelerated: " +
                      (fully ? "yes" : "no"));
    if (!fully) {
      logLine(logger,
              "LiteRT: warning: the graph is only partly on the NPU; some ops fell back to the CPU. "
              "Check that libLiteRtDispatch_Qualcomm.so matches this SoC's Hexagon version.");
    }
  }
  ctx->acceleratorName = "NPU";
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;
  logLine(logger, "LiteRT: dispatch dir " + dispatchDir);

  // Pick the signature and record the real tensor names. This is also where the
  // export convention is decided, because the names are ground truth.
  LiteRtParamIndex numSignatures = 0;
  require(LiteRtGetNumModelSignatures(ctx->model, &numSignatures), "LiteRtGetNumModelSignatures");
  if (numSignatures == 0) throw std::runtime_error("LiteRT: graph has no signature");

  LiteRtSignature signature = nullptr;
  require(LiteRtGetModelSignature(ctx->model, 0, &signature), "LiteRtGetModelSignature");
  ctx->signatureIndex = 0;

  LiteRtParamIndex numInputs = 0;
  require(LiteRtGetNumSignatureInputs(signature, &numInputs), "LiteRtGetNumSignatureInputs");
  for (LiteRtParamIndex i = 0; i < numInputs; i++) {
    const char* name = nullptr;
    require(LiteRtGetSignatureInputName(signature, i, &name), "LiteRtGetSignatureInputName");
    ctx->inputNames.push_back(name != nullptr ? name : "");
  }

  LiteRtParamIndex numOutputs = 0;
  require(LiteRtGetNumSignatureOutputs(signature, &numOutputs), "LiteRtGetNumSignatureOutputs");
  for (LiteRtParamIndex i = 0; i < numOutputs; i++) {
    const char* name = nullptr;
    require(LiteRtGetSignatureOutputName(signature, i, &name), "LiteRtGetSignatureOutputName");
    ctx->outputNames.push_back(name != nullptr ? name : "");
  }

  // PyTorch exports name outputs output_*; ONNX exports use Output*.
  // PyTorch exports name outputs output_*; ONNX exports use Output*.
  ctx->pytorchLayout = !ctx->outputNames.empty() && ctx->outputNames[0].rfind("output_", 0) == 0;

  if (logger != nullptr) {
    std::string inNames, outNames;
    for (size_t i = 0; i < ctx->inputNames.size(); i++) {
      if (i) inNames += ", ";
      inNames += ctx->inputNames[i];
    }
    for (size_t i = 0; i < ctx->outputNames.size(); i++) {
      if (i) outNames += ", ";
      outNames += ctx->outputNames[i];
    }
    logLine(logger, "LiteRT: " + std::string(ctx->pytorchLayout ? "pytorch" : "onnx") + " layout, inputs [" +
                      inNames + "], outputs [" + outNames + "]");
  }

  return ctx.release();
}

void freeComputeContext(ComputeContext* computeContext) {
  if (computeContext == nullptr) return;
  if (computeContext->compiled != nullptr) LiteRtDestroyCompiledModel(computeContext->compiled);
  if (computeContext->options != nullptr) LiteRtDestroyOptions(computeContext->options);
  if (computeContext->model != nullptr) LiteRtDestroyModel(computeContext->model);
  if (computeContext->env != nullptr) LiteRtDestroyEnvironment(computeContext->env);
  delete computeContext;
}

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  (void)maxBatchSize;
  (void)requireExactNNLen;
  (void)gpuIdxForThisThread;
  (void)serverThreadIdx;

  if (context->compiled == nullptr) throw std::runtime_error("LiteRT: no compiled model");

  auto h = std::make_unique<ComputeHandle>();
  h->context = context;
  // ModelDesc does not carry the board size; it is a per-call parameter of
  // createComputeContext, so the context is where it lives.
  h->nnXLen = context->nnXLen;
  h->nnYLen = context->nnYLen;
  h->numSpatialFeatures = loadedModel->desc.numInputChannels;
  h->numGlobalFeatures = loadedModel->desc.numInputGlobalChannels;
  h->useNHWC = inputsUseNHWC;
  h->pytorchLayout = context->pytorchLayout;
  h->numPolicyChannels = loadedModel->numPolicyChannels;
  h->outputNames = context->outputNames;

  // One signature, one subgraph: the graphs we export are batch-1 and single.
  LiteRtSignature signature = nullptr;
  require(LiteRtGetModelSignature(context->model, context->signatureIndex, &signature), "LiteRtGetModelSignature");

  LiteRtParamIndex numInputs = 0;
  require(LiteRtGetNumSignatureInputs(signature, &numInputs), "LiteRtGetNumSignatureInputs");
  for (LiteRtParamIndex i = 0; i < numInputs; i++) {
    LiteRtTensor tensor = nullptr;
    require(LiteRtGetSignatureInputTensorByIndex(signature, i, &tensor), "LiteRtGetSignatureInputTensorByIndex");
    BufferSlot slot;
    createSlot(context, (int)i, true, tensor, slot);
    h->inputs.push_back(slot);
  }

  LiteRtParamIndex numOutputs = 0;
  require(LiteRtGetNumSignatureOutputs(signature, &numOutputs), "LiteRtGetNumSignatureOutputs");
  for (LiteRtParamIndex i = 0; i < numOutputs; i++) {
    LiteRtTensor tensor = nullptr;
    require(LiteRtGetSignatureOutputTensorByIndex(signature, i, &tensor), "LiteRtGetSignatureOutputTensorByIndex");
    BufferSlot slot;
    createSlot(context, (int)i, false, tensor, slot);
    h->outputs.push_back(slot);
  }

  h->raw.assign(kRawOutputs, 0.0f);
  h->policy.assign((size_t)h->nnXLen * h->nnYLen, 0.0f);

  {
    std::string line = "LiteRT: handle ready, board " + std::to_string(h->nnXLen) + "x" +
                       std::to_string(h->nnYLen) + ", " + std::to_string(h->inputs.size()) + " inputs [";
    for (size_t i = 0; i < h->inputs.size(); i++) {
      if (i) line += ", ";
      line += elementTypeName(h->inputs[i].elementType);
    }
    line += "], " + std::to_string(h->outputs.size()) + " outputs";
    logLine(logger, line);
  }

  return h.release();
}

void freeComputeHandle(ComputeHandle* computeHandle) {
  if (computeHandle == nullptr) return;
  destroySlots(computeHandle->inputs);
  destroySlots(computeHandle->outputs);
  delete computeHandle;
}

bool isUsingFP16(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  // The graph is quantized to int8; nothing here runs in FP16.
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
  return new InputBuffers;
}

void freeInputBuffers(InputBuffers* buffers) { delete buffers; }

void getOutput(ComputeHandle* h, InputBuffers* buffers, int numBatchEltsFilled, NNResultBuf** inputBufs,
               std::vector<NNOutput*>& outputs) {
  (void)buffers;

  // Fixed-shape graphs are batch-1; a larger batch would need a different graph.
  if (numBatchEltsFilled != 1) {
    throw std::runtime_error("LiteRT: this backend is batch-1 only, got " + std::to_string(numBatchEltsFilled));
  }
  if (h->inputs.size() < 2) throw std::runtime_error("LiteRT: graph has fewer than 2 inputs");
  if (h->outputs.empty()) throw std::runtime_error("LiteRT: graph has no outputs");

  NNResultBuf* in = inputBufs[0];

  // Stage 1: apply the requested symmetry to the input features. Done here
  // rather than by the accelerator so the graph stays small and identical for
  // all eight symmetries.
  std::vector<float> spatial((size_t)h->nnXLen * h->nnYLen * h->numSpatialFeatures);
  SymmetryHelpers::copyInputsWithSymmetry(in->rowSpatialBuf.data(), spatial.data(), 1, h->nnYLen, h->nnXLen,
                                          h->numSpatialFeatures, h->useNHWC, in->symmetry);
  writeFloats(h->inputs[0], spatial.data(), spatial.size());

  if (h->numGlobalFeatures > 0 && in->rowGlobalBuf.size() >= (size_t)h->numGlobalFeatures) {
    std::vector<float> global((size_t)h->numGlobalFeatures);
    SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1, h->numGlobalFeatures,
                                            false, in->symmetry);
    writeFloats(h->inputs[1], global.data(), global.size());
  }

  // Stage 2: one inference call.
  std::vector<LiteRtTensorBuffer> inBufs;
  inBufs.reserve(h->inputs.size());
  for (size_t i = 0; i < h->inputs.size(); i++) inBufs.push_back(h->inputs[i].buffer);

  std::vector<LiteRtTensorBuffer> outBufs;
  outBufs.reserve(h->outputs.size());
  for (size_t i = 0; i < h->outputs.size(); i++) outBufs.push_back(h->outputs[i].buffer);

  require(LiteRtRunCompiledModel(h->context->compiled, h->context->signatureIndex, inBufs.size(), inBufs.data(),
                                 outBufs.size(), outBufs.data()),
          "LiteRtRunCompiledModel");

  // Stage 3: read the outputs back as floats, one vector per graph output in
  // graph order. Keeping them separate (rather than concatenating) is what lets
  // packRaw tell the policy tensor from the value tensor.
  h->outputTensors.assign(h->outputs.size(), std::vector<float>());
  for (size_t i = 0; i < h->outputs.size(); i++) {
    const size_t esize = elementSize(h->outputs[i].elementType);
    if (esize == 0) continue;
    const size_t count = h->outputs[i].size / esize;
    h->outputTensors[i].assign(count, 0.0f);
    readFloats(h->outputs[i], h->outputTensors[i].data(), count);
  }

  // Stage 4: inverse symmetry and postprocessing. The raw buffer holds logits;
  // no activation is applied here, matching the Eigen backend, because the
  // caller does softmax / tanh / sigmoid.
  packRaw(h);

  const int area = h->nnXLen * h->nnYLen;
  const float* raw = h->raw.data();
  const float optimism = (float)in->policyOptimism;

  if ((int)h->policy.size() != area) h->policy.resize(area);
  for (int point = 0; point < area; point++) {
    h->policy[point] = raw[kPolicyOffset + point] +
                       (raw[kOptimisticPolicyOffset + point] - raw[kPolicyOffset + point]) * optimism;
  }

  NNOutput& out = *outputs[0];
  SymmetryHelpers::copyOutputsWithSymmetry(h->policy.data(), out.policyProbs, 1, h->nnYLen, h->nnXLen,
                                           in->symmetry);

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
  out.nnXLen = h->nnXLen;
  out.nnYLen = h->nnYLen;
  out.policyOptimismUsed = (float)in->policyOptimism;

  if (in->includeOwnerMap && out.whiteOwnerMap != NULL) {
    SymmetryHelpers::copyOutputsWithSymmetry(raw + kOwnershipOffset, out.whiteOwnerMap, 1, h->nnYLen, h->nnXLen,
                                             in->symmetry);
  }
  (void)area;
}

}  // namespace NeuralNetLiteRT

#endif  // USE_LITERT_BACKEND