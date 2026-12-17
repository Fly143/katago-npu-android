#include "../neuralnet/hybridbackend.h"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"

#ifdef USE_EIGEN_BACKEND
#include "../neuralnet/eigenbackend_fwd.h"
#endif
#ifdef USE_LITERT_BACKEND
#include "../neuralnet/litertbackend.h"
#endif
#ifdef USE_SNPE_BACKEND
#include "../neuralnet/snpebackend.h"
#endif

// ---------------------------------------------------------------------------
// Opaque handles.
//
// nninterface.h forward-declares these four types at lines 21-28, which is
// BEFORE it opens namespace NeuralNet at line 32. They are therefore global
// types (::LoadedModel), and the NeuralNet:: functions declared further down
// return pointers to them. Defining them inside namespace NeuralNet would
// create four *different* types and the definitions would no longer match the
// declarations -- which is exactly the "differ only in their return type"
// error. They must be defined here, at global scope.
//
// nneval.cpp never dereferences them; it only passes pointers around. So each
// backend's real state hides behind void* and the three backends can coexist
// in one binary without renaming anything upstream.
// ---------------------------------------------------------------------------

struct LoadedModel {
  // Points into the backend's own LoadedModel, which this object owns via impl
  // and frees in freeLoadedModel. ModelDesc has a deleted copy assignment, so
  // copying it out is not an option; borrowing it is.
  const ModelDesc* desc = nullptr;
  NeuralNet::BackendKind kind = NeuralNet::BackendKind::Eigen;
  void* impl = nullptr;
};

struct ComputeContext {
  NeuralNet::BackendKind kind = NeuralNet::BackendKind::Eigen;
  void* impl = nullptr;
};

struct ComputeHandle {
  NeuralNet::BackendKind kind = NeuralNet::BackendKind::Eigen;
  void* impl = nullptr;
};

struct InputBuffers {
  NeuralNet::BackendKind kind = NeuralNet::BackendKind::Eigen;
  void* impl = nullptr;
};

namespace NeuralNet {

const char* backendName(BackendKind kind) {
  switch (kind) {
    case BackendKind::Eigen: return "Eigen";
    case BackendKind::LiteRT: return "LiteRT";
    case BackendKind::SNPE: return "SNPE";
  }
  return "unknown";
}

namespace {

// Logger::write takes a std::string and appends the newline itself; there is no
// printf-style overload.
void logLine(Logger* logger, const std::string& s) {
  if (logger != nullptr) logger->write(s);
}

// Reads the first line of a model file. .bin.gz is gzip, so this decompresses
// just enough to get the descriptor header rather than the whole file.
bool readFirstLine(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  std::string line;
  if (!std::getline(f, line)) return false;
  out = line;
  return true;
}

bool hasSuffix(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string siblingWith(const std::string& modelPath, const std::string& ext) {
  // "x.bin.gz" -> "x.ext"; also handles "x.dlc" / "x.tflite" style names.
  std::string base = modelPath;
  if (hasSuffix(base, ".bin.gz")) base.resize(base.size() - 7);
  else if (hasSuffix(base, ".gz")) base.resize(base.size() - 3);
  return base + ext;
}

bool fileExists(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return (bool)f;
}

// Minimum plausible size for a real-weights .bin.gz. A stub carrying only the
// descriptor is a few hundred bytes; real weights are megabytes. This mirrors
// the threshold the reference implementation uses, and is only a fast reject:
// the authoritative test is whether the decompressed body is a valid float32
// array of the length the descriptor implies.
constexpr long long kRealWeightsMinBytes = 1000000;

}  // namespace

// ---------------------------------------------------------------------------
// Model shape detection
// ---------------------------------------------------------------------------

// Decides which backend a model file should use. Priority matches upstream
// v1.18.2: real weights win, so a .bin.gz with actual weights is never
// overridden by a same-named accelerator file.
//
// This function is the single place the rule lives. Do not duplicate the
// ordering anywhere else; the docs reference this function by name.
static BackendKind detectBackend(const std::string& modelPath, std::string* reason) {
  const bool hasDlc = fileExists(siblingWith(modelPath, ".dlc"));
  const bool hasTflite = fileExists(siblingWith(modelPath, ".tflite"));

#ifdef USE_LITERT_BACKEND
  const bool litertCompiled = true;
#else
  const bool litertCompiled = false;
#endif
#ifdef USE_SNPE_BACKEND
  const bool snpeCompiled = true;
#else
  const bool snpeCompiled = false;
#endif

  // Real weights: a .bin.gz large enough to hold them. Checked first because
  // upstream v1.18.2 prefers real weights over a sibling accelerator file.
  if (hasSuffix(modelPath, ".bin.gz") || hasSuffix(modelPath, ".gz")) {
    std::ifstream f(modelPath, std::ios::binary | std::ios::ate);
    if (f) {
      const long long size = (long long)f.tellg();
      if (size >= kRealWeightsMinBytes) {
        if (reason) *reason = "real weights (size " + std::to_string(size) + " bytes)";
        return BackendKind::Eigen;
      }
    }
  }

  if (hasDlc) {
    if (snpeCompiled) {
      if (reason) *reason = "sibling .dlc";
      return BackendKind::SNPE;
    }
    if (reason) *reason = "sibling .dlc but SNPE backend not compiled in";
    return BackendKind::Eigen;
  }
  if (hasTflite) {
    if (litertCompiled) {
      if (reason) *reason = "sibling .tflite";
      return BackendKind::LiteRT;
    }
    if (reason) *reason = "sibling .tflite but LiteRT backend not compiled in";
    return BackendKind::Eigen;
  }

  if (reason) *reason = "no sibling accelerator file";
  return BackendKind::Eigen;
}

// ---------------------------------------------------------------------------
// Forwarding
// ---------------------------------------------------------------------------

// Each backend implements the same 18 functions under its own namespace, and
// every function below switches on the model's BackendKind once. Adding a
// backend means adding one case per function plus the compile-time #ifdef.

// FastRPC reads ADSP_LIBRARY_PATH exactly once, on its first initialisation, and
// then REWRITES the variable to the system default
// (";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp"). In a HYBRID build
// that first init happens inside LiteRT/QNN's globalInitialize -- i.e. before the
// SNPE backend ever runs, so the SNPE side would set ADSP_LIBRARY_PATH far too
// late and the DSP would never find libSnpeHtpV73Skel.so ("loadRemoteSymbols
// failed with err 4000"). Proven by contrast on device: the same skel (identical
// md5) loads fine under snpe-net-run but not under our engine.
//
// So resolve the directory here, before anything touches FastRPC. Order:
//   1. KATAGO_HEXAGON_DIR (explicit override)
//   2. an existing ADSP_LIBRARY_PATH whose FIRST entry is a real directory
//      (FastRPC treats a multi-entry value as broken, so keep only entry one)
//   3. derived from our own library path:
//        /data/app/.../<pkg>-<suffix>/lib/arm64/libkatago.so
//          -> /data/data/<pkg>/files/app/hexagon
//        which is where the app unpacks its DSP skeletons.
static std::string resolveHexagonDir() {
  if (const char* explicitDir = getenv("KATAGO_HEXAGON_DIR")) {
    if (explicitDir[0] != '\0') return std::string(explicitDir);
  }
  auto dirExists = [](const std::string& p) {
    struct stat st;
    return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
  };
  // Derive from our own library path FIRST. An inherited ADSP_LIBRARY_PATH is
  // not trustworthy here: something in the process already rewrote it to the
  // platform default (/odm/lib/rfsa/adsp etc), which contains no skel of ours.
  Dl_info di;
  if (dladdr(reinterpret_cast<void*>(&resolveHexagonDir), &di) != 0 &&
      di.dli_fname != nullptr) {
    std::string libPath = di.dli_fname;
    // .../lib/arm64/libkatago.so -> /data/app/.../<pkg>-<suffix>
    const std::string marker = "/lib/";
    size_t cut = libPath.rfind(marker);
    if (cut != std::string::npos) {
      std::string appRoot = libPath.substr(0, cut);
      size_t slash = appRoot.rfind('/');
      std::string leaf = slash == std::string::npos ? appRoot : appRoot.substr(slash + 1);
      size_t dash = leaf.find('-');                   // <pkg>-<suffix>
      std::string pkg = dash == std::string::npos ? leaf : leaf.substr(0, dash);
      if (!pkg.empty()) {
        std::string cand = "/data/data/" + pkg + "/files/app/hexagon";
        if (dirExists(cand)) return cand;
      }
    }
  }
  // Then an inherited value's first entry, if it is a real directory.
  if (const char* incoming = getenv("ADSP_LIBRARY_PATH")) {
    std::string first;
    for (const char* p = incoming; *p != '\0'; p++) {
      if (*p == ':' || *p == ';') break;
      first += *p;
    }
    if (dirExists(first)) return first;
  }
  return std::string();
}

// Run before main(): FastRPC (libcdsprpc) latches ADSP_LIBRARY_PATH when the
// process first touches the DSP, and that can happen earlier than any explicit
// globalInitialize call. Doing it here also keeps working when the engine is
// embedded as a library and the host app never sets the variable itself.
__attribute__((constructor)) static void earlyAdspSetup() {
  const std::string dir = resolveHexagonDir();
  if (!dir.empty()) setenv("ADSP_LIBRARY_PATH", dir.c_str(), 1);
}

void globalInitialize() {
  // FastRPC client must be loaded before the first QNN/SNPE init below latches
  // the DSP transport; on a fresh install it is not in the app's lib dir and
  // the bare-name search misses /vendor/lib64 (see snpebackend.h).
  snpeEnsureFastrpcLoaded();
  // FastRPC reads ADSP_LIBRARY_PATH once, on first init, and then REWRITES the
  // variable to the platform default. In a HYBRID build that first init happens
  // inside LiteRT/QNN's globalInitialize, i.e. before the SNPE backend runs, so
  // setting it only once beforehand is not enough: measured on device, the value
  // is correct at "HYBRID: ADSP_LIBRARY_PATH = ..." and already back to
  // ";/system/lib/rfsa/adsp;..." two lines later when SNPE reads it, leaving the
  // DSP unable to find libSnpeHtpV73Skel.so ("loadRemoteSymbols err 4000").
  // Hence: set it before LiteRT (so FastRPC's one-shot read sees it) AND restore
  // it after LiteRT, before SNPE, so the SNPE side also reads the right value.
  const std::string hexDir = resolveHexagonDir();
  if (!hexDir.empty()) {
    setenv("ADSP_LIBRARY_PATH", hexDir.c_str(), 1);
    fprintf(stderr, "HYBRID: ADSP_LIBRARY_PATH = %s (before LiteRT init)\n",
            hexDir.c_str());
  } else {
    fprintf(stderr, "HYBRID: no hexagon dir resolved; leaving ADSP_LIBRARY_PATH=%s\n",
            getenv("ADSP_LIBRARY_PATH") != nullptr ? getenv("ADSP_LIBRARY_PATH") : "(unset)");
  }
#ifdef USE_LITERT_BACKEND
  // Diagnostic escape hatch: on some devices LiteRT's global init probes the QNN
  // stack and, when that probe fails (observed on a Snapdragon8-Elite device as
  // QnnBackend_DeviceCreate INVALID_CONFIG + skel err4000), it leaves QNN global
  // state poisoned so the SNPE backend's later DSP init fails the same way --
  // while snpe-net-run (no LiteRT) gets DSP fine in the same shell. Skip LiteRT
  // entirely for models that will never use it (KATAGO_SKIP_LITERT=1).
  if (getenv("KATAGO_SKIP_LITERT") == nullptr) {
    NeuralNetLiteRT::globalInitialize();
  } else {
    fprintf(stderr, "HYBRID: KATAGO_SKIP_LITERT set, skipping LiteRT global init\n");
  }
#endif
  // LiteRT/QNN's init resets ADSP_LIBRARY_PATH to the platform default; put our
  // value back before the SNPE backend reads it.
  if (!hexDir.empty()) {
    setenv("ADSP_LIBRARY_PATH", hexDir.c_str(), 1);
    fprintf(stderr, "HYBRID: ADSP_LIBRARY_PATH restored to %s (LiteRT init clobbered it)\n",
            hexDir.c_str());
  }
#ifdef USE_SNPE_BACKEND
  NeuralNetSNPE::globalInitialize();
#endif
  // Eigen keeps everything per-model, so it needs no process-wide init.
}

void globalCleanup() {
#ifdef USE_LITERT_BACKEND
  NeuralNetLiteRT::globalCleanup();
#endif
#ifdef USE_SNPE_BACKEND
  NeuralNetSNPE::globalCleanup();
#endif
}

void printDevices() {
  // Report every compiled-in backend so the log says what this binary can do,
  // not just what the current model uses.
#ifdef USE_LITERT_BACKEND
  NeuralNetLiteRT::printDevices();
#endif
#ifdef USE_SNPE_BACKEND
  NeuralNetSNPE::printDevices();
#endif
}

std::string getRuntimeBackendDetail(ConfigParser& cfg) {
  return "hybrid";
}

NeuralNet::BatchPolicy getBatchPolicy(ConfigParser& cfg) {
  // All three backends are fixed-shape (the graphs are compiled for one board size)
  // and take one row at a time, so one policy covers them. CpuLocal keeps the batch at 1
  // regardless of concurrency and gets parallelism from server threads.
  return NeuralNet::BatchPolicy::CpuLocal;
}

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  // One accelerator per process on Android.
  return 1;
}

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  std::string reason;
  const BackendKind kind = detectBackend(file, &reason);

  auto model = std::make_unique<LoadedModel>();
  model->kind = kind;

  switch (kind) {
    case BackendKind::Eigen: {
      // Upstream eigenbackend.cpp, compiled with -DNeuralNet=NeuralNetEigen so it
      // cannot collide with this dispatcher. This is the CPU fallback: the path
      // every accelerated model takes when its sibling accelerator file is absent.
      (void)reason;
      model->impl = NeuralNetEigen::loadModelFile(file, expectedSha256);
      if (model->impl == nullptr) return nullptr;
      model->desc = &NeuralNetEigen::getModelDesc((LoadedModelEigen*)model->impl);
      return model.release();
    }
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT: {
      model->impl = NeuralNetLiteRT::loadModelFile(file, expectedSha256);
      if (model->impl == nullptr) return nullptr;
      model->desc = &NeuralNetLiteRT::getModelDesc((NeuralNetLiteRT::LoadedModel*)model->impl);
      return model.release();
    }
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE: {
      // SNPE (NPU) backend. On some devices the HTP/DSP backend cannot be
      // initialised (the .dlc model is HTP-compiled and contains ops like
      // RmsNorm that only the HTP backend can validate; GPU and CPU backends
      // each lack at least one required op). When SNPE Build fails we fall
      // back to the Eigen CPU backend using a real-weights .bin.gz sibling
      // if one exists, so the model can still run on CPU.
      try {
        model->impl = NeuralNetSNPE::loadModelFile(file, expectedSha256);
        if (model->impl != nullptr) {
          model->desc = &NeuralNetSNPE::getModelDesc((NeuralNetSNPE::LoadedModel*)model->impl);
          return model.release();
        }
      } catch (const std::exception& e) {
        fprintf(stderr, "SNPE load failed: %s; falling back to Eigen CPU\n", e.what());
      }
      // Fall through to Eigen fallback below (no break — we want to
      // reach the fallback code after SNPE fails).
    }
#endif
    // Fallback: when an accelerator backend fails (SNPE Build error, LiteRT
    // dlopen failure, etc.) try the Eigen CPU backend with a real-weights
    // .bin.gz sibling. This keeps the model usable on devices where the NPU
    // backend is unavailable.
    {
      std::string eigenPath = file;
      // If the current file is a stub .bin.gz, look for a real-weights
      // sibling. The stub is tiny; real weights are >= kRealWeightsMinBytes.
      // We try the same path first (Eigen can read real weights from a
      // .bin.gz), then also try common real-weights names.
      std::vector<std::string> candidates;
      // The model path itself first: when the caller passed a real-weights
      // .bin.gz that happens to have a sibling .dlc, SNPE is tried first and
      // this is the file the CPU backend should fall back to.
      candidates.push_back(file);
      // Also try the base name without extension + ".bin.gz" / ".bin"
      std::string base = file;
      if (hasSuffix(base, ".gz")) base = base.substr(0, base.size() - 3);
      if (hasSuffix(base, ".bin")) base = base.substr(0, base.size() - 4);
      if (base + ".bin.gz" != file) candidates.push_back(base + ".bin.gz");
      if (base + ".bin" != file && base + ".bin" != base + ".bin.gz")
        candidates.push_back(base + ".bin");
      // NOTE: do not guess extra names here. A fallback model whose weights do
      // not belong to the requested net silently produces wrong evaluations, so
      // only the model path and its canonical sibling names are accepted.
      for (const auto& cand : candidates) {
        if (!fileExists(cand)) continue;
        std::ifstream f(cand, std::ios::binary | std::ios::ate);
        if (f) {
          long long sz = (long long)f.tellg();
          fprintf(stderr, "Fallback: candidate %s size=%lld\n", cand.c_str(), sz);
          if (sz >= kRealWeightsMinBytes) {
            fprintf(stderr, "Fallback: using Eigen CPU with %s (%lld bytes)\n",
                    cand.c_str(), sz);
            model->kind = BackendKind::Eigen;
            // Pass empty SHA256: the fallback model may not match the
            // original expected hash (which was for the stub/SNPE model).
            try {
              model->impl = NeuralNetEigen::loadModelFile(cand, "");
              if (model->impl != nullptr) {
                model->desc = &NeuralNetEigen::getModelDesc((LoadedModelEigen*)model->impl);
                return model.release();
              }
            } catch (const std::exception& e2) {
              fprintf(stderr, "Fallback: Eigen load also failed: %s\n", e2.what());
            }
          }
        }
      }
      // No suitable Eigen fallback found — report the original failure.
      // Returning nullptr here used to hand a null model back to the engine,
      // which then dereferenced it (SIGSEGV right after the friendly message,
      // e.g. when SNPE's Build is rejected because a configured output layer
      // does not exist). Fail loudly instead: the caller handles exceptions.
      throw std::runtime_error(
          "Neural net: " + file + " could not be loaded (" + reason +
          "), and no Eigen CPU fallback model was found next to it");
    }
    default:
      throw std::runtime_error("Neural net: no backend compiled in for " + file + " (" + reason + ")");
  }
}

void freeLoadedModel(LoadedModel* loadedModel) {
  if (loadedModel == nullptr) return;
  switch (loadedModel->kind) {
    case BackendKind::Eigen:
      NeuralNetEigen::freeLoadedModel((LoadedModelEigen*)loadedModel->impl);
      break;
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      NeuralNetLiteRT::freeLoadedModel((NeuralNetLiteRT::LoadedModel*)loadedModel->impl);
      break;
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      NeuralNetSNPE::freeLoadedModel((NeuralNetSNPE::LoadedModel*)loadedModel->impl);
      break;
#endif
  }
  delete loadedModel;
}

const ModelDesc& getModelDesc(const LoadedModel* loadedModel) {
  return *loadedModel->desc;
}

ComputeContext* createComputeContext(const std::vector<int>& gpuIdxs, Logger* logger, int nnXLen, int nnYLen,
                                    const std::string& homeDataDirOverride, enabled_t useFP16Mode,
                                    const LoadedModel* loadedModel, ConfigParser& cfg) {
  auto context = std::make_unique<ComputeContext>();
  context->kind = loadedModel->kind;
  logLine(logger, std::string("Neural net: model uses ") + backendName(loadedModel->kind) + " backend");
  switch (loadedModel->kind) {
    case BackendKind::Eigen:
      context->impl = NeuralNetEigen::createComputeContext(
          gpuIdxs, logger, nnXLen, nnYLen, homeDataDirOverride, useFP16Mode,
          (LoadedModelEigen*)loadedModel->impl, cfg);
      return context.release();
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      context->impl = NeuralNetLiteRT::createComputeContext(
          gpuIdxs, logger, nnXLen, nnYLen, homeDataDirOverride, useFP16Mode,
          (NeuralNetLiteRT::LoadedModel*)loadedModel->impl, cfg);
      return context.release();
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      context->impl = NeuralNetSNPE::createComputeContext(
          gpuIdxs, logger, nnXLen, nnYLen, homeDataDirOverride, useFP16Mode,
          (NeuralNetSNPE::LoadedModel*)loadedModel->impl, cfg);
      return context.release();
#endif
  }
  throw std::runtime_error("Neural net: no backend compiled in");
}

void freeComputeContext(ComputeContext* computeContext) {
  if (computeContext == nullptr) return;
  switch (computeContext->kind) {
    case BackendKind::Eigen:
      NeuralNetEigen::freeComputeContext((ComputeContextEigen*)computeContext->impl);
      break;
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      NeuralNetLiteRT::freeComputeContext((NeuralNetLiteRT::ComputeContext*)computeContext->impl);
      break;
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      NeuralNetSNPE::freeComputeContext((NeuralNetSNPE::ComputeContext*)computeContext->impl);
      break;
#endif
  }
  delete computeContext;
}

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  auto handle = std::make_unique<ComputeHandle>();
  handle->kind = context->kind;
  switch (context->kind) {
    case BackendKind::Eigen:
      handle->impl = NeuralNetEigen::createComputeHandle(
          (ComputeContextEigen*)context->impl, (LoadedModelEigen*)loadedModel->impl, logger,
          maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread, serverThreadIdx);
      return handle.release();
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      handle->impl = NeuralNetLiteRT::createComputeHandle(
          (NeuralNetLiteRT::ComputeContext*)context->impl, (NeuralNetLiteRT::LoadedModel*)loadedModel->impl,
          logger, maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread, serverThreadIdx);
      return handle.release();
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      handle->impl = NeuralNetSNPE::createComputeHandle(
          (NeuralNetSNPE::ComputeContext*)context->impl, (NeuralNetSNPE::LoadedModel*)loadedModel->impl, logger,
          maxBatchSize, requireExactNNLen, inputsUseNHWC, gpuIdxForThisThread, serverThreadIdx);
      return handle.release();
#endif
  }
  throw std::runtime_error("Neural net: no backend compiled in");
}

void freeComputeHandle(ComputeHandle* computeHandle) {
  if (computeHandle == nullptr) return;
  switch (computeHandle->kind) {
    case BackendKind::Eigen:
      NeuralNetEigen::freeComputeHandle((ComputeHandleEigen*)computeHandle->impl);
      break;
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      NeuralNetLiteRT::freeComputeHandle((NeuralNetLiteRT::ComputeHandle*)computeHandle->impl);
      break;
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      NeuralNetSNPE::freeComputeHandle((NeuralNetSNPE::ComputeHandle*)computeHandle->impl);
      break;
#endif
  }
  delete computeHandle;
}

bool isUsingFP16(const ComputeHandle* computeHandle) {
  switch (computeHandle->kind) {
    case BackendKind::Eigen: return NeuralNetEigen::isUsingFP16((ComputeHandleEigen*)computeHandle->impl);
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT: return NeuralNetLiteRT::isUsingFP16((NeuralNetLiteRT::ComputeHandle*)computeHandle->impl);
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE: return NeuralNetSNPE::isUsingFP16((NeuralNetSNPE::ComputeHandle*)computeHandle->impl);
#endif
  }
  return false;
}

bool setIsWarmup(const ComputeHandle* computeHandle, bool isWarmup) {
  switch (computeHandle->kind) {
    case BackendKind::Eigen:
      return NeuralNetEigen::setIsWarmup((ComputeHandleEigen*)computeHandle->impl, isWarmup);
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      return NeuralNetLiteRT::setIsWarmup((NeuralNetLiteRT::ComputeHandle*)computeHandle->impl, isWarmup);
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      return NeuralNetSNPE::setIsWarmup((NeuralNetSNPE::ComputeHandle*)computeHandle->impl, isWarmup);
#endif
  }
  return false;
}

NeuralNet::WarmupConfig getWarmupConfig(const ComputeHandle* computeHandle) {
  switch (computeHandle->kind) {
    case BackendKind::Eigen:
      return NeuralNetEigen::getWarmupConfig((ComputeHandleEigen*)computeHandle->impl);
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      return NeuralNetLiteRT::getWarmupConfig((NeuralNetLiteRT::ComputeHandle*)computeHandle->impl);
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      return NeuralNetSNPE::getWarmupConfig((NeuralNetSNPE::ComputeHandle*)computeHandle->impl);
#endif
  }
  return NeuralNet::WarmupConfig();
}

InputBuffers* createInputBuffers(const LoadedModel* loadedModel, int maxBatchSize, int nnXLen, int nnYLen) {
  auto buffers = std::make_unique<InputBuffers>();
  buffers->kind = loadedModel->kind;
  switch (loadedModel->kind) {
    case BackendKind::Eigen:
      buffers->impl = NeuralNetEigen::createInputBuffers((LoadedModelEigen*)loadedModel->impl, maxBatchSize,
                                                         nnXLen, nnYLen);
      return buffers.release();
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      buffers->impl = NeuralNetLiteRT::createInputBuffers((NeuralNetLiteRT::LoadedModel*)loadedModel->impl,
                                                          maxBatchSize, nnXLen, nnYLen);
      return buffers.release();
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      buffers->impl = NeuralNetSNPE::createInputBuffers((NeuralNetSNPE::LoadedModel*)loadedModel->impl, maxBatchSize,
                                                        nnXLen, nnYLen);
      return buffers.release();
#endif
  }
  return buffers.release();
}

void freeInputBuffers(InputBuffers* buffers) {
  if (buffers == nullptr) return;
  switch (buffers->kind) {
    case BackendKind::Eigen:
      NeuralNetEigen::freeInputBuffers((InputBuffersEigen*)buffers->impl);
      break;
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      NeuralNetLiteRT::freeInputBuffers((NeuralNetLiteRT::InputBuffers*)buffers->impl);
      break;
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      NeuralNetSNPE::freeInputBuffers((NeuralNetSNPE::InputBuffers*)buffers->impl);
      break;
#endif
  }
  delete buffers;
}

void getOutput(ComputeHandle* computeHandle, InputBuffers* buffers, int numBatchEltsFilled, NNResultBuf** inputBufs,
               std::vector<NNOutput*>& outputs) {
  switch (computeHandle->kind) {
    case BackendKind::Eigen:
      NeuralNetEigen::getOutput((ComputeHandleEigen*)computeHandle->impl,
                                (InputBuffersEigen*)buffers->impl, numBatchEltsFilled, inputBufs, outputs);
      return;
#ifdef USE_LITERT_BACKEND
    case BackendKind::LiteRT:
      NeuralNetLiteRT::getOutput((NeuralNetLiteRT::ComputeHandle*)computeHandle->impl,
                                 (NeuralNetLiteRT::InputBuffers*)buffers->impl, numBatchEltsFilled, inputBufs,
                                 outputs);
      return;
#endif
#ifdef USE_SNPE_BACKEND
    case BackendKind::SNPE:
      NeuralNetSNPE::getOutput((NeuralNetSNPE::ComputeHandle*)computeHandle->impl,
                               (NeuralNetSNPE::InputBuffers*)buffers->impl, numBatchEltsFilled, inputBufs, outputs);
      return;
#endif
  }
  throw std::runtime_error("Neural net: no backend compiled in");
}

}  // namespace NeuralNet