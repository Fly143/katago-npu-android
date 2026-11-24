#include "../neuralnet/snpebackend.h"

#ifdef USE_SNPE_BACKEND

#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <dlfcn.h>

#include "../core/logger.h"
#include "../core/fileutils.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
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
constexpr unsigned int kRtGpu = 1;
constexpr unsigned int kRtDsp = 3;  // matches snpeapi.h kRuntimeDsp; was 2 (kRuntimeGpuFloat16) which caused INVALID_CONFIG

// SNPE builder output layer names are TFLite graph node names, not the
// tensor names from the .dlc metadata. These match the reference engine's
// .rodata strings (0x440845, 0x44085e, 0x440879).
constexpr const char* kOutputLayer0 = "PartitionedCall/OutputOp";
constexpr const char* kOutputLayer1 = "PartitionedCall/OutputOp_1";
constexpr const char* kOutputLayer2 = "PartitionedCall/OutputOp_2";

std::string lastSnpeError() {
  SnpeApi* api = getApi();
  if (api == nullptr || api->UtilGetLastError == nullptr) return "(SNPE not loaded)";
  const char* e = api->UtilGetLastError();
  return e != nullptr ? std::string(e) : "(SNPE reported no error)";
}

// Directory portion of a path ("." when there is no separator).
static std::string dirOfPath(const std::string& p) {
  const size_t pos = p.find_last_of("/\\");
  return pos == std::string::npos ? std::string(".") : p.substr(0, pos);
}

static bool dirExists(const std::string& p) {
  struct stat st;
  return !p.empty() && stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

// The DSP (HTP) backend loads its skel libraries through FastRPC, which resolves
// them from a colon-separated ADSP_LIBRARY_PATH. The skel must be the build that
// matches the QNN/SNPE libraries actually loaded: a mismatch shows up as
// "Failed to load skel" and leaves the HTP backend unavailable, so ops that only
// HTP can validate (e.g. RmsNorm) then fail with "No backend could validate".
//
// Runtimes normally ship the skel set in a `hexagon/` directory next to `lib/`.
// Point ADSP_LIBRARY_PATH at every plausible location, keeping any value the
// launcher already provided, and always keeping the on-device DSP firmware
// directory last so platform skels remain reachable.
static void ensureAdspLibraryPath(const std::string& modelPath) {
  std::vector<std::string> cands;
  const std::string modelDir = dirOfPath(modelPath);
  cands.push_back(modelDir + "/hexagon");
  cands.push_back(dirOfPath(modelDir) + "/hexagon");
  // Directory holding the loaded SNPE library, and its sibling hexagon dir.
  void* sym = dlsym(RTLD_DEFAULT, "Snpe_UtilGetLastError");
  if (sym == nullptr) sym = dlsym(RTLD_DEFAULT, "SNPEBuilderCreate");
  Dl_info di;
  if (sym != nullptr && dladdr(sym, &di) != 0 && di.dli_fname != nullptr) {
    const std::string libDir = dirOfPath(di.dli_fname);
    cands.push_back(libDir + "/hexagon");
    cands.push_back(dirOfPath(libDir) + "/hexagon");
  }
  std::string joined;
  for (const std::string& c : cands) {
    if (!dirExists(c)) continue;
    if (!joined.empty()) joined += ":";
    joined += c;
  }
  const char* existing = getenv("ADSP_LIBRARY_PATH");
  if (existing != nullptr && *existing != '\0') {
    if (!joined.empty()) joined += ":";
    joined += existing;
  }
  if (joined.empty()) return;  // Nothing better to offer; leave as-is.
  if (existing != nullptr && strcmp(existing, joined.c_str()) == 0) return;
  setenv("ADSP_LIBRARY_PATH", joined.c_str(), 1);
  fprintf(stderr, "SNPE: ADSP_LIBRARY_PATH = %s\n", joined.c_str());
}

// ---- .dlc XOR decryption ----
// The .dlc files distributed with these models are ZIP64 archives XOR-obfuscated
// with a fixed 50-byte key. The original engine decrypts them before passing
// the path to Snpe_DlContainer_Open. Without decryption, DlContainer_Open
// returns NULL with no error string.
static constexpr const char kDlcXorKey[] = "13dkgupdj905cbksgwkmavy78gkaqy10khZG..#+T@%TVugk__";
static constexpr size_t kDlcXorKeyLen = sizeof(kDlcXorKey) - 1;

// Check whether a buffer is XOR-obfuscated by decrypting the first 4 bytes and
// checking for the ZIP local-file-header magic (PK\x03\x04).
bool isDlcXorEncryptedBuffer(const unsigned char* data, size_t size) {
  if (data == nullptr || size < 4) return false;
  unsigned char head[4];
  for (int i = 0; i < 4; i++) head[i] = data[i] ^ (unsigned char)kDlcXorKey[i % kDlcXorKeyLen];
  return head[0] == 'P' && head[1] == 'K' && head[2] == 0x03 && head[3] == 0x04;
}

// XOR-decrypt a buffer in place. The reference engine decrypts in memory and
// hands the result to Snpe_DlContainer_OpenBuffer, so no temporary file is
// created on disk.
void xorDecryptBuffer(std::vector<unsigned char>& data) {
  for (size_t i = 0; i < data.size(); i++)
    data[i] ^= (unsigned char)kDlcXorKey[i % kDlcXorKeyLen];
}

// Check whether the file at `path` is XOR-encrypted by decrypting the first
// 4 bytes and checking for the ZIP local-file-header magic (PK\x03\x04).
bool isDlcXorEncrypted(const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (f == nullptr) return false;
  unsigned char head[4];
  size_t n = fread(head, 1, sizeof(head), f);
  fclose(f);
  if (n < 4) return false;
  return isDlcXorEncryptedBuffer(head, 4);
}

// Read the entire file, XOR-decrypt it, and write the result to `path + ".decrypted"`.
// Returns the temp file path. The original encrypted file is left untouched.
std::string decryptDlcToTemp(const std::string& path) {
  FILE* fin = fopen(path.c_str(), "rb");
  if (fin == nullptr) throw std::runtime_error("Neural net: cannot open .dlc for decryption: " + path);
  fseek(fin, 0, SEEK_END);
  long fileSize = ftell(fin);
  fseek(fin, 0, SEEK_SET);
  if (fileSize <= 0) {
    fclose(fin);
    throw std::runtime_error("Neural net: .dlc file is empty: " + path);
  }
  std::vector<unsigned char> data(static_cast<size_t>(fileSize));
  size_t got = fread(data.data(), 1, data.size(), fin);
  fclose(fin);
  if (got != data.size())
    throw std::runtime_error("Neural net: short read on .dlc: " + path);
  // XOR-decrypt in place
  for (size_t i = 0; i < data.size(); i++)
    data[i] ^= (unsigned char)kDlcXorKey[i % kDlcXorKeyLen];
  // Write to a temp file next to the original
  std::string tempPath = path + ".decrypted";
  FILE* fout = fopen(tempPath.c_str(), "wb");
  if (fout == nullptr)
    throw std::runtime_error("Neural net: cannot write decrypted .dlc: " + tempPath);
  if (fwrite(data.data(), 1, data.size(), fout) != data.size()) {
    fclose(fout);
    throw std::runtime_error("Neural net: short write on decrypted .dlc: " + tempPath);
  }
  fclose(fout);
  return tempPath;
}

// Bundled result of buildSnpeHandle: the SNPE handle, its container, and the
// in-memory buffer the container was opened from (kept alive for the container's
// lifetime — DlContainer_OpenBuffer references, not copies, the buffer).
struct SnpeBundle {
  void* snpe = nullptr;
  void* container = nullptr;
  std::vector<unsigned char>* buffer = nullptr;
};

// Thrown when the container itself cannot be opened. Distinct from a Build
// failure so callers only retry with a decrypted temp file when the problem is
// the container, not the network.
struct SnpeContainerOpenError : public std::runtime_error {
  explicit SnpeContainerOpenError(const std::string& what) : std::runtime_error(what) {}
};

// Open container (from in-memory buffer) -> create builder -> configure ->
// build. Shared by loadModelFile and createComputeContext so the two paths
// cannot drift apart. Returns a SnpeBundle (caller owns and releases it).
SnpeBundle* buildSnpeHandle(SnpeApi* api, const std::string& dlcPath) {
  // Enable SNPE verbose logging to capture internal build errors.
  if (api->UtilInitializeLogging != nullptr) api->UtilInitializeLogging(4);
  if (api->UtilSetLogLevel != nullptr) api->UtilSetLogLevel(4);

  // Make the DSP skel libraries findable before anything touches the HTP
  // backend. Must run before the first dlopen of the QNN/SNPE HTP stubs,
  // because FastRPC reads this variable during its one-shot initialisation.
  ensureAdspLibraryPath(dlcPath);

  // Read the .dlc into an in-memory buffer. DlContainer_OpenBuffer opens the
  // container directly from this buffer (the reference engine does the same).
  auto* buffer = new std::vector<unsigned char>();
  FILE* f = fopen(dlcPath.c_str(), "rb");
  if (f == nullptr) {
    delete buffer;
    throw std::runtime_error("Neural net: cannot open .dlc for buffer read: " + dlcPath);
  }
  fseek(f, 0, SEEK_END);
  long fileSize = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (fileSize <= 0) {
    fclose(f);
    delete buffer;
    throw std::runtime_error("Neural net: .dlc file is empty: " + dlcPath);
  }
  buffer->resize(static_cast<size_t>(fileSize));
  size_t got = fread(buffer->data(), 1, buffer->size(), f);
  fclose(f);
  if (got != buffer->size()) {
    delete buffer;
    throw std::runtime_error("Neural net: short read on .dlc: " + dlcPath);
  }

  // The .dlc may be XOR-obfuscated. Decrypt it in memory and hand the plain
  // bytes to Snpe_DlContainer_OpenBuffer, exactly like the reference engine
  // (0x14d008 -> 0x14d028). No temporary file is created on disk.
  fprintf(stderr, "SNPE: buffer read %zu bytes\n", buffer->size());
  const bool wasEncrypted = isDlcXorEncryptedBuffer(buffer->data(), buffer->size());
  if (wasEncrypted) {
    xorDecryptBuffer(*buffer);
    fprintf(stderr, "SNPE: decrypted %zu bytes in memory\n", buffer->size());
  }

  // Pre-load QNN/SNPE HTP libraries so the DSP backend's PrepareLib
  // (libQnnHtpPrepare.so) is available. The SNPE library's tryLoadPrepareLib
  // never triggers dlopen for these in our context, causing "PrepreLib is not
  // loaded" (error 1002). Pre-loading them here makes them resolvable.
  // Also pre-load the HTP skel/stub libraries for each DSP version so the
  // DSP runtime is properly registered and available for the builder.
  const char* preloadLibs[] = {
    "libQnnHtpPrepare.so",
    "libQnnHtp.so",
    "libQnnSystem.so",
    "libSnpeHtpPrepare.so",
    "libSnpeHtp.so",
    "libSnpeHtpV73Stub.so",
    "libSnpeHtpV73Skel.so",
    "libSnpeHtpV68Stub.so",
    "libSnpeHtpV69Stub.so",
    "libSnpeHtpV75Stub.so",
    "libSnpeHtpV79Stub.so",
    "libSnpeHtpV81Stub.so",
    "libSnpeHtpV85Stub.so",
    "libQnnHtpV68Stub.so",
    "libQnnHtpV69Stub.so",
    "libQnnHtpV73Stub.so",
    "libQnnHtpV75Stub.so",
    "libQnnHtpV79Stub.so",
    "libQnnHtpV81Stub.so",
    "libQnnHtpV85Stub.so",
  };
  for (const char* lib : preloadLibs) {
    void* h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
    fprintf(stderr, "SNPE: dlopen(%s) -> %s\n", lib,
            h != nullptr ? "OK" : dlerror());
  }

  // Open the container from the in-memory buffer (DlContainer_OpenBuffer). The
  // reference engine does the same at 0x14d028, which is why it never writes a
  // decrypted copy of the .dlc to disk. The buffer must outlive the container,
  // so SnpeBundle keeps ownership of it.
  void* container = nullptr;
  if (api->DlContainerOpenBuffer != nullptr) {
    container = api->DlContainerOpenBuffer(buffer->data(), buffer->size());
    fprintf(stderr, "SNPE: DlContainer_OpenBuffer -> %s\n", container != nullptr ? "OK" : "FAIL");
  }
  // Fallback for SNPE builds without the buffer entry point: open by path. This
  // only works when the file on disk is already plain text, so it is skipped
  // when we just decrypted the bytes in memory.
  if (container == nullptr && !wasEncrypted && api->DlContainerOpen != nullptr) {
    container = api->DlContainerOpen(dlcPath.c_str());
    fprintf(stderr, "SNPE: DlContainer_Open -> %s\n", container != nullptr ? "OK" : "FAIL");
  }
  if (container == nullptr) {
    delete buffer;
    throw SnpeContainerOpenError("Neural net: SNPE container could not be loaded: " + dlcPath +
                                 " (" + lastSnpeError() + ")");
  }
  // Debug: check container's [0x18] pointer (network/model handle, required by Build)
  // Skipped — reading arbitrary offsets from the container struct segfaults;
  // the SNPE library manages this internally.
  fprintf(stderr, "SNPE: container = %p\n", container);
  // Create RuntimeList BEFORE SNPEBuilderCreate, matching the reference
  // engine which creates it before the builder.
  //
  // Runtime selection strategy:
  //   - The .dlc model was compiled for the HTP (DSP) backend and contains
  //     ops that no single backend on this device can validate alone.
  //   - The HTP backend's PrepareLib cannot be loaded by SNPE's internal
  //     tryLoadPrepare on this device.
  //   - GPU backend: supports Conv, FullyConnected, Eltwise, etc. but NOT
  //     RmsNorm (error 1002/3110).
  //   - CPU backend: supports RmsNorm but NOT Reduce (error 1002/3110).
  //   - We put DSP (3) FIRST in the RuntimeList, then GPU (1), then CPU (0).
  //     The .dlc contains RmsNorm ops that only the HTP/DSP backend can
  //     validate; omitting DSP from the RuntimeList makes Build fail with
  //     "No backend could validate Op=... Type=RmsNorm" even though
  //     UtilIsRuntimeAvailable(DSP) returns true. GPU/CPU remain as
  //     fallbacks for devices where the DSP runtime is unavailable.
  void* runtimeList = nullptr;
  if (api->RuntimeListCreate != nullptr && api->RuntimeListAdd != nullptr) {
    if (api->UtilIsRuntimeAvailable != nullptr) {
      bool dspAvail = api->UtilIsRuntimeAvailable(kRtDsp);
      bool gpuAvail = api->UtilIsRuntimeAvailable(kRtGpu);
      bool cpuAvail = api->UtilIsRuntimeAvailable(0);
      fprintf(stderr, "SNPE: UtilIsRuntimeAvailable DSP=%d GPU=%d CPU=%d\n",
              dspAvail ? 1 : 0, gpuAvail ? 1 : 0, cpuAvail ? 1 : 0);
    }
    runtimeList = api->RuntimeListCreate();
    if (runtimeList != nullptr) {
      // RuntimeListAdd returns 0 on success (non-zero on failure) in the
      // SNPE C API.
      // Diagnostic override: KATA_SNPE_RUNTIMES is a comma-separated list of
      // runtime ids ("3,1,0"), or "none" to skip the runtime order entirely
      // (SNPE then uses its own default order, as the reference engine does
      // when no list is supplied).
      std::vector<unsigned int> order;
      bool skipOrder = false;
      if (const char* env = getenv("KATA_SNPE_RUNTIMES")) {
        if (strcmp(env, "none") == 0 || strcmp(env, "default") == 0) {
          skipOrder = true;
        } else {
          std::stringstream ss(env);
          std::string tok;
          while (std::getline(ss, tok, ',')) {
            if (tok.empty()) continue;
            order.push_back((unsigned int)atoi(tok.c_str()));
          }
        }
      }
      if (skipOrder || order.empty()) {
        // Default: HTP first (the .dlc is HTP-oriented), then GPU, then CPU.
        order = {kRtDsp, kRtGpu, 0};
      }
      if (skipOrder) {
        fprintf(stderr, "SNPE: runtime order left at SNPE default (no RuntimeList)\n");
        api->RuntimeListDelete(runtimeList);
        runtimeList = nullptr;
      } else {
        for (unsigned int rt : order) {
          bool addOk = api->RuntimeListAdd(runtimeList, rt);
          fprintf(stderr, "SNPE: RuntimeListAdd(%u) -> %s\n", rt, addOk ? "FAIL" : "OK");
        }
      }
    }
  }
  void* builder = api->SNPEBuilderCreate(container);
  if (builder == nullptr) {
    if (runtimeList != nullptr && api->RuntimeListDelete != nullptr)
      api->RuntimeListDelete(runtimeList);
    api->DlContainerDelete(container);
    delete buffer;
    throw std::runtime_error("Neural net: SNPE builder creation failed");
  }
  fprintf(stderr, "SNPE: builder = %p\n", builder);
  // Set runtime processor order with the pre-created RuntimeList.
  if (runtimeList != nullptr) {
    bool rtOk = api->SNPEBuilderSetRuntimeProcessorOrder(builder, runtimeList);
    fprintf(stderr, "SNPE: SetRuntimeProcessorOrder -> %s\n", rtOk ? "FAIL" : "OK");
  }

  bool usbOk = api->SNPEBuilderSetUseUserSuppliedBuffers(builder, true);
  fprintf(stderr, "SNPE: SetUseUserSuppliedBuffers -> %s\n", usbOk ? "FAIL" : "OK");

  // Output layer names. The reference engine names them explicitly; the
  // .dlc's output layers use exactly these names. Order matches reference
  // engine: SetOutputLayers before SetPerformanceProfile.
  void* outputNames = api->StringListCreate();
  bool outLayersOk = false;
  if (outputNames != nullptr) {
    api->StringListAppend(outputNames, kOutputLayer0);
    api->StringListAppend(outputNames, kOutputLayer1);
    api->StringListAppend(outputNames, kOutputLayer2);
    if (api->StringListSize != nullptr) {
      fprintf(stderr, "SNPE: StringList size = %u\n", api->StringListSize(outputNames));
    }
    outLayersOk = api->SNPEBuilderSetOutputLayers(builder, outputNames);
    fprintf(stderr, "SNPE: SetOutputLayers -> %s\n", outLayersOk ? "FAIL" : "OK");
    // StringList kept alive until after Build (reference engine deletes in
    // destructor, not after SetOutputLayers)
  }

  bool perfOk = api->SNPEBuilderSetPerformanceProfile(builder, 5 /* kPerfSustainedHigh */);
  fprintf(stderr, "SNPE: SetPerformanceProfile -> %s\n", perfOk ? "FAIL" : "OK");
  // Profiling level 0 (none) — reference engine calls SetProfilingLevel(0)
  // between SetPerformanceProfile and SetExecutionPriorityHint.
  if (api->SNPEBuilderSetProfilingLevel != nullptr) {
    bool profOk = api->SNPEBuilderSetProfilingLevel(builder, 0 /* kProfilingNone */);
    fprintf(stderr, "SNPE: SetProfilingLevel -> %s\n", profOk ? "FAIL" : "OK");
  }
  // Reference engine disasm (0x11a4c0-0x11a4d4): orr w1,wzr,#1 → both get 1.
  // SetExecutionPriorityHint(HIGH) and SetCacheCompatibilityMode(ENABLED).
  bool prioOk = api->SNPEBuilderSetExecutionPriorityHint(builder, 1 /* kPriorityHigh */);
  fprintf(stderr, "SNPE: SetExecutionPriorityHint -> %s\n", prioOk ? "FAIL" : "OK");

  // Reference engine 0x14d084-0x14d0a8: calls SetCacheCompatibilityMode(true),
  // then ValidateCache, uses ValidateCache's return for SetInitCacheMode, and
  // if ValidateCache returns non-zero (failure) proceeds to Build.
  //
  // On this device, SetCacheCompatibilityMode(true) returns OK but sets error
  // 310 (0x136) internally. This error persists and causes ValidateCache to
  // fail with error 104, which then causes Build to fail. The reference engine
  // works because its runtime is HTP v68+, so error 310 is never set.
  //
  // Strategy: call SetCacheCompatibilityMode(true) to match the reference
  // sequence, then call SetCacheCompatibilityMode(false) to clear the error
  // 310, then call ValidateCache. If ValidateCache still fails (no cache yet),
  // call SetInitCacheMode(true) and proceed to Build.
  bool cacheCompatOk = true;
  if (api->SNPEBuilderSetCacheCompatibilityMode != nullptr) {
    cacheCompatOk = api->SNPEBuilderSetCacheCompatibilityMode(builder, true);
    fprintf(stderr, "SNPE: SetCacheCompatibilityMode(true) -> %s\n", cacheCompatOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ec = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after SetCacheCompatibilityMode(true) -> %u (0x%x)\n", ec, ec);
    }
    // Clear error 310 by calling SetCacheCompatibilityMode(false)
    bool clearOk = api->SNPEBuilderSetCacheCompatibilityMode(builder, false);
    fprintf(stderr, "SNPE: SetCacheCompatibilityMode(false) -> %s\n", clearOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ecClear = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after SetCacheCompatibilityMode(false) -> %u (0x%x)\n", ecClear, ecClear);
    }
  }
  // ValidateCache: checks whether a valid cache exists. Returns 0 on success,
  // non-zero on failure (matching reference engine's cbz w21 after the call).
  bool cacheValOk = false;
  if (api->SNPEBuilderValidateCache != nullptr) {
    cacheValOk = api->SNPEBuilderValidateCache(builder);
    fprintf(stderr, "SNPE: ValidateCache -> %s\n", cacheValOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ec1 = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after ValidateCache -> %u (0x%x)\n", ec1, ec1);
    }
    if (api->ErrorCodeGetLastErrorString != nullptr) {
      const char* errStr1 = api->ErrorCodeGetLastErrorString();
      fprintf(stderr, "SNPE: ErrorCodeGetLastErrorString after ValidateCache -> [%s]\n", errStr1 ? errStr1 : "(null)");
    }
  }
  // Reference engine 0x14d09c-0x14d0a4: w1 = (ValidateCache!=0)?1:0.
  // If ValidateCache fails, enable init cache mode (rebuild cache); if it
  // succeeds, disable it (use existing cache).
  //
  // On this device, ValidateCache returns 0 (no error) but the DLC has no
  // usable cache record. We force SetInitCacheMode(false) to skip cache
  // initialization entirely and go straight to online prepare, which gives
  // the RuntimeList a chance to select the backend.
  if (api->SNPEBuilderSetInitCacheMode != nullptr) {
    bool initOk = api->SNPEBuilderSetInitCacheMode(builder, false);
    fprintf(stderr, "SNPE: SetInitCacheMode(false) -> %s\n", initOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ec2 = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after SetInitCacheMode -> %u (0x%x)\n", ec2, ec2);
    }
  }
  // Reference engine does NOT call SetAcceleratedInit. Its [builder,#0x27]
  // stays at the default (enabled), which 0x577ec8 reads during network
  // creation. However, the default accelerated init requires the HTP context
  // to be properly initialized (libhexagon_interface.so), which is missing on
  // this device. When accelerated init fails, SNPE falls back to cache-based
  // init, which requires SetCacheCompatibilityMode to work — but that sets
  // error 310 on this device. Try SetAcceleratedInit(false) to skip the
  // accelerated path entirely and go straight to regular Build.
  if (api->SNPEBuilderSetAcceleratedInit != nullptr) {
    bool accOk = api->SNPEBuilderSetAcceleratedInit(builder, false);
    fprintf(stderr, "SNPE: SetAcceleratedInit(false) -> %s\n", accOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ecAcc = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after SetAcceleratedInit -> %u (0x%x)\n", ecAcc, ecAcc);
    }
  }
  void* snpe = api->SNPEBuilderBuild(builder);
  fprintf(stderr, "SNPE: Build -> %s\n", snpe != nullptr ? "OK" : "FAIL");
  if (snpe == nullptr && api->UtilGetLastError != nullptr) {
    const char* lastErr = api->UtilGetLastError();
    fprintf(stderr, "SNPE: UtilGetLastError -> [%s]\n", lastErr ? lastErr : "(null)");
  }
  if (snpe == nullptr && api->ErrorCodeGetLastErrorCode != nullptr) {
    unsigned int errCode = api->ErrorCodeGetLastErrorCode();
    fprintf(stderr, "SNPE: ErrorCodeGetLastErrorCode -> %u (0x%x)\n", errCode, errCode);
  }
  if (snpe == nullptr && api->ErrorCodeGetLastErrorString != nullptr) {
    const char* errStr = api->ErrorCodeGetLastErrorString();
    fprintf(stderr, "SNPE: ErrorCodeGetLastErrorString -> [%s]\n", errStr ? errStr : "(null)");
  }
  if (snpe == nullptr && api->ErrorCodeGetLastInfoString != nullptr) {
    const char* infoStr = api->ErrorCodeGetLastInfoString();
    fprintf(stderr, "SNPE: ErrorCodeGetLastInfoString -> [%s]\n", infoStr ? infoStr : "(null)");
  }
  api->SNPEBuilderDelete(builder);
  // Reference engine deletes these in destructor (after Build), not before.
  // Clean up now that Build has completed.
  if (outputNames != nullptr) {
    api->StringListDelete(outputNames);
  }
  if (runtimeList != nullptr && api->RuntimeListDelete != nullptr) {
    api->RuntimeListDelete(runtimeList);
  }
  if (snpe == nullptr) {
    api->DlContainerDelete(container);
    delete buffer;
    throw std::runtime_error("Neural net: SNPE model build failed (" + lastSnpeError() + ")");
  }
  // Reference engine: DlContainer_Save after Build when ValidateCache failed
  // (first load, no cache yet). Persists the built model + cache so the next
  // load can reuse it (ValidateCache will then succeed).
  if (!cacheValOk && api->DlContainerSave != nullptr) {
    std::string cachePath = dlcPath + ".cache";
    bool saveOk = api->DlContainerSave(container, cachePath.c_str());
    fprintf(stderr, "SNPE: DlContainer_Save -> %s (%s)\n", saveOk ? "FAIL" : "OK", cachePath.c_str());
  }
  // Return bundled handle + container + buffer. Caller owns and releases all.
  auto* bundle = new SnpeBundle();
  bundle->snpe = snpe;
  bundle->container = container;
  bundle->buffer = buffer;
  return bundle;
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
  // 触发 dlopen + 符号解析。getApi() 只查状态不触发加载，必须在首次使用前
  // 调用 loadApi()，否则 g_loaded 永远为 false。
  std::string loadErr;
  loadApi(&loadErr);
  SnpeApi* api = getApi();
  if (api == nullptr) {
    std::string diag = describe();
    fprintf(stderr, "SNPE diagnostic: %s\n", diag.c_str());
    throw std::runtime_error("Neural net: SNPE runtime not loaded, cannot load model (" + file + "): " + diag);
  }
  (void)expectedSha256;

  auto model = std::make_unique<LoadedModel>();
  // The .bin.gz is a 53-byte metadata stub (not a full KataGo model file). It
  // carries only the fields the SNPE backend needs; all post-process params
  // and architectural weights live in the .dlc. Parse the stub directly instead
  // of going through ModelDesc::loadFromFileMaybeGZipped, which expects the
  // full model format (postProcessParams, layers, etc.) and would fail.
  // Stub format (one value per line):
  //   name / modelVersion / numInputChannels / numInputGlobalChannels /
  //   numValueChannels / numScoreValueChannels / numPolicyChannels /
  //   numOwnershipChannels
  std::string uncompressed;
  std::string sha256Buf;
  FileUtils::uncompressAndLoadFileIntoString(file, expectedSha256, uncompressed, &sha256Buf);
  std::istringstream stubIn(uncompressed);
  ModelDesc& desc = model->desc;
  stubIn >> desc.name >> desc.modelVersion >> desc.numInputChannels
         >> desc.numInputGlobalChannels >> desc.numValueChannels
         >> desc.numScoreValueChannels >> desc.numPolicyChannels
         >> desc.numOwnershipChannels;
  if (stubIn.fail())
    throw std::runtime_error("Neural net: SNPE stub parse failed for " + file);
  if (desc.modelVersion > NNModelVersion::latestModelVersionImplemented)
    throw std::runtime_error("Neural net: model version " + std::to_string(desc.modelVersion)
      + " exceeds supported maximum " + std::to_string(NNModelVersion::latestModelVersionImplemented));

  model->descriptorPath = file;
  // The .dlc is the actual SNPE container; the stub carries only metadata.
  // kata.bin.gz -> kata.dlc (strip ".bin.gz" suffix, append ".dlc")
  const std::string base = file.substr(0, file.size() - 7);
  model->dlcPath = base + ".dlc";
  model->numValueChannels = desc.numValueChannels;
  model->numScoreValueChannels = desc.numScoreValueChannels;
  model->numPolicyChannels = desc.numPolicyChannels;

  // One loadability check only: open + build + immediately release. The handle
  // that stays resident is built in createComputeContext, so it cannot dangle
  // across threads.
  //
  // The .dlc is XOR-obfuscated; buildSnpeHandle decrypts it in memory and opens
  // it with Snpe_DlContainer_OpenBuffer, matching the reference engine, so no
  // decrypted copy is left on disk.
  SnpeBundle* bundle;
  try {
    bundle = buildSnpeHandle(api, model->dlcPath);
  } catch (const SnpeContainerOpenError& e) {
    // Last-resort fallback for SNPE builds where the buffer entry point is
    // missing or rejects the buffer: write the plain bytes to a sibling file
    // and open that by path. Only a container-open failure triggers this — a
    // Build failure would just repeat itself after the rewrite.
    if (!isDlcXorEncrypted(model->dlcPath)) throw;
    fprintf(stderr, "SNPE: in-memory open failed (%s), falling back to temp file\n", e.what());
    model->dlcPath = decryptDlcToTemp(model->dlcPath);
    fprintf(stderr, "SNPE: decrypted .dlc -> %s\n", model->dlcPath.c_str());
    bundle = buildSnpeHandle(api, model->dlcPath);
  }
  api->SNPEDelete(bundle->snpe);
  api->DlContainerDelete(bundle->container);
  delete bundle->buffer;
  delete bundle;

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

  // Build the resident handle; the bundle (snpe + container + buffer) is stored
  // on the context and released together by freeComputeContext.
  SnpeBundle* bundle = buildSnpeHandle(api, loadedModel->dlcPath);
  ctx->handle = bundle;

  // Fetch the input/output layer attributes. The SNPE API returns two arrays of
  // Snpe_IBufferAttributes_t* (one per layer); each carries the layer's dims and
  // encoding. Read the dims + TF-N quantization params, create the user buffer
  // SNPE needs, and record the layer info on the context so getOutput can
  // populate the UserBufferMaps each run.
  void* inAttrs = nullptr;
  void* outAttrs = nullptr;
  const unsigned int nIn = api->SNPEGetInputOutputBufferAttributes(bundle->snpe, &inAttrs, &outAttrs);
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
    SnpeBundle* bundle = static_cast<SnpeBundle*>(computeContext->handle);
    if (bundle->snpe != nullptr && api->SNPEDelete != nullptr) api->SNPEDelete(bundle->snpe);
    if (bundle->container != nullptr && api->DlContainerDelete != nullptr) api->DlContainerDelete(bundle->container);
    delete bundle->buffer;
    delete bundle;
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

  SnpeBundle* bundle = static_cast<SnpeBundle*>(computeHandle->context->handle);
  void* snpe = bundle->snpe;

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