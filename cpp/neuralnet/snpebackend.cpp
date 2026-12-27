#include "../neuralnet/snpebackend.h"
#include <chrono>
#include <cstdint>
#include <thread>

// IEEE754 float32 <-> float16, for fp16 .dlc user buffers (the app's own
// kata1-tf3 external models are Float_16; without this the engine cannot run
// them at all -- elementSize2 had no path). Portable bit-twiddle so the
// build stays toolchain-agnostic.
static inline uint16_t snpeF32ToF16(float f) {
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
  const uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    const uint32_t m = (mant | 0x800000u) >> (1 - exp);
    return (uint16_t)(sign | (m >> 13));  // denormal
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7C00u);  // inf/nan
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float snpeF16ToF32(uint16_t h) {
  const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
  const uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;
  const uint32_t mant = (uint32_t)h & 0x3FFu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) { x = sign; }  // signed zero
    else {
      int32_t e = -1;
      uint32_t m = mant;
      while ((m & 0x400u) == 0) { m <<= 1; e--; }
      m &= 0x3FFu;
      x = sign | ((uint32_t)(e + 1 - 15 + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7F800000u | (mant << 13);
  } else {
    x = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &x, sizeof(f));
  return f;
}
#include <cmath>

#ifdef USE_SNPE_BACKEND

#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <fstream>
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
// SNPE 2.51 的 runtime id（用 SNPE 自己的日志
//   "Target device backend record identifier: <id>"
// 逐个实测确认，SM8550 / Android 17）：
//   RuntimeListAdd(0) -> CPU
//   RuntimeListAdd(1) -> GPU（float32）
//   RuntimeListAdd(2) -> HTP_V73_SM8550_8MB   <- 真正的 HTP
//   RuntimeListAdd(3) -> GPU16_A740           <- GPU fp16，不是 HTP
//
// 2026-12-22 曾把这里改成 3，理由是「b28 tap-split 在 2 上输出全零」。
// 那是误判：3 能出正确数值是因为它跑在 GPU 上，不是因为 3 是 HTP。
// 2 上输出全零的真实原因是 dlc 缺 HTP 离线缓存（见 docs/Pitfalls.md §3.13），
// 补跑 snpe-dlc-graph-prepare 后 2 即正常。
// snpeapi.h 里的 kRuntimeDsp=3 在这台设备的 SNPE 2.51 上不成立，以日志为准。
constexpr unsigned int kRtDsp = 2;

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

  // Sanitise whatever is already set. Something earlier in our process leaves
  // ADSP_LIBRARY_PATH looking like "";/system/lib/rfsa/adsp;/system/vendor/
  // lib/rfsa/adsp;/dsp" -- semicolon segments. That value is fatal: the DSP
  // opens the skel file fine but then resolves its symbols as undefined
  // ("Undefined symbol snpe_2_51_0_skel_handle_invoke_uri"), so HTP never
  // comes up. Cross-tested with the reference engine in the same environment:
  // our value makes IT fail too, a clean hexagon-only value makes it print
  // "use SNPE on DSP" and play. So split on both separators, drop empties
  // and duplicates, and keep only real path entries.
  // Append NOTHING from the incoming value once we have our own candidates.
  // Empirically on this device with the reference engine (same binary, same
  // model, only the env varied):
  //   "<hexagon>"                       -> skel opens, "use SNPE on DSP", plays
  //   "<hexagon>:;<system dirs>"        -> Undefined symbol ..._invoke_uri
  //   "<hexagon>:<one system dir>"      -> Undefined symbol ..._invoke_uri
  //   "<hexagon>:<an empty dir>"        -> Undefined symbol ..._invoke_uri
  //   "<dir1>:<dir2>" (both real skels) -> Undefined symbol ..._invoke_uri
  // It is the COUNT, not the content: any second entry -- even an empty
  // directory -- makes the DSP-side loader resolve the skel's symbols as
  // undefined while still reporting the file opened. So take the FIRST
  // candidate that exists (never two), never append the incoming value, and
  // when we have no candidate of our own, reduce the incoming value to its
  // first entry rather than ship a multi-entry list that is known broken.
  const char* incoming = getenv("ADSP_LIBRARY_PATH");
  fprintf(stderr, "SNPE: incoming ADSP_LIBRARY_PATH = %s\n",
          incoming != nullptr ? incoming : "(null)");
  auto firstEntry = [](const char* v) -> std::string {
    std::string e;
    if (v == nullptr) return e;
    for (const char* p = v; *p != '\0'; p++) {
      if (*p == ':' || *p == ';') break;
      e += *p;
    }
    while (!e.empty() && e.front() == ' ') e.erase(e.begin());
    while (!e.empty() && e.back() == ' ') e.pop_back();
    return e;
  };
  std::string chosen;
  for (const std::string& c : cands) {
    if (dirExists(c)) {
      chosen = c;
      break;
    }
  }
  if (chosen.empty()) {
    // No candidate of our own: fall back to the first entry of whatever is
    // set (a multi-entry value is known broken; a single entry may work).
    chosen = firstEntry(incoming);
  }
  if (chosen.empty()) return;  // Nothing to offer; leave as-is.
  if (incoming != nullptr && strcmp(incoming, chosen.c_str()) == 0) return;
  setenv("ADSP_LIBRARY_PATH", chosen.c_str(), 1);
  fprintf(stderr, "SNPE: ADSP_LIBRARY_PATH = %s\n", chosen.c_str());
}

// ---- .dlc container check ----
// A .dlc is a ZIP64 archive, so a plain one starts with the local-file-header
// magic PK\x03\x04. The reference engine ships its .dlc XOR-obfuscated, but we
// only ever build our own with qairt-converter / snpe-onnx-to-dlc, which emit
// plain archives -- so instead of carrying decryption code we detect the
// obfuscated form and say so. (DlContainer_Open on an obfuscated file fails
// with no error string at all, which is why the check exists.)
static bool dlcLooksLikeZip(const unsigned char* data, size_t size) {
  return data != nullptr && size >= 4 && data[0] == 'P' && data[1] == 'K' &&
         data[2] == 0x03 && data[3] == 0x04;
}

static void requirePlainDlc(const std::vector<unsigned char>& data, const std::string& path) {
  if (dlcLooksLikeZip(data.data(), data.size())) return;
  throw std::runtime_error(
      "Neural net: .dlc is not a plain ZIP archive -- this looks like an "
      "XOR-obfuscated dlc from another app, which this engine does not support "
      "(build your own with qairt-converter): " + path);
}

// Bundled result of buildSnpeHandle: the SNPE handle, its container, and the
// in-memory buffer the container was opened from (kept alive for the container's
// lifetime "DlContainer_OpenBuffer references, not copies, the buffer).
struct SnpeBundle {
  void* snpe = nullptr;
  void* container = nullptr;
  std::vector<unsigned char>* buffer = nullptr;
};

// Open container (from in-memory buffer) -> create builder -> configure ->
// build. Shared by loadModelFile and createComputeContext so the two paths
// cannot drift apart. Returns a SnpeBundle (caller owns and releases it).
SnpeBundle* buildSnpeHandle(SnpeApi* api, const std::string& dlcPath,
                            const std::vector<std::string>& outLayerNames) {
  // Log level: ERROR (1) by default. WARN (2) looked harmless but SNPE's own
  // library emits ~5000 WARN/INFO lines (plus blank continuation lines) while
  // preparing a large graph -- about 1 MB of stderr for ONE model load. The app
  // reads our stdout/stderr through a pipe with a 64KB buffer, so that overflow
  // deadlocks the engine: one thread blocks in pipe_write, everyone waits on it,
  // and the app sees a model stuck at "initialising". Command-line harnesses
  // redirect stderr to a file, which is why this only ever showed up in the app.
  // KATAGO_SNPE_LOGLEVEL overrides for a verbose capture.
  int snpeLogLevel = 1;
  if (const char* envLvl = getenv("KATAGO_SNPE_LOGLEVEL")) snpeLogLevel = atoi(envLvl);
      // App 注入不了 env：kt_snpe_log 文件可设 SNPE 日志级别（3=info 才会
      // 打出 profiling 的 per-layer 表；2=warn 会把它们过滤掉）。
      if (getenv("KATAGO_SNPE_LOGLEVEL") == nullptr) {
        FILE* lf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_snpe_log", "r");
        if (lf != nullptr) {
          char b2[8] = {0};
          if (fgets(b2, sizeof(b2), lf) != nullptr) snpeLogLevel = atoi(b2);
          fclose(lf);
        }
      }
  if (api->UtilInitializeLogging != nullptr) api->UtilInitializeLogging(snpeLogLevel);
  if (api->UtilSetLogLevel != nullptr) api->UtilSetLogLevel(snpeLogLevel);

  // Make the DSP skel libraries findable before anything touches the HTP
  // backend. Must run before the first dlopen of the QNN/SNPE HTP stubs,
  // because FastRPC reads this variable during its one-shot initialisation.
  // Also make sure the FastRPC client itself is loaded (fresh installs lack
  // libcdsprpc.so in the app lib dir -- see snpebackend.h).
  snpeEnsureFastrpcLoaded();
  ensureAdspLibraryPath(dlcPath);

  // Read the .dlc into an in-memory buffer. DlContainer_OpenBuffer opens the
  // container directly from this buffer (the reference engine does the same).
  //
  // If we previously persisted the built container with its HTP cache next to
  // the dlc (see the DlContainer_Save call below), load THAT instead: it carries
  // the compiled DSP context, so Build reuses it instead of recompiling (which
  // costs a minute or two on a large net).
  std::string containerPath = dlcPath;
  {
    const std::string cached = dlcPath + ".cache";
    struct stat st;
    if (::stat(cached.c_str(), &st) == 0 && st.st_size > 0) {
      containerPath = cached;
      fprintf(stderr, "SNPE: using cached container %s (%lld bytes)\n",
              cached.c_str(), (long long)st.st_size);
    }
  }
  auto* buffer = new std::vector<unsigned char>();
  FILE* f = fopen(containerPath.c_str(), "rb");
  if (f == nullptr) {
    delete buffer;
    throw std::runtime_error("Neural net: cannot open .dlc for buffer read: " + containerPath);
  }
  fseek(f, 0, SEEK_END);
  long fileSize = ftell(f);
  fseek(f, 0, SEEK_SET);
  if (fileSize <= 0) {
    fclose(f);
    delete buffer;
    throw std::runtime_error("Neural net: .dlc file is empty: " + containerPath);
  }
  buffer->resize(static_cast<size_t>(fileSize));
  size_t got = fread(buffer->data(), 1, buffer->size(), f);
  fclose(f);
  if (got != buffer->size()) {
    delete buffer;
    throw std::runtime_error("Neural net: short read on .dlc: " + containerPath);
  }

  // Plain ZIP archives only (see requirePlainDlc): hand the bytes straight to
  // Snpe_DlContainer_OpenBuffer, no temporary file and no decryption.
  fprintf(stderr, "SNPE: buffer read %zu bytes\n", buffer->size());
  requirePlainDlc(*buffer, containerPath);

  // Pre-load QNN/SNPE HTP libraries so the DSP backend's PrepareLib
  // (libQnnHtpPrepare.so) is available. The SNPE library's tryLoadPrepareLib
  // never triggers dlopen for these in our context, causing "PrepreLib is not
  // loaded" (error 1002). Pre-loading them here makes them resolvable.
  // Eager preloading is OFF by default (KATAGO_SNPE_PRELOAD=1 re-enables it):
  // with any of it active, the DSP-side open of libSnpeHtpV73Skel.so fails
  // with 'Undefined symbol snpe_2_51_0_skel_handle_invoke_uri' even though the
  // symbol is exported and the same file/URI opens fine in the reference
  // engine, which preloads nothing. SNPE resolves its own PrepareLib when it
  // needs it, so the eager path is only kept as a diagnostic escape hatch.
  if (getenv("KATAGO_SNPE_PRELOAD") != nullptr) {
    const char* preloadLibs[] = {
        "libQnnHtpPrepare.so", "libQnnHtp.so", "libQnnSystem.so", "libSnpeHtpPrepare.so",
    };
    for (const char* lib : preloadLibs) {
      void* h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
      fprintf(stderr, "SNPE: dlopen(%s) -> %s\n", lib, h != nullptr ? "OK" : dlerror());
    }
  }

  // Open the container from the in-memory buffer (DlContainer_OpenBuffer). The
  // buffer must outlive the container, so SnpeBundle keeps ownership of it.
  void* container = nullptr;
  if (api->DlContainerOpenBuffer != nullptr) {
    container = api->DlContainerOpenBuffer(buffer->data(), buffer->size());
    fprintf(stderr, "SNPE: DlContainer_OpenBuffer -> %s\n", container != nullptr ? "OK" : "FAIL");
  }
  // Fallback for SNPE builds without the buffer entry point: open by path
  // (the file on disk is plain -- requirePlainDlc rejected anything else).
  if (container == nullptr && api->DlContainerOpen != nullptr) {
    container = api->DlContainerOpen(dlcPath.c_str());
    fprintf(stderr, "SNPE: DlContainer_Open -> %s\n", container != nullptr ? "OK" : "FAIL");
  }
  if (container == nullptr) {
    delete buffer;
    throw std::runtime_error("Neural net: SNPE container could not be loaded: " + dlcPath +
                             " (" + lastSnpeError() + ")");
  }
  // Debug: check container's [0x18] pointer (network/model handle, required by Build)
  // Skipped "reading arbitrary offsets from the container struct segfaults;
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
    // Availability probing is OFF by default (KATAGO_SNPE_PROBE=1 re-enables):
    // UtilIsRuntimeAvailable touches the DSP -- it opens and tears down a
    // session -- and the state it leaves behind breaks the later skel open
    // with 'Undefined symbol ..._skel_handle_invoke_uri'. The reference engine
    // never probes. Assume all three are present; SNPE itself skips what it
    // cannot use at Build time.
    bool dspAvail = true;
    bool gpuAvail = true;
    bool cpuAvail = true;
    if (getenv("KATAGO_SNPE_PROBE") != nullptr && api->UtilIsRuntimeAvailable != nullptr) {
      dspAvail = api->UtilIsRuntimeAvailable(kRtDsp);
      gpuAvail = api->UtilIsRuntimeAvailable(kRtGpu);
      cpuAvail = api->UtilIsRuntimeAvailable(0);
    }
    fprintf(stderr, "SNPE: UtilIsRuntimeAvailable DSP=%d GPU=%d CPU=%d\n",
            dspAvail ? 1 : 0, gpuAvail ? 1 : 0, cpuAvail ? 1 : 0);
    runtimeList = api->RuntimeListCreate();
    if (runtimeList != nullptr) {
      // RuntimeListAdd returns 0 on success (non-zero on failure) in the
      // SNPE C API.
      // Diagnostic override: KATA_SNPE_RUNTIMES is a comma-separated list of
      // runtime ids (SM8550/SNPE 2.51: 2=HTP, 3=GPU16, 1=GPU, 0=CPU; confirm
      // with the "Target device backend record identifier" line in SNPE's own
      // debug log), or "none" to skip the runtime order entirely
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
        // HTP only by default. 用 {HTP,GPU,CPU} 列表时 SNPE 会把部分图分到 GPU，
        // int8 user-buffer 输出会变成全零（与强制 GPU 同样症状）；只留 HTP 才能
        // 保证输出是真实值。宁可硬失败也不要静默降级——降级的图照样能出数，
        // 但精度已经不对了。要 A/B 其他 runtime 用 KATA_SNPE_RUNTIMES。
        order = {kRtDsp};
      }
      // KATAGO_SNPE_CPU=1 restricts the runtime list to the CPU. The CPU path is
      // slow but needs no DSP at all, which makes it possible to run the engine
      // from a shell (su-spawned processes cannot reach the vendor FastRPC libs)
      // and therefore to check engine-side bugs -- symmetry, output packing,
      // feature layout -- without depending on the device's DSP stack.
      if (getenv("KATAGO_SNPE_CPU") != nullptr) {
        order = {0};
        fprintf(stderr, "SNPE: KATAGO_SNPE_CPU set, runtime order = CPU only\n");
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

  // Output layers: SNPE does NOT expose a container's declared outputs on
  // its own -- without this, GetOutputTensorNames returns a single tensor
  // (whichever the graph happens to list first) and the engine silently
  // loses the value/score/ownership/pass heads. The reference engine calls
  // SetOutputLayers too. Sources, in order:
  //   1. KATAGO_SNPE_OUTPUT_LAYERS=a,b,c (or "none" to disable);
  //   2. the stub's optional 9th token -- comma-separated NODE names (the
  //      converter's node names, e.g. "p2/w,matmulpass,v3/w,sv3/w,
  //      vownership/w" -- tensor names give error204);
  //   3. otherwise skip and let SNPE pick (old stubs keep working).
  void* outputNames = nullptr;
  bool outLayersOk = false;
  std::vector<std::string> layerNames;
  if (const char* envOut = getenv("KATAGO_SNPE_OUTPUT_LAYERS");
      envOut != nullptr && *envOut != '\0' && std::strcmp(envOut, "none") != 0) {
    const char* p = envOut;
    while (*p != '\0') {
      const char* comma = std::strchr(p, ',');
      const size_t len = comma != nullptr ? (size_t)(comma - p) : std::strlen(p);
      if (len > 0) layerNames.emplace_back(p, len);
      p = comma != nullptr ? comma + 1 : p + len;
    }
  } else {
    layerNames = outLayerNames;
  }
  if (!layerNames.empty()) {
    outputNames = api->StringListCreate();
    if (outputNames != nullptr) {
      for (const std::string& name : layerNames)
        api->StringListAppend(outputNames, name.c_str());
      if (api->StringListSize != nullptr) {
        fprintf(stderr, "SNPE: StringList size = %u\n", api->StringListSize(outputNames));
      }
      outLayersOk = api->SNPEBuilderSetOutputLayers(builder, outputNames);
      fprintf(stderr, "SNPE: SetOutputLayers -> %s\n", outLayersOk ? "FAIL" : "OK");
      // StringList kept alive until after Build (the reference engine deletes
      // it in the destructor, not right after SetOutputLayers)
    }
  } else {
    fprintf(stderr, "SNPE: SetOutputLayers -> skipped (no output layer names)\n");
  }

  // Performance profile. The enum is DEFAULT/BALANCED=0, HIGH_PERFORMANCE=1,
  // POWER_SAVER=2, SYSTEM_SETTINGS=3, SUSTAINED_HIGH_PERFORMANCE=4,
  // BURST=5, ... -- the previous comment mislabelled5 as sustained-high.
  // The QNN/TFLite path requests htp_performance_mode=sustained_high (4) and
  // measures0.91ms/row; SNPE with5 (BURST) measures2.06ms/row on the same
  // model, so the profile mapping on this stack is suspect.
  // KATAGO_SNPE_PERF_PROFILE overrides (0..9) to A/B the mapping.
  int perfProfile = 5;
  if (const char* env = getenv("KATAGO_SNPE_PERF_PROFILE")) perfProfile = atoi(env);
  bool perfOk = api->SNPEBuilderSetPerformanceProfile(builder, perfProfile);
  fprintf(stderr, "SNPE: SetPerformanceProfile(%d) -> %s\n", perfProfile,
          perfOk ? "FAIL" : "OK");
  // Profiling level:0 (off) by default; KATAGO_SNPE_PROFILING=1/2/3 selects
  // BASIC/DETAILED/MODERATE so SNPE's own timing prints land on stderr.
  if (api->SNPEBuilderSetProfilingLevel != nullptr) {
    int profLevel = 0;
    if (const char* envProf = getenv("KATAGO_SNPE_PROFILING")) profLevel = atoi(envProf);
      // App 注入不了 env，用文件开关 kt_snpe_prof=1/2/3：打开后 SNPE 把
      // per-layer 耗时打到 stderr（已被 kt_engine_err.txt 捕获），用来定位
      // execute=25ms 花在哪一层（HTP 慢，还是部分算子回退 CPU）。
      if (profLevel == 0) {
        FILE* pf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_snpe_prof", "r");
        if (pf != nullptr) {
          char buf[8] = {0};
          if (fgets(buf, sizeof(buf), pf) != nullptr) profLevel = atoi(buf);
          fclose(pf);
        }
      }
    bool profOk = api->SNPEBuilderSetProfilingLevel(builder, profLevel);
    fprintf(stderr, "SNPE: SetProfilingLevel(%d) -> %s\n", profLevel,
            profOk ? "FAIL" : "OK");
  }
  // Reference engine disasm (0x11a4c0-0x11a4d4): orr w1,wzr,#1 →both get 1.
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
    // Clear error 310 by calling SetCacheCompatibilityMode(false).
    // The reference engine calls SetCacheCompatibilityMode exactly ONCE (with
    // 1) and never does this; the second call also feeds into what HTP
    // compiles. Keep it default-on but A/B-able with
    // KATAGO_SNPE_SINGLE_CACHE_COMPAT=1 (reference behaviour).
    if (getenv("KATAGO_SNPE_SINGLE_CACHE_COMPAT") == nullptr) {
      bool clearOk = api->SNPEBuilderSetCacheCompatibilityMode(builder, false);
      fprintf(stderr, "SNPE: SetCacheCompatibilityMode(false) -> %s\n", clearOk ? "FAIL" : "OK");
      if (api->ErrorCodeGetLastErrorCode != nullptr) {
        unsigned int ecClear = api->ErrorCodeGetLastErrorCode();
        fprintf(stderr, "SNPE: ErrorCode after SetCacheCompatibilityMode(false) -> %u (0x%x)\n", ecClear, ecClear);
      }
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
  // HTP cache persistence: the graph is compiled for the DSP during Build, which
  // costs 1-2 minutes on a large net. The reference app pays that once and then
  // reloads in seconds, because the built context lives in a cache record next to
  // the model. We used to set InitCacheMode(false) unconditionally (ValidateCache
  // returns 0 here even when no cache exists, so we could not trust it) and never
  // persisted anything -> every launch paid the full compile.
  //
  // Now the decision is based on whether the cache FILE exists on disk:
  //   no cache file -> InitCacheMode(true) so SNPE records the compiled context,
  //                    then DlContainerSave persists it below
  //   cache present -> InitCacheMode(false) so the recorded context is reused
  const std::string cachePath = dlcPath + ".cache";
  bool haveCacheFile = false;
  {
    struct stat st;
    haveCacheFile = (::stat(cachePath.c_str(), &st) == 0 && st.st_size > 0);
  }
  // KATAGO_SNPE_NO_CACHE=1：强制 InitCacheMode(false)，不在 Build 阶段回写 cache。
  // 部分设备/上下文下 SNPE 保存 cache record 会失败（error 1501），此时图本身
  // 已经编译成功，只是持久化这一步失败；关掉持久化即可正常推理（代价是每次
  // 启动重新编译）。
  if (getenv("KATAGO_SNPE_NO_CACHE") != nullptr) haveCacheFile = true;
  if (api->SNPEBuilderSetInitCacheMode != nullptr) {
    bool initOk = api->SNPEBuilderSetInitCacheMode(builder, !haveCacheFile);
    fprintf(stderr, "SNPE: SetInitCacheMode(%s) -> %s\n",
            haveCacheFile ? "false" : "true", initOk ? "FAIL" : "OK");
    if (api->ErrorCodeGetLastErrorCode != nullptr) {
      unsigned int ec2 = api->ErrorCodeGetLastErrorCode();
      fprintf(stderr, "SNPE: ErrorCode after SetInitCacheMode -> %u (0x%x)\n", ec2, ec2);
    }
  }
  // Reference engine does NOT call SetAcceleratedInit (disasm 0x11a4d4-0x11a4f0:
  // SetCacheCompatibilityMode -> ValidateCache -> SetInitCacheMode -> Build).
  // Its [builder,#0x27] stays at the default (enabled), which 0x577ec8 reads
  // during network creation. However, the default accelerated init requires the
  // HTP context to be properly initialized (libhexagon_interface.so), which is
  // missing on this device. When accelerated init fails, SNPE falls back to
  // cache-based init, which requires SetCacheCompatibilityMode to work "but that
  // sets error 310 on this device. Historically we called SetAcceleratedInit(false)
  // to skip the accelerated path; but the call itself leaves error 1700
  // ("Memory Corruption detected. Backend interface function pointer is NULL")
  // latched, and the reference engine never does it. Default to NOT calling it;
  // KATAGO_SNPE_ACCEL_INIT=1 restores the old behaviour for A/B runs.
  if (api->SNPEBuilderSetAcceleratedInit != nullptr && getenv("KATAGO_SNPE_ACCEL_INIT") != nullptr) {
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
  // Persist the built model + recorded HTP context so the next launch can reuse
  // it (see the InitCacheMode decision above). Only when we just built it.
  if (!haveCacheFile && api->DlContainerSave != nullptr) {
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
  // 触发 dlopen + 符号解析。getApi() 只查状态不触发加载，必须在首次使用
  // 时调用 loadApi()，否则 g_loaded 永远为 false。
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
  ModelDesc& desc = model->desc;
  // 拆分导出用的存根是**完整 KataGo 模型文件**（第 5 行是 "trunk"，后面跟主干块 +
  // ginputw + trunk/norm + 头部权重），不是 9 字段元数据存根。此时 .dlc 只有主干，
  // 头部权重要靠 loadNNHeadWeights 在建 handle 时读出来。先探一下第 5 行。
  bool fullModelSidecar = false;
  {
    std::istringstream probe(uncompressed);
    std::string l1, l2, l3, l4, l5;
    if (std::getline(probe, l1) && std::getline(probe, l2) && std::getline(probe, l3) &&
        std::getline(probe, l4) && std::getline(probe, l5)) {
      if (l5 == "trunk") fullModelSidecar = true;
    }
  }
  if (fullModelSidecar) {
    std::istringstream hdr(uncompressed);
    std::string l1, l2, l3, l4;
    std::getline(hdr, l1);
    std::getline(hdr, l2);
    std::getline(hdr, l3);
    std::getline(hdr, l4);
    desc.name = l1;
    desc.modelVersion = atoi(l2.c_str());
    desc.numInputChannels = atoi(l3.c_str());
    desc.numInputGlobalChannels = atoi(l4.c_str());
    // 拆分模式不走 packRaw，通道数只用于日志/校验。
    desc.numValueChannels = 3;
    desc.numScoreValueChannels = 6;
    desc.numPolicyChannels = 1;
    desc.numOwnershipChannels = 1;
    fprintf(stderr, "SNPE: full-model sidecar (split mode): name=%s ver=%s inCh=%s globCh=%s\n",
            desc.name.c_str(), l2.c_str(), l3.c_str(), l4.c_str());
    // tap 切分（3 个图内输出）需要把输出层名告诉 SNPE，但 App 只能加载
    // bin.gz + dlc 两个文件，装不下 .outl 伴随文件。改由存根本身的尾部标记声明：
    //   SNPE_OUTPUT_LAYERS=name1,name2,name3
    // loadNNHeadWeights 解析到该行即停，不会把标记当权重段。
    {
      const size_t at = uncompressed.find("\nSNPE_OUTPUT_LAYERS=");
      if (at != std::string::npos) {
        const size_t v = at + 20;
        const size_t e = uncompressed.find('\n', v);
        const std::string tok = uncompressed.substr(v, e == std::string::npos
                                                              ? std::string::npos
                                                              : e - v);
        size_t p = 0;
        while (p < tok.size()) {
          size_t c2 = tok.find(',', p);
          if (c2 == std::string::npos) c2 = tok.size();
          if (c2 > p) model->outputNames.emplace_back(tok.substr(p, c2 - p));
          p = c2 + 1;
        }
        fprintf(stderr, "SNPE: output layers from stub tail: %zu (%s)\n",
                model->outputNames.size(), tok.c_str());
      }
    }
    // tap 存根同样要能声明 metaEncoderVersion（humanv0 有 InputMeta）。
    // 元数据存根走第 10 个 token，tap 存根是完整模型文件、没有 token 位，
    // 改用尾部标记：
    //   META_ENCODER_VERSION=1
    // 不声明的话 desc.metaEncoderVersion 停在 0，requiresSGFMetadata() 为 false，
    // 引擎会以 "model(s) don't use it" 拒绝 humanSLProfile —— 人谱静默失效。
    {
      const size_t at = uncompressed.find("\nMETA_ENCODER_VERSION=");
      if (at != std::string::npos) {
        const size_t v = at + 22;   // "\nMETA_ENCODER_VERSION=" 的长度
        const size_t e = uncompressed.find('\n', v);
        const std::string tok = uncompressed.substr(v, e == std::string::npos
                                                              ? std::string::npos
                                                              : e - v);
        const int metaVer = atoi(tok.c_str());
        if (metaVer > 0) {
          desc.metaEncoderVersion = metaVer;
          desc.numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaVer);
          fprintf(stderr,
                  "SNPE: stub tail META_ENCODER_VERSION=%d -> numInputMetaChannels=%d\n",
                  metaVer, desc.numInputMetaChannels);
        }
      }
    }
    // tap 存根同样要能声明 ModelPostProcessParams。
    // 元数据存根走第 11-18 号 token，tap 存根是完整模型文件、没有 token 位，
    // 改用尾部标记：
    //   POST_PROCESS=tdScore,scoreMean,scoreStdev,lead,varTime,stValueError,stScoreError,outputScale
    // 不声明的话 desc.postProcessParams 全是 ModelDesc 的默认值 1.0，
    // 实测 M2（50 路）whiteLead 会偏到 -72 目（score 头按 1.0 缩放）。
    {
      const size_t at = uncompressed.find("\nPOST_PROCESS=");
      if (at != std::string::npos) {
        const size_t v = at + 14;   // "\nPOST_PROCESS=" 的长度
        const size_t e = uncompressed.find('\n', v);
        const std::string tok = uncompressed.substr(v, e == std::string::npos
                                                              ? std::string::npos
                                                              : e - v);
        double pp[8];
        int n = 0;
        size_t p = 0;
        while (p < tok.size() && n < 8) {
          size_t c = tok.find(',', p);
          if (c == std::string::npos) c = tok.size();
          if (c > p) pp[n++] = atof(tok.substr(p, c - p).c_str());
          p = c + 1;
        }
        if (n >= 7) {
          desc.postProcessParams.tdScoreMultiplier = pp[0];
          desc.postProcessParams.scoreMeanMultiplier = pp[1];
          desc.postProcessParams.scoreStdevMultiplier = pp[2];
          desc.postProcessParams.leadMultiplier = pp[3];
          desc.postProcessParams.varianceTimeMultiplier = pp[4];
          desc.postProcessParams.shorttermValueErrorMultiplier = pp[5];
          desc.postProcessParams.shorttermScoreErrorMultiplier = pp[6];
          if (n >= 8) desc.postProcessParams.outputScaleMultiplier = (float)pp[7];
          fprintf(stderr,
                  "SNPE: stub tail POST_PROCESS=%g,%g,%g,%g,%g,%g,%g osm=%g\n",
                  pp[0], pp[1], pp[2], pp[3], pp[4], pp[5], pp[6],
                  (double)desc.postProcessParams.outputScaleMultiplier);
        }
      }
    }
  } else {
  std::istringstream stubIn(uncompressed);
  stubIn >> desc.name >> desc.modelVersion >> desc.numInputChannels
         >> desc.numInputGlobalChannels >> desc.numValueChannels
         >> desc.numScoreValueChannels >> desc.numPolicyChannels
         >> desc.numOwnershipChannels;
  if (stubIn.fail())
    throw std::runtime_error("Neural net: SNPE stub parse failed for " + file);
  // Optional 9th token: comma-separated output NODE names (the converter's
  // node names, e.g. "p2/w,matmulpass,v3/w,sv3/w,vownership/w"). SNPE only
  // exposes a single output unless SetOutputLayers is told these, which is
  // how the reference engine gets all five heads. Old8-field stubs simply
  // leave this empty and the builder keeps its default.
  {
    std::string outLayersTok;
    if (stubIn >> outLayersTok) {
      size_t p = 0;
      while (p < outLayersTok.size()) {
        size_t c = outLayersTok.find(',', p);
        if (c == std::string::npos) c = outLayersTok.size();
        if (c > p) model->outputNames.emplace_back(outLayersTok.substr(p, c - p));
        p = c + 1;
      }
      fprintf(stderr, "SNPE: stub output layers: %zu (%s)\n", model->outputNames.size(),
              outLayersTok.c_str());
    }
  }
  // Optional 10th token: metaEncoderVersion. Human-SL models (humanv0) export an
  // extra InputMeta tensor carrying SGF metadata, but the 9-field stub has no
  // way to say so: desc.metaEncoderVersion defaults to 0, hence
  // numInputMetaChannels == 0, hence requiresSGFMetadata() is false and the
  // engine rejects humanSLProfile with "model(s) don't use it". The DLC still
  // gets a metaBuf and the tensor is fed zeros -- the human prior is lost
  // silently. Mirror desc.cpp's rule: version >= 15 may carry it, 0 = absent,
  // 1 = 192 channels (NNModelVersion::getNumInputMetaChannels).
  {
    std::string metaTok;
    if (stubIn >> metaTok) {
      const int metaVer = atoi(metaTok.c_str());
      if (metaVer > 0) {
        desc.metaEncoderVersion = metaVer;
        desc.numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(metaVer);
        fprintf(stderr, "SNPE: stub metaEncoderVersion=%d -> numInputMetaChannels=%d\n",
                metaVer, desc.numInputMetaChannels);
      }
    }
  }
  // Optional tokens 11-18: ModelPostProcessParams.
  //
  // The 9-field stub carries no post-process parameters at all, so every SNPE
  // model was decoded with ModelDesc's defaults (all 1.0) while the real model
  // needs tdScore/scoreMean/scoreStdev/lead = 20, varianceTime = 40,
  // shorttermValueError = 0.25, shorttermScoreError = 150 and
  // outputScaleMultiplier = 8 (the scale8 activation rescaling compensation,
  // see desc.cpp:2886). Measured symptom on SM8550 before this: policy logits
  // 8x too small so the softmax came out nearly uniform (peak 0.007 instead of
  // 0.30), noResult inflated from 0.0001 to 0.12, score/lead off by 20-40x.
  // The ONNX export records all eight under katago.postProcess.* and
  // scripts/build_full18.py copies them into the stub.
  {
    double pp[7];
    bool havePP = true;
    for (int i = 0; i < 7; i++) {
      if (!(stubIn >> pp[i])) { havePP = false; break; }
    }
    if (havePP) {
      desc.postProcessParams.tdScoreMultiplier = pp[0];
      desc.postProcessParams.scoreMeanMultiplier = pp[1];
      desc.postProcessParams.scoreStdevMultiplier = pp[2];
      desc.postProcessParams.leadMultiplier = pp[3];
      desc.postProcessParams.varianceTimeMultiplier = pp[4];
      desc.postProcessParams.shorttermValueErrorMultiplier = pp[5];
      desc.postProcessParams.shorttermScoreErrorMultiplier = pp[6];
      float osm = 1.0f;
      if (stubIn >> osm) {
        desc.postProcessParams.outputScaleMultiplier = osm;
      }
      fprintf(stderr,
              "SNPE: stub postProcess outputScale=%g scoreMean=%g lead=%g varTime=%g\n",
              (double)desc.postProcessParams.outputScaleMultiplier,
              desc.postProcessParams.scoreMeanMultiplier,
              desc.postProcessParams.leadMultiplier,
              desc.postProcessParams.varianceTimeMultiplier);
    }
  }
  }   // end of !fullModelSidecar
  if (desc.modelVersion > NNModelVersion::latestModelVersionImplemented)
    throw std::runtime_error("Neural net: model version " + std::to_string(desc.modelVersion)
      + " exceeds supported maximum " + std::to_string(NNModelVersion::latestModelVersionImplemented));

  model->descriptorPath = file;
  // The .dlc is the actual SNPE container; the stub carries only metadata.
  // kata.bin.gz -> kata.dlc (strip ".bin.gz" suffix, append ".dlc")
  const std::string base = file.substr(0, file.size() - 7);
  model->dlcPath = base + ".dlc";

  // Optional sibling "<dlc>.outl": one output-layer name per line. This is how a
  // multi-output export (the split-export / tap cut has THREE outputs) declares
  // its layers without the caller having to set KATAGO_SNPE_OUTPUT_LAYERS --
  // the app cannot be expected to know them. Old single-output models simply
  // have no .outl file and nothing changes. Comments ('#') and blanks ignored.
  if (model->outputNames.empty()) {
    std::ifstream outl(model->dlcPath + ".outl");
    if (outl) {
      std::string ln;
      while (std::getline(outl, ln)) {
        const size_t b = ln.find_first_not_of(" \t\r\n");
        if (b == std::string::npos || ln[b] == '#') continue;
        const size_t e = ln.find_last_not_of(" \t\r\n");
        model->outputNames.push_back(ln.substr(b, e - b + 1));
      }
      if (!model->outputNames.empty()) {
        fprintf(stderr, "SNPE: output layers from %s.outl: %zu (",
                model->dlcPath.c_str(), model->outputNames.size());
        for (size_t i = 0; i < model->outputNames.size(); i++)
          fprintf(stderr, "%s%s", i ? "," : "", model->outputNames[i].c_str());
        fprintf(stderr, ")\n");
      }
    }
  }
  model->numValueChannels = desc.numValueChannels;
  model->numScoreValueChannels = desc.numScoreValueChannels;
  model->numPolicyChannels = desc.numPolicyChannels;

  // One loadability check only: open + build + immediately release. The handle
  // that stays resident is built in createComputeContext, so it cannot dangle
  // across threads.
  SnpeBundle* bundle = buildSnpeHandle(api, model->dlcPath, model->outputNames);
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
  SnpeBundle* bundle = buildSnpeHandle(api, loadedModel->dlcPath, loadedModel->outputNames);
  ctx->handle = bundle;

  // Fetch I/O layer names and attributes. Per the SDK's own SNPE.h:
  //   Snpe_SNPE_GetInputTensorNames(snpe)   -> returns the StringList directly
  //   Snpe_SNPE_GetInputOutputBufferAttributes(snpe, name) -> one attrs handle
  //     for that tensor (caller deletes), carrying dims + encoding.
  // The previous bindings assumed out-params / array returns, so every pointer
  // came back null and the whole I/O table was empty.
  void* inNames = api->SNPEGetInputTensorNames(bundle->snpe);
  void* outNames = api->SNPEGetOutputTensorNames(bundle->snpe);
  const unsigned int nIn =
      (inNames != nullptr && api->StringListSize != nullptr) ? api->StringListSize(inNames) : 0;
  const unsigned int nOut =
      (outNames != nullptr && api->StringListSize != nullptr) ? api->StringListSize(outNames) : 0;
  ctx->acceleratorName += " (";
  ctx->acceleratorName += std::to_string(nIn);
  ctx->acceleratorName += " in, ";
  ctx->acceleratorName += std::to_string(nOut);
  ctx->acceleratorName += " out)";
  fprintf(stderr, "SNPE: I/O layers: %u in, %u out\n", nIn, nOut);

  // Per-dimension sizes straight from the attribute's dims. Besides the total
  // count (their product) we keep every dimension, because
  // Util_CreateUserBuffer wants a byte-stride TensorShape built from them
  // (passing null strides is rejected). Handle ownership of the shape is not
  // documented; we only read it, once per layer per context.
  auto readDims = [&](void* attrs, std::vector<int>& dims) -> size_t {
    dims.clear();
    if (attrs == nullptr || api->IBufferAttributesGetDims == nullptr ||
        api->TensorShapeRank == nullptr || api->TensorShapeAt == nullptr)
      return 0;
    void* shape = api->IBufferAttributesGetDims(attrs);
    if (shape == nullptr) return 0;
    const unsigned int rank = api->TensorShapeRank(shape);
    if (rank == 0 || rank > 8) return 0;
    size_t n = 1;
    for (unsigned int d = 0; d < rank; d++) {
      const int dim = api->TensorShapeAt(shape, d);
      dims.push_back(dim);
      n *= (size_t)(dim > 0 ? dim : 1);
    }
    return n;
  };

  // Read one layer: its name comes from the StringList, its attrs from the
  // per-name call. Stored on the context; the handle picks them up in
  // createComputeHandle.
  auto readLayer = [&](void* namesList, unsigned int count, bool isInput,
                       std::vector<LayerInfo>& out) {
    if (namesList == nullptr || count == 0 || api->StringListAt == nullptr) return;
    for (unsigned int i = 0; i < count; i++) {
      const char* nm = api->StringListAt(namesList, i);
      LayerInfo li;
      li.isInput = isInput;
      li.name = nm != nullptr ? nm : "";
      void* attrs = api->SNPEGetInputOutputBufferAttributes(bundle->snpe, li.name.c_str());
      if (attrs != nullptr) {
        li.elementSize = (api->IBufferAttributesGetElementSize != nullptr)
                             ? api->IBufferAttributesGetElementSize(attrs)
                             : 4;
        void* encoding = (api->IBufferAttributesGetEncodingRef != nullptr)
                             ? api->IBufferAttributesGetEncodingRef(attrs)
                             : nullptr;
        const int encType = (encoding != nullptr && api->IBufferAttributesGetEncodingType != nullptr)
                                ? api->IBufferAttributesGetEncodingType(attrs)
                                : -1;
        int minRc = -1;
        (void)minRc;
        if (encoding != nullptr && (encType == 10 || encType == 11)) {
          // TF8 (10) / TF16 (11): the getters return the value directly.
          if (api->TfNGetMin != nullptr) li.min = api->TfNGetMin(encoding);
          if (api->TfNGetQuantizedStepSize != nullptr)
            li.step = api->TfNGetQuantizedStepSize(encoding);
          // TF-N zero point: min is the real value at the LOWEST code and
          // real = (code - stepFor0) * step, so stepFor0 = codeLo - min/step.
          //
          // Which code space a given runtime returns is not stated in the
          // headers. The CPU runtime hands back unsigned bytes (0..255) while
          // the HTP/DSP path returns signed int8 (-128..127); reading a signed
          // buffer as unsigned turns every negative value into 128+n and the
          // dequantized outputs come out large and wrong -- exactly the symptom
          // seen on-device (speed fine, moves/winrate garbage) while the same
          // dlc is correct under the PC CPU runtime. Pick the code space from
          // the runtime that will actually serve inference, with env overrides
          // (KATAGO_SNPE_TF_SIGNED / KATAGO_SNPE_TF_UNSIGNED) for A/B runs.
          const bool forceUnsigned = getenv("KATAGO_SNPE_TF_UNSIGNED") != nullptr;
          const bool forceSigned = getenv("KATAGO_SNPE_TF_SIGNED") != nullptr;
          // 默认 unsigned：HTP 上 b18 的 trunk 输出字节 138 表示零点（编码 offset=-138），
          // 按 signed 读会变成 -118 -> (code-10)*step = -66.4，整个 trunk 塌成常数
          // （App 里 STATS std=0.65、满屏 50.0/0.0 就是这个）。CLI 测试一直靠
          // KATAGO_SNPE_TF_UNSIGNED=1 覆盖，App 注入不了 env，所以只有 App 暴露出来。
          // 保留 KATAGO_SNPE_TF_SIGNED 给确实需要有符号的模型。
          li.tfSigned = forceSigned && !forceUnsigned;
          if (li.elementSize == 1 && li.step > 0.0f) {
            if (li.tfSigned) {
              li.codeLo = -128;
              li.codeHi = 127;
              li.stepFor0 = (long)std::lround(-128.0 - (double)li.min / (double)li.step);
            } else {
              li.codeLo = 0;
              li.codeHi = 255;
              li.stepFor0 = (long)std::lround(-(double)li.min / (double)li.step);
            }
            if (li.stepFor0 < li.codeLo) li.stepFor0 = li.codeLo;
            if (li.stepFor0 > li.codeHi) li.stepFor0 = li.codeHi;
          } else if (li.elementSize == 2 && li.step > 0.0f) {
            // uFxp_16 (encoding type II / TF16): 16-bit fixed point. Same
            // TF-N rule as int8 but over a 0..65535 code space, so
            // stepFor0 = round(-min/step) can use the full 16-bit range --
            // that is what lets one encoding cover a wide input (e.g. komi
            // +-200) at 0.006 ju resolution instead of int8's 1.57.
            // fp16 tensors also report elementSize 2 but carry step==0.
            li.codeLo = 0;
            li.codeHi = 65535;
            li.stepFor0 = (long)std::lround(-(double)li.min / (double)li.step);
            if (li.stepFor0 < li.codeLo) li.stepFor0 = li.codeLo;
            if (li.stepFor0 > li.codeHi) li.stepFor0 = li.codeHi;
          }
        }
        fprintf(stderr, "SNPE:   encoding=%p type=%d min=%g step=%g sfp=%ld\n",
                encoding, encType, (double)li.min, (double)li.step, li.stepFor0);
        li.count = readDims(attrs, li.dims);
        // Keep the attributes alive: li.encRef (the tensor's own encoding object)
        // is owned by them, and the original engine hands that exact object to
        // Util_CreateUserBuffer. Deleting attrs here would dangle it.
        li.encRef = encoding;
        ctx->keptAttrs.push_back(attrs);
      }
      fprintf(stderr, "SNPE: %s layer %u name='%s' count=%zu elemSize=%u min=%g step=%g dims=[%d,%d,%d,%d]\n",
              isInput ? "input" : "output", i, li.name.c_str(), li.count, li.elementSize,
              (double)li.min, (double)li.step,
              li.dims.size() > 0 ? (int)li.dims[0] : -1,
              li.dims.size() > 1 ? (int)li.dims[1] : -1,
              li.dims.size() > 2 ? (int)li.dims[2] : -1,
              li.dims.size() > 3 ? (int)li.dims[3] : -1);
      out.push_back(li);
    }
  };

  readLayer(inNames, nIn, true, ctx->inputLayers);
  readLayer(outNames, nOut, false, ctx->outputLayers);
  if (inNames != nullptr && api->StringListDelete != nullptr) api->StringListDelete(inNames);
  if (outNames != nullptr && api->StringListDelete != nullptr) api->StringListDelete(outNames);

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
  if (api != nullptr && api->IBufferAttributesDelete != nullptr) {
    for (void* attrs : computeContext->keptAttrs) api->IBufferAttributesDelete(attrs);
  }
  computeContext->keptAttrs.clear();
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
  // The dlc's own InputSpatial dims decide the input layout, not the caller:
  // our20b exports are NCHW ([1,22,19,19]) while the app's kata1-tf3 family
  // declares NHWC ([1,19,19,22]). Guessing wrong silently feeds transposed
  // features, so read it from the binding attrs. (handle->layers is not
  // populated until later in this function -- read the context's copy.)
  for (const LayerInfo& li : handle->context != nullptr ? handle->context->inputLayers
                                                        : handle->layers) {
    // The original BadukAI export names the spatial input
    // `transformed_bin_inputs` rather than `InputSpatial`, so match either.
    // Without this the layout stays at the caller default and the features are
    // fed transposed (taps then correlate only ~0.2-0.7 with the float model).
    if ((li.name.find("Spatial") == std::string::npos &&
         li.name.find("transformed_bin_inputs") == std::string::npos) ||
        li.dims.size() != 4) continue;
    // Debug escape hatch: KATAGO_FORCE_NHWC=0/1 overrides the detected layout.
    if (const char* forceNhwc = getenv("KATAGO_FORCE_NHWC")) {
      handle->useNHWC = (atoi(forceNhwc) != 0);
      fprintf(stderr, "SNPE: input layout FORCED to %s by KATAGO_FORCE_NHWC\n",
              handle->useNHWC ? "NHWC" : "NCHW");
      break;
    }
    const int c0 = li.dims[1], c3 = li.dims[3];
    if (c0 == handle->numSpatialFeatures && c3 != handle->numSpatialFeatures) {
      handle->useNHWC = false;  // NCHW
      fprintf(stderr, "SNPE: input layout from dlc = NCHW (dims %d,%d,%d,%d)\n",
              li.dims[0], li.dims[1], li.dims[2], li.dims[3]);
    } else if (c3 == handle->numSpatialFeatures && c0 != handle->numSpatialFeatures) {
      handle->useNHWC = true;   // NHWC
      fprintf(stderr, "SNPE: input layout from dlc = NHWC (dims %d,%d,%d,%d)\n",
              li.dims[0], li.dims[1], li.dims[2], li.dims[3]);
    }
    break;
  }
  // Transfer the captured input/output layer metadata from the context.
  handle->layers = context->inputLayers;
  handle->outputLayers = context->outputLayers;
  for (size_t i = 0; i < handle->outputLayers.size(); i++) {
    const LayerInfo& li = handle->outputLayers[i];
    fprintf(stderr, "SNPE-OUT[%zu] name=%s count=%zu elemSize=%d\n", i,
            li.name.c_str(), li.count, (int)li.elementSize);
  }
  // 拆分模式：存根是完整 KataGo 模型文件时（.dlc 只有主干），头部权重从它里面读，
  // getOutput 再用 computeNNHead 在 CPU 侧算 5 个头。普通 9 字段存根解析会失败，
  // hasHead 保持 false，走原来的整图路径。
  {
    std::string headErr;
    if (kago::loadNNHeadWeights(loadedModel->descriptorPath, &handle->headWeights,
                                &headErr)) {
      handle->hasHead = true;
      fprintf(stderr,
              "SNPE: split model detected, head weights loaded: cTrunk=%d cP1=%d cV1=%d "
              "cV2=%d numValue=%d numScore=%d\n",
              handle->headWeights.cTrunk, handle->headWeights.cP1,
              handle->headWeights.cV1, handle->headWeights.cV2,
              handle->headWeights.numValue, handle->headWeights.numScore);
    } else {
      fprintf(stderr, "SNPE: loadNNHeadWeights FAILED: %s\n", headErr.c_str());
    }
  }
  return handle.release();
}

// Release a handle's persistent SNPE I/O objects (maps, buffers, strides
// shapes, encodings). Safe to call on a partially built handle: every field
// is nulled as it is freed. Used both by freeComputeHandle and by the
// first-build failure path in getOutput.
static void releaseSnpeIo(SnpeApi* api, ComputeHandle* h) {
  if (api == nullptr || h == nullptr) return;
  if (h->ioInMap != nullptr && api->UserBufferMapDelete != nullptr) {
    api->UserBufferMapDelete(h->ioInMap);
    h->ioInMap = nullptr;
  }
  if (h->ioOutMap != nullptr && api->UserBufferMapDelete != nullptr) {
    api->UserBufferMapDelete(h->ioOutMap);
    h->ioOutMap = nullptr;
  }
  for (void* ub : h->ioBuffers)
    if (api->IUserBufferDelete != nullptr) api->IUserBufferDelete(ub);
  h->ioBuffers.clear();
  for (void* sh : h->ioShapes)
    if (api->TensorShapeDelete != nullptr) api->TensorShapeDelete(sh);
  h->ioShapes.clear();
  for (void* enc : h->ioTfN)
    if (api->UserBufferEncodingTfNDelete != nullptr) api->UserBufferEncodingTfNDelete(enc);
  h->ioTfN.clear();
  for (void* enc : h->ioFloat16)
    if (api->UserBufferEncodingFloatNDelete != nullptr) api->UserBufferEncodingFloatNDelete(enc);
  h->ioFloat16.clear();
  if (h->ioFloatEnc != nullptr && api->UserBufferEncodingFloatDelete != nullptr)
    api->UserBufferEncodingFloatDelete(h->ioFloatEnc);
  h->ioFloatEnc = nullptr;
  h->ioBuilt = false;
}

void freeComputeHandle(ComputeHandle* computeHandle) {
  if (computeHandle == nullptr) return;
  releaseSnpeIo(getApi(), computeHandle);
  delete computeHandle;
}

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

// Startup warmup: the default (one query at batch size 1) is right for SNPE.
// It doubles as the stale-output absorber: the first ExecuteUserBuffers after
// model load can return all-zero buffers (skel load / graph finalisation race)
// and the getOutput stale guard retries it before any search query is served.
NeuralNet::WarmupConfig getWarmupConfig(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  return NeuralNet::WarmupConfig();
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

  // Per-stage wall timing (KATAGO_SNPE_TIME=1 prints one line per eval):
  // splits host work from the Execute call so the remaining gap to the QNN
  // path can be attributed instead of guessed at. steady_clock::now() costs
  // ~20ns, negligible against a ~2ms eval, so the stamps are always taken.
  using snpeClk = std::chrono::steady_clock;
  const snpeClk::time_point t0 = snpeClk::now();
  snpeClk::time_point tStage1End{}, tBindEnd{}, tExecEnd{}, tPostEnd{};
  if ((int)outputs.size() < numBatchEltsFilled) {
    throw std::runtime_error("SNPE: " + std::to_string(numBatchEltsFilled) +
                             " rows requested but only " + std::to_string(outputs.size()) +
                             " output slots available");
  }

  SnpeBundle* bundle = static_cast<SnpeBundle*>(computeHandle->context->handle);
  void* snpe = bundle->snpe;

  const int area = computeHandle->nnXLen * computeHandle->nnYLen;
  // App 注入不了 env：kt_raw_dump_path 文件里放目标路径即可开启 raw 落盘
  // 调试开关只在启动时设置，探测一次即可；每次 eval 都 fopen 是纯浪费
  //（App 里实测每 eval 2-3 次 fopen 是 pack 段可测的一部分）。
  const char* rawDumpPath = getenv("KATAGO_RAW_DUMP");
  if (rawDumpPath == nullptr) {
    static char rawPathBuf[512] = {0};
    static bool probed = false;
    if (!probed) {
      probed = true;
      FILE* rf0 = fopen("/data/data/net.kir.baduk_ai/files/app/kt_raw_dump_path", "r");
      if (rf0 != nullptr) {
        if (fgets(rawPathBuf, sizeof(rawPathBuf), rf0) != nullptr) {
          char* nl = strchr(rawPathBuf, '\n');
          if (nl) *nl = 0;
        }
        fclose(rf0);
      }
    }
    if (rawPathBuf[0]) rawDumpPath = rawPathBuf;
  }

  // The .dlc is compiled for batch 1, so a multi-row request is served one row
  // at a time. CpuLocal pins the batch size to 2, which is what makes this
  // reachable.
  for (int row = 0; row < numBatchEltsFilled; row++) {
    NNResultBuf* in = inputBufs[row];

    // Stage 1: apply the requested symmetry to the input features. Done here
    // rather than by the accelerator so the graph stays small and identical
    // for all eight symmetries.
    //
    // LAYOUT WARNING: SymmetryHelpers::copyInputsWithSymmetry does NOT convert
    // layouts -- it reads and writes in the SAME layout, chosen by its useNHWC
    // flag (the NHWC branch indexes src by cSize, the NCHW branch by wSize).
    // KataGo's rowSpatialBuf is channel-last, which is why the Eigen backend
    // outright rejects the other case:
    //     eigenbackend.cpp: "inputsUseNHWC = false unsupported"
    // So the copy must ALWAYS run with useNHWC=true; when the dlc declares NCHW
    // (our own 20b/b11 exports) the result is transposed afterwards. Passing the
    // dlc's own flag into the copy, as this code used to, made it read the
    // channel-last source as channel-major and fed every NCHW dlc scrambled
    // features -- which surfaced as "every model plays the first row" (measured:
    // b11 f32 opening on B19 instead of D4/Q4).
    const size_t nch = (size_t)computeHandle->numSpatialFeatures;
    auto& spatial = computeHandle->spatial;
    spatial.assign((size_t)area * nch, 0.0f);
    SymmetryHelpers::copyInputsWithSymmetry(in->rowSpatialBuf.data(), spatial.data(), 1,
                                           computeHandle->nnYLen, computeHandle->nnXLen, nch,
                                           /*useNHWC=*/true, in->symmetry);

    // InputMask = spatial channel 0 (channel-last), same [y][x] order.
    auto& maskBuf = computeHandle->maskBuf;
    maskBuf.assign((size_t)area, 0.0f);
    for (size_t i = 0; i < (size_t)area; i++) maskBuf[i] = spatial[i * nch];

    // Global input: the row's global features, symmetry-applied.
    auto& global = computeHandle->global;
    global.clear();
    if (computeHandle->numGlobalFeatures > 0 && in->rowGlobalBuf.size() >= (size_t)computeHandle->numGlobalFeatures) {
      global.resize((size_t)computeHandle->numGlobalFeatures);
      SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1,
                                              computeHandle->numGlobalFeatures, false, in->symmetry);
    }

    // Meta input: version 15 + metaEncoderVersion=1 的模型（humanv0）需要
    // SGF 元数据行。NNEvaluator::fillRowBufs 已经按 humanSLProfile 算好放在
    // rowMetaBuf 里，这里直接拷。meta 是逐位置的（不含对称变换），
    // 所以不做 copyInputsWithSymmetry。
    auto& meta = computeHandle->metaBuf;
    meta.clear();
    if (in->hasRowMeta && !in->rowMetaBuf.empty()) {
      meta.assign(in->rowMetaBuf.begin(), in->rowMetaBuf.end());
    }

    tStage1End = snpeClk::now();

  // Stage 2: bind buffers by tensor name and run one inference.
    // Two .dlc flavours are supported:
    //   float32 (qairt-converter default) -> float buffers + Float encoding
    //   TF-N int8 (snpe-dlc-quant)         -> int8 buffers + TfN encoding
    // The buffer's encoding is what makes SNPE convert at the boundary, so the
    // same UserBufferMap flow covers both. For int8 we quantize inputs and
    // dequantize outputs against the layer's own TF-N parameters:
    //     real = (code - stepFor0) * step
    //     code = clamp(round(real / step) + stepFor0, codeLo, codeHi)
    // with the code space (unsigned0..255 by default, signed -128..127 under
    // KATAGO_SNPE_TF_SIGNED=1) and stepFor0 fixed once at context creation.

    // Stage 1 already built `spatial` in the layout the dlc declares
    // (computeHandle->useNHWC is set from the dlc's own InputSpatial dims
    // above), so it is fed as-is. An earlier revision transposed NHWC ->
    // NCHW here on the assumption that "the .dlc's tensors are NCHW"; that
    // assumption was only ever true for our own 20b exports. For the app's
    // kata1-tf3 family, whose InputSpatial is [1,19,19,22], it fed
    // channel-major bytes into a channel-last input, which scrambles every
    // feature: measured on an empty board the engine's buffer had361 nonzeros
    // spread as ~16-17 per channel instead of361 in channel0, and the model
    // then answered with a flat policy (every move chosen from the first row).
    // Verified the other way round: the same official dlc, fed a correctly
    // laid-out empty board through snpe-net-run, predicts col5/row13,
    // col12/row14, col7/row15 -- a normal opening policy.
    // `spatial` holds the symmetry-applied features in channel-last order, which
    // is what an NHWC dlc wants. A dlc that declares InputSpatial as
    // [1,C,H,W] needs the channel-major form instead, so transpose it here.
    const float* spatialPtr = spatial.data();
    if (!computeHandle->useNHWC) {
      auto& nchw = computeHandle->spatialNchw;
      nchw.resize(spatial.size());
      for (size_t c = 0; c < nch; c++)
        for (size_t hw = 0; hw < (size_t)area; hw++)
          nchw[c * (size_t)area + hw] = spatial[hw * nch + c];
      spatialPtr = nchw.data();
    }

    // Calibration dump: KATAGO_DUMP_INPUTS=<dir> writes each row's staged
    // inputs -- exactly the bytes the dlc receives (NCHW spatial, global,
    // mask) -- as raw files. Collect real positions this way and feed them to
    // quantize_dlc.py (input_list) / quantize_tflite.py (stacked .npy) instead
    // of the synthetic [-1,1] set; synthetic calibration is what leaves the
    // value/score heads with tens of percent error.
    if (const char* dumpDirEnv = getenv("KATAGO_DUMP_INPUTS")) {
      const int n = computeHandle->dumpCounter++;
      char dumpPath[4096];
      auto dumpFile = [&](const char* what, const float* p, size_t count) {
        snprintf(dumpPath, sizeof(dumpPath), "%s/%s_%04d.raw", dumpDirEnv, what, n);
        if (FILE* f = fopen(dumpPath, "wb")) {
          fwrite(p, sizeof(float), count, f);
          fclose(f);
        }
      };
      dumpFile("spatial", spatialPtr, spatial.size());
      // ginputresult 分支下，DLC 真正收到的是 gEmbedBuf（cTrunk 维），
      // 不是原始的 global（19 维）。校准数据必须是前者，否则量化器看到的
      // 输入与推理时不一致。
      // ginputresult 分支：DLC 真正收到的是 computeGlobalEmbedding 的结果
      // （cTrunk 维），不是原始 global（19 维）。这里直接算一份用于校准。
      bool dumpedEmbed = false;
      for (const LayerInfo& li : computeHandle->layers) {
        if (!li.isInput) continue;
        if (li.count != (size_t)computeHandle->headWeights.cTrunk) continue;
        const int nGlobal = computeHandle->numGlobalFeatures > 0
                                ? computeHandle->numGlobalFeatures
                                : computeHandle->headWeights.numGlobalFeatures;
        if (nGlobal <= 0 || global.size() < (size_t)nGlobal) continue;
        std::vector<float> emb;
        std::string embErr;
        if (!kago::computeGlobalEmbedding(computeHandle->headWeights, global.data(),
                                          nGlobal, &emb, &embErr)) {
          fprintf(stderr, "SNPE: dump gembed failed: %s\n", embErr.c_str());
          continue;
        }
        dumpFile("gembed", emb.data(), emb.size());
        dumpedEmbed = true;
        break;
      }
      if (!dumpedEmbed)
        dumpFile("global", global.data(), global.size());
      dumpFile("mask", maskBuf.data(), maskBuf.size());
    }

    // The C API's Execute takes UserBufferMap (ApplicationBufferMap has no
    // Execute entry point), and Util_CreateUserBuffer wraps a caller-owned
    // pointer: (buffer, bytes, strides, encoding) -- the name belongs to
    // Map_Add, not to Create. Errors are Snpe_ErrorCode_t: 0 = success.
    //
    // The maps/encodings are created ONCE on the first eval and reused
    // (ioBuilt): constructing and destroying them around every Execute left
    // SNPE's internals holding pointers into freed objects -- intermittent
    // null+8 SIGSEGV inside Snpe_SNPE_ExecuteUserBuffers -- and the churn is
    // per-eval overhead besides. The wrapped data lives in the handle for the
    // same reason.
    if (!computeHandle->ioBuilt) {
      computeHandle->ioInMap = api->UserBufferMapCreate();
      if (computeHandle->ioInMap == nullptr) {
        throw std::runtime_error("Neural net: SNPE input buffer map creation failed");
      }
      computeHandle->ioOutMap = api->UserBufferMapCreate();
      if (computeHandle->ioOutMap == nullptr) {
        releaseSnpeIo(api, computeHandle);
        throw std::runtime_error("Neural net: SNPE output buffer map creation failed");
      }
      computeHandle->ioFloatEnc = (api->UserBufferEncodingFloatCreate != nullptr)
                                      ? api->UserBufferEncodingFloatCreate()
                                      : nullptr;
      fprintf(stderr, "SNPE: float encoding handle = %p\n", computeHandle->ioFloatEnc);
    }

    auto fail = [&](const std::string& why) -> void {
      // A failure during the first build must release the partial objects so
      // the next eval can start over; after that the objects stay put.
      if (!computeHandle->ioBuilt) releaseSnpeIo(api, computeHandle);
      throw std::runtime_error(why);
    };

    // Wrap a caller-owned array (float32 or int8, per elemSize) and put it in
    // the map under `name`. Util_CreateUserBuffer rejects null strides, so
    // build the byte-stride shape from the layer's dims: stride[i] =
    // product(dims[i+1..]) * elemSize, last dim fastest (SDK doc example:
    // packed floats [4,3,2] -> strides [24,8,4]). The shape handle is kept
    // until after the buffers are freed, since SNPE's copy semantics for it
    // are not documented. The encoding is the layer's: Float for float32
    // buffers, a TF-N built from the layer's own stepFor0/step for int8 --
    // matching encodings are what let SNPE treat our bytes as the tensor's.
    auto wrapAndAdd = [&](void* map, const std::string& name, const void* data,
                          size_t count, size_t elemSize, const LayerInfo& li) -> bool {
      void* enc = computeHandle->ioFloatEnc;
      if (elemSize == 1) {
        if (li.step <= 0.0f) {
          fprintf(stderr, "SNPE: int8 layer '%s' has no TF-N encoding (step=0)\n",
                  name.c_str());
          return false;
        }
        // Prefer the tensor's own encoding object (what the original engine
        // passes): SNPE's internal zero-point/code-space convention is then
        // guaranteed to match, instead of relying on our re-derived TfN.
        enc = li.encRef;
        if (enc == nullptr) {
          enc = api->UserBufferEncodingTfNCreate != nullptr
                    ? api->UserBufferEncodingTfNCreate((uint64_t)li.stepFor0, li.step, 8)
                    : nullptr;
          if (enc != nullptr) computeHandle->ioTfN.push_back(enc);
        }
        if (enc == nullptr) {
          fprintf(stderr, "SNPE: TfN encoding create failed for '%s'\n", name.c_str());
          return false;
        }
      } else if (elemSize == 2) {
        if (li.step > 0.0f) {
          // uFxp_16 (TF16): 16-bit fixed point, not a float at all -- give it a
          // TF-N encoding with bitwidth 16 so SNPE reads our uint16 codes.
          enc = li.encRef;
          if (enc == nullptr) {
            enc = api->UserBufferEncodingTfNCreate != nullptr
                      ? api->UserBufferEncodingTfNCreate((uint64_t)li.stepFor0, li.step, 16)
                      : nullptr;
            if (enc != nullptr) computeHandle->ioTfN.push_back(enc);
          }
          if (enc == nullptr) {
            fprintf(stderr, "SNPE: TfN(16) encoding create failed for '%s'\n", name.c_str());
            return false;
          }
        } else {
          // fp16 .dlc (the app's kata1-tf3 external models, and --float_bitwidth
          // 16 exports): FloatN(16) encoding. step==0 distinguishes it from the
          // fixed-point case above.
          enc = api->UserBufferEncodingFloatNCreate != nullptr
                    ? api->UserBufferEncodingFloatNCreate(16)
                    : nullptr;
          if (enc == nullptr) {
            fprintf(stderr, "SNPE: FloatN encoding create failed for '%s'\n", name.c_str());
            return false;
          }
          computeHandle->ioFloat16.push_back(enc);
        }
      }
      if (enc == nullptr) return false;
      void* strides = nullptr;
      if (!li.dims.empty() && api->TensorShapeCreateDimsSize != nullptr) {
        // CreateDimsSize takes size_t dims (64-bit): byte strides.
        std::vector<size_t> byteStrides(li.dims.size());
        size_t acc = elemSize;
        for (int i = (int)li.dims.size() - 1; i >= 0; i--) {
          byteStrides[(size_t)i] = acc;
          acc *= (li.dims[(size_t)i] > 0 ? (size_t)li.dims[(size_t)i] : (size_t)1);
        }
        strides = api->TensorShapeCreateDimsSize(byteStrides.data(), byteStrides.size());
        if (strides != nullptr) computeHandle->ioShapes.push_back(strides);
      }
      void* ub = api->UtilCreateUserBuffer(const_cast<void*>(data), count * elemSize,
                                           strides, enc);
      if (ub == nullptr) {
        fprintf(stderr, "SNPE: CreateUserBuffer FAILED name=%s bytes=%zu rank=%zu err=%s\n",
                name.c_str(), count * elemSize, li.dims.size(), lastSnpeError().c_str());
        return false;
      }
      computeHandle->ioBuffers.push_back(ub);
      // 注意：这里必须用 GetOutputTensorNames 返回的原始名字（带 ":0"）。
      // 剥掉 ":0" 后 UserBufferMap_Add 仍返回 0，但 Execute 会直接失败
      // （"SNPE inference execution failed"），实测两种写法都试过。
      const int rc = api->UserBufferMapAdd(map, name.c_str(), ub);
      if (rc != 0) {
        fprintf(stderr, "SNPE: UserBufferMap_Add rc=%d name=%s (%s)\n", rc, name.c_str(),
                lastSnpeError().c_str());
        return false;
      }
      return true;
    };

    // Inputs: match the recorded layers to the three roles by tensor name
    // (InputSpatial / InputGlobal / InputMask from the ONNX export). The
    // float sources are handle-owned (persistent); int8 inputs quantize into
    // handle-owned byte stores that the user buffers wrap. Refilled every
    // eval, wrapped only on the first.
    //
    // The original BadukAI engine's own export names its inputs differently:
    //   transformed_bin_inputs [1,19,19,22] -> spatial features
    //   ginputresult           [1,1,2,192]  -> hoisted global embedding
    //   inv_mask_sum_hw        [1]          -> 1 / maskSum
    //   mask_sum_hw_sqrt       [1]          -> sqrt(maskSum)
    // so accept those too (the two scalars let the graph do the masked-pool
    // normalization internally instead of on the CPU side).
    const bool built = computeHandle->ioBuilt;
    // maskSum for the scalar inputs; cheap (361 adds) and also needed by the
    // tap head further down, so compute once here.
    float maskSumAll = 0.0f;
    for (size_t i = 0; i < maskBuf.size(); i++) maskSumAll += maskBuf[i];
    if (!(maskSumAll > 0.0f)) maskSumAll = (float)area;
    computeHandle->scalarBuf[0] = 1.0f / maskSumAll;
    computeHandle->scalarBuf[1] = std::sqrt(maskSumAll);
    for (const LayerInfo& li : computeHandle->layers) {
      const float* data = nullptr;
      size_t count = 0;
      AlignedBytes* qStore = nullptr;
      if (li.name.find("Spatial") != std::string::npos ||
          li.name.find("transformed_bin_inputs") != std::string::npos ||
          li.count == (size_t)area * (size_t)computeHandle->numSpatialFeatures) {
        data = spatialPtr;
        count = (size_t)area * (size_t)computeHandle->numSpatialFeatures;
        qStore = &computeHandle->ioSpatialQ;
      } else if (li.name.find("Global") != std::string::npos) {
        data = global.data();
        count = global.size();
        qStore = &computeHandle->ioGlobalQ;
      } else if (li.name.find("inv_mask_sum") != std::string::npos) {
        data = &computeHandle->scalarBuf[0];
        count = 1;
        qStore = &computeHandle->ioScalarQ;
      } else if (li.name.find("mask_sum_hw_sqrt") != std::string::npos) {
        data = &computeHandle->scalarBuf[1];
        count = 1;
        qStore = &computeHandle->ioScalarQ2;
      } else if (li.name.find("Mask") != std::string::npos) {
        data = maskBuf.data();
        count = maskBuf.size();
        qStore = &computeHandle->ioMaskQ;
      } else if (li.name.find("Meta") != std::string::npos) {
        // InputMeta（version 15 + metaEncoderVersion=1 的模型，如 humanv0）。
        // 数据来自 computeHandle->metaBuf，由上面的 Stage 1 从
        // in->rowMetaBuf（NNEvaluator 按 humanSLProfile 算好）拷过来。
        // 通道数从 dlc 自己的 InputMeta dims 读，不写死。
        if (computeHandle->metaBuf.empty()) {
          size_t n = 1;
          for (size_t d : li.dims) n *= d;
          computeHandle->metaBuf.assign(n, 0.0f);
        }
        data = computeHandle->metaBuf.data();
        count = computeHandle->metaBuf.size();
        qStore = &computeHandle->ioMetaQ;
      } else if (computeHandle->hasHead &&
                 li.count == (size_t)computeHandle->headWeights.cTrunk) {
        // Hoisted global embedding (the original app's `ginputresult` input):
        // ginputw lives OUTSIDE the quantized graph and is computed here in
        // float on the CPU, so komi never goes through an 8-bit input window.
        // The result is then quantized like any other input.
        const int nGlobal = computeHandle->numGlobalFeatures > 0
                                ? computeHandle->numGlobalFeatures
                                : computeHandle->headWeights.numGlobalFeatures;
        computeHandle->gEmbedBuf.assign((size_t)li.count, 0.0f);
        if (nGlobal > 0 && global.size() >= (size_t)nGlobal) {
          std::vector<float> emb;
          std::string embErr;
          if (!kago::computeGlobalEmbedding(computeHandle->headWeights, global.data(),
                                            nGlobal, &emb, &embErr)) {
            fail("Neural net: global embedding failed for '" + li.name + "': " + embErr);
          }
          const size_t n = emb.size() < computeHandle->gEmbedBuf.size()
                               ? emb.size()
                               : computeHandle->gEmbedBuf.size();
          for (size_t z = 0; z < n; z++) computeHandle->gEmbedBuf[z] = emb[z];
        }
        data = computeHandle->gEmbedBuf.data();
        count = computeHandle->gEmbedBuf.size();
        qStore = &computeHandle->ioGEmbedQ;
      } else {
        fail("Neural net: SNPE input layer '" + li.name +
             "' does not match a KataGo export input (Spatial/Global/Mask)");
      }
      if (data == nullptr || count == 0) {
        fail("Neural net: SNPE input '" + li.name + "' has no data to run");
      }
      if (li.count != 0 && li.count != count) {
        fail("Neural net: SNPE input '" + li.name + "' expects " + std::to_string(li.count) +
             " elements, engine has " + std::to_string(count));
      }
      const void* bindPtr = static_cast<const void*>(data);
      if (li.elementSize == 1) {
        // int8 .dlc: quantize against this layer's TF-N parameters into the
        // persistent store (resize allocates once; later evals overwrite in
        // place so the buffer pointer SNPE holds stays valid).
        if (li.step <= 0.0f) {
          fail("Neural net: SNPE input '" + li.name +
               "' is int8 but carries no TF-N encoding");
        }
        if (qStore == nullptr) {
          fail("Neural net: SNPE input '" + li.name + "' has no staging store");
        }
        if (qStore->size() != count) qStore->resize(count);
        for (size_t k = 0; k < count; k++) {
          const float scaled = data[k] / li.step;
          long code = (long)(scaled >= 0 ? scaled + 0.5f : scaled - 0.5f) + li.stepFor0;
          if (code < li.codeLo) code = li.codeLo;
          else if (code > li.codeHi) code = li.codeHi;
          (*qStore)[k] = (uint8_t)code;  // signed codes as two's-complement bytes
        }
        bindPtr = qStore->data();
      } else if (li.elementSize == 2) {
        if (qStore == nullptr) {
          fail("Neural net: SNPE input '" + li.name + "' has no staging store");
        }
        if (qStore->size() != count * 2) qStore->resize(count * 2);
        if (li.step > 0.0f) {
          // uFxp_16: quantize to uint16 codes against the layer's TF-N params.
          uint16_t* codes = reinterpret_cast<uint16_t*>(qStore->data());
          for (size_t k = 0; k < count; k++) {
            const double scaled = (double)data[k] / (double)li.step;
            long code = (long)std::lround(scaled) + li.stepFor0;
            if (code < li.codeLo) code = li.codeLo;
            else if (code > li.codeHi) code = li.codeHi;
            codes[k] = (uint16_t)code;
          }
        } else {
          // fp16: convert this eval's float staging into half floats.
          uint16_t* halves = reinterpret_cast<uint16_t*>(qStore->data());
          for (size_t k = 0; k < count; k++) halves[k] = snpeF32ToF16(data[k]);
        }
        bindPtr = qStore->data();
      }
      if (!built) {
        if (!wrapAndAdd(computeHandle->ioInMap, li.name, bindPtr, count, li.elementSize, li)) {
          fail("Neural net: SNPE buffer bind failed for input '" + li.name + "' (" +
               lastSnpeError() + ")");
        }
      }
    }

    // Outputs: sized once into the handle's persistent vectors (the buffers
    // wrap them, so they must not be reallocated afterwards). For an int8
    // .dlc the bytes SNPE writes are TF-N codes; dequantize them into the
    // float vectors Stage 3 packs, using the same encoding we gave the
    // buffer (so the codes are the tensor's own).
    if (!built) {
      computeHandle->outputTensors.resize(computeHandle->outputLayers.size());
      computeHandle->ioOutQ.resize(computeHandle->outputLayers.size());
      for (size_t i = 0; i < computeHandle->outputLayers.size(); i++) {
        const LayerInfo& li = computeHandle->outputLayers[i];
        if (li.count == 0) {
          fail("Neural net: SNPE output '" + li.name + "' has unknown element count");
        }
        if (li.elementSize == 1) {
          if (li.step <= 0.0f) {
            fail("Neural net: SNPE output '" + li.name +
                 "' is int8 but carries no TF-N encoding");
          }
          computeHandle->ioOutQ[i].assign(li.count, 0);
          if (!wrapAndAdd(computeHandle->ioOutMap, li.name, computeHandle->ioOutQ[i].data(),
                          li.count, 1, li)) {
            fail("Neural net: SNPE buffer bind failed for output '" + li.name + "' (" +
                 lastSnpeError() + ")");
          }
        } else if (li.elementSize == 2) {
          // fp16 .dlc: staging holds half floats (2 bytes each).
          computeHandle->ioOutQ[i].assign(li.count * 2, 0);
          if (!wrapAndAdd(computeHandle->ioOutMap, li.name, computeHandle->ioOutQ[i].data(),
                          li.count, 2, li)) {
            fail("Neural net: SNPE buffer bind failed for output '" + li.name + "' (" +
                 lastSnpeError() + ")");
          }
        } else {
          computeHandle->outputTensors[i].assign(li.count, 0.0f);
          if (!wrapAndAdd(computeHandle->ioOutMap, li.name,
                          computeHandle->outputTensors[i].data(), li.count, 4, li)) {
            fail("Neural net: SNPE buffer bind failed for output '" + li.name + "' (" +
                 lastSnpeError() + ")");
          }
        }
      }
      // Everything is bound: from here on the objects outlive individual evals.
      computeHandle->ioBuilt = true;
    }

    tBindEnd = snpeClk::now();
    // Execute 前后对比输出缓冲区：判断"绑定错（没写入）"还是"写了但解码错"。
    // App 里 fp16/int8 都出垃圾（fp16 近零噪声、value=[0,0,0]、policy 均匀），
    // 需要区分是 SNPE 没写，还是我们读错。
    static std::atomic<int> bufCheckN{0};
    const bool doBufCheck = bufCheckN.fetch_add(1, std::memory_order_relaxed) < 3;
    std::vector<std::vector<uint8_t>> before;
    if (doBufCheck) {
      before.reserve(computeHandle->outputLayers.size());
      for (size_t i = 0; i < computeHandle->outputLayers.size(); i++) {
        const AlignedBytes& q = computeHandle->ioOutQ[i];
        size_t n = q.size() < 16 ? q.size() : 16;
        before.push_back(std::vector<uint8_t>(q.begin(), q.begin() + n));
      }
    }
    const int execRc =
        api->SNPEExecuteUserBuffers(snpe, computeHandle->ioInMap, computeHandle->ioOutMap);
    if (doBufCheck) {
      for (size_t i = 0; i < computeHandle->outputLayers.size(); i++) {
        const LayerInfo& li = computeHandle->outputLayers[i];
        const AlignedBytes& q = computeHandle->ioOutQ[i];
        size_t n = q.size() < 16 ? q.size() : 16;
        bool same = (before.size() > i) && (before[i].size() == n);
        if (same) {
          for (size_t k = 0; k < n; k++)
            if (before[i][k] != q[k]) { same = false; break; }
        }
        fprintf(stderr,
                "SNPE-BUF[%zu] name=%s count=%zu elemSize=%u bytes_after=%zu "
                "unchanged=%d first8=", i, li.name.c_str(), li.count, li.elementSize,
                q.size(), same ? 1 : 0);
        for (size_t k = 0; k < n; k++)
          fprintf(stderr, "%u%s", (unsigned)q[k], k + 1 < n ? "," : "");
        fprintf(stderr, "\n");
      }
      fflush(stderr);
    }
    if (execRc != 0) {
      throw std::runtime_error("Neural net: SNPE inference execution failed (" +
                               lastSnpeError() + ")");
    }
    // Stale-output guard: the FIRST ExecuteUserBuffers after model load can
    // return success while leaving the output buffers all-zero (FastRPC skel
    // load / graph finalization still in flight -- reproducible on V73 every
    // cold start). The all-zero codes then decode to each tensor's minimum and
    // poison the search (in-app winrate "瞬间波动"). Back-to-back immediate
    // retries can still land inside the init window, so retry with a delay.
    // The original guard only checked the 3-element full-graph value tensor,
    // so tap-mode outputs (17328-element conv1p/conv1g/value taps) slipped
    // through -- check every output tensor now.
    {
      bool stale = false;
      int staleAttempt = 0;
      for (; staleAttempt < 10; staleAttempt++) {
        stale = false;
        for (size_t i = 0; i < computeHandle->outputLayers.size(); i++) {
          const LayerInfo& li = computeHandle->outputLayers[i];
          if (li.count < 3 || li.elementSize > 2 || computeHandle->ioOutQ[i].empty())
            continue;
          // ownership 不参与 stale 判定：HTP 对大输出会恒给零点（Pitfalls §3.16），
          // 50×50 的 M2 实测 output count=2500 恒为零，被这个检查误判成
          // "stale" 后无限重试直至 abort。其余输出正常说明这次执行是成功的。
          // 这里按层名排除，宁可放过一个恒零的 ownership，也不要把能用的模型
          // 卡死。
          {
            std::string lname = li.name;
            for (char& c : lname) c = (char)tolower((unsigned char)c);
            if (lname.find("own") != std::string::npos)
              continue;
          }
          bool allZero = true;
          for (uint8_t b : computeHandle->ioOutQ[i]) {
            if (b != 0) { allZero = false; break; }
          }
          if (allZero) {
            stale = true;
            fprintf(stderr, "SNPE: stale output (all-zero codes) on '%s' count=%zu\n",
                    li.name.c_str(), li.count);
            break;
          }
        }
        if (!stale)
          break;
        fprintf(stderr, "SNPE: stale output detected, re-Execute #%d\n", staleAttempt + 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const int rc2 =
            api->SNPEExecuteUserBuffers(snpe, computeHandle->ioInMap, computeHandle->ioOutMap);
        if (rc2 != 0) {
          throw std::runtime_error("Neural net: SNPE inference execution failed on stale retry (" +
                                   lastSnpeError() + ")");
        }
      }
      if (stale) {
        throw std::runtime_error(
            "Neural net: SNPE output buffers stayed all-zero after " +
            std::to_string(staleAttempt) + " re-Executes");
      }
    }
    tExecEnd = snpeClk::now();

    // Dequantize int8 outputs / convert fp16 outputs into the float vectors
    // Stage 3 packs. int8: real = (code - stepFor0) * step, byte read as
    // unsigned (0..255) or signed (-128..127) to match the convention chosen
    // when stepFor0 was derived. fp16: plain IEEE half -> float.
    for (size_t i = 0; i < computeHandle->outputLayers.size(); i++) {
      const LayerInfo& li = computeHandle->outputLayers[i];
      if (li.elementSize != 1 && li.elementSize != 2) continue;
      std::vector<float>& dst = computeHandle->outputTensors[i];
      if (dst.size() != li.count) dst.resize(li.count);
      if (li.elementSize == 2) {
        const uint16_t* codes = reinterpret_cast<const uint16_t*>(
            computeHandle->ioOutQ[i].data());
        if (li.step > 0.0f) {
          // uFxp_16: real = (code - stepFor0) * step over the 16-bit code space.
          for (size_t k = 0; k < li.count; k++)
            dst[k] = (float)(((double)codes[k] - (double)li.stepFor0) * (double)li.step);
        } else {
          for (size_t k = 0; k < li.count; k++) dst[k] = snpeF16ToF32(codes[k]);
        }
      } else {
        for (size_t k = 0; k < li.count; k++) {
          const int code = li.tfSigned ? (int)(int8_t)computeHandle->ioOutQ[i][k]
                                       : (int)computeHandle->ioOutQ[i][k];
          dst[k] = (float)(code - li.stepFor0) * li.step;
        }
      }
    }
    // 一次性诊断输出：int8 dlc 在 HTP 上数值不对，而 PC 的 CPU runtime 正常，
    // 差别只能从「设备实际返回的原始码值」看出来。前几个 NN 线程的第一次 eval
    // 会把每个输出层前 8 个原始字节、本引擎的转换结果、以及 min/step/stepFor0/
    // 符号约定打进 stderr（App 把引擎 stderr 收进日志）。
    {
      static std::atomic<int> dumped{0};
      if (dumped.fetch_add(1) < 8) {
        // 同时写 stderr 和文件：App 的日志界面不一定保存我们的 fprintf。作用域
        // 存储下 app 不能写 /storage/emulated/0 根目录，所以按优先级试：应用私有
        // 目录（引擎以 app uid 运行，一定可写，adb root 可读）→ /data/local/tmp
        // （测试机 su 场景）→ 公共目录（有 MANAGE_EXTERNAL_STORAGE 时能成）。
        // 每次 eval 都 fopen×3 + 写 stderr 是纯开销（App 里"变慢"就是它）。
        // 只保留前 4 次调用的诊断输出。
        static std::atomic<int> snpeDumpN{0};
        const bool doSnpeDump = snpeDumpN.fetch_add(1, std::memory_order_relaxed) < 4;
        FILE* df = doSnpeDump ? fopen("/data/data/net.kir.baduk_ai/files/app/kt_snpe_dump.txt", "a")
                              : nullptr;
        if (doSnpeDump && df == nullptr) df = fopen("/data/local/tmp/kt_snpe_dump.txt", "a");
        if (doSnpeDump && df == nullptr) df = fopen("/storage/emulated/0/kt_snpe_dump.txt", "a");
        for (size_t ii = 0; ii < computeHandle->outputLayers.size(); ii++) {
          const LayerInfo& li = computeHandle->outputLayers[ii];
          if (li.elementSize != 1) continue;
          for (int pass = 0; pass < 2; pass++) {
            FILE* out = (pass == 0) ? (doSnpeDump ? stderr : nullptr) : df;
            if (out == nullptr) continue;
            if (out == nullptr) continue;
            fprintf(out, "SNPE-DUMP layer=%s count=%d min=%.6f step=%.6f stepFor0=%ld "
                    "signed=%d rawbytes=",
                    li.name.c_str(), (int)li.count, (double)li.min, (double)li.step,
                    (long)li.stepFor0, li.tfSigned ? 1 : 0);
            const size_t n = li.count < 8 ? li.count : 8;
            for (size_t k = 0; k < n; k++)
              fprintf(out, "%d%s", (int)computeHandle->ioOutQ[ii][k], k + 1 < n ? "," : "");
            fprintf(out, " converted=");
            for (size_t k = 0; k < n; k++) {
              const int code = li.tfSigned ? (int)(int8_t)computeHandle->ioOutQ[ii][k]
                                           : (int)computeHandle->ioOutQ[ii][k];
              fprintf(out, "%.4f%s", (double)((code - li.stepFor0) * li.step),
                      k + 1 < n ? "," : "");
            }
            fprintf(out, "\n");
            // 全张量统计：只看前 16 字节判断不出整体是否退化。int8 在设备上曾
            // 输出恒定值，头部随之算出满屏 50.0/0.0；min/max/mean/std 一眼可辨。
            {
              const size_t cnt = li.count;
              double mn = 1e300, mx = -1e300, sum = 0, sum2 = 0;
              for (size_t k = 0; k < cnt; k++) {
                const int code = li.tfSigned ? (int)(int8_t)computeHandle->ioOutQ[ii][k]
                                             : (int)computeHandle->ioOutQ[ii][k];
                const double v = (double)(code - (long)li.stepFor0) * li.step;
                if (v < mn) mn = v;
                if (v > mx) mx = v;
                sum += v;
                sum2 += v * v;
              }
              const double mean = cnt ? sum / (double)cnt : 0.0;
              const double var = cnt ? sum2 / (double)cnt - mean * mean : 0.0;
              fprintf(out, "  STATS n=%zu min=%.4f max=%.4f mean=%.4f std=%.4f\n",
                      cnt, mn, mx, mean, var > 0 ? std::sqrt(var) : 0.0);
              // 原始 int8 code 落盘（第二个通道：判断是"反量化读错"还是"HTP 执行不同"）。
              // 若 code 分布与 PC 端一致 -> 执行相同、我们反量化错；否则执行不同。
              if (const char* cd = getenv("KATAGO_SNPE_CODE_DUMP")) {
                static std::atomic<int> codeDumped{0};
                if (codeDumped.fetch_add(1) == 0) {
                  if (FILE* cf = fopen(cd, "wb")) {
                    int32_t h2[3] = {(int32_t)cnt, (int32_t)li.stepFor0, li.tfSigned ? 1 : 0};
                    fwrite(h2, sizeof(int32_t), 3, cf);
                    fwrite(computeHandle->ioOutQ[ii].data(), 1, cnt, cf);
                    fprintf(cf, "");
                    fclose(cf);
                  }
                }
              }
            }
          }
        }
        if (df != nullptr) fclose(df);
      }
    }
    tPostEnd = snpeClk::now();

    // 输入落盘：PC 上用同一批字节跑 trunk ONNX/dlc，就能判断"设备 trunk"对不对
    // （对 → 头部错；不对 → dlc 导出错）。
      const char* inDumpPath = getenv("KATAGO_INPUT_DUMP");
      if (inDumpPath == nullptr) {
        static char inPathBuf[512] = {0};
        static bool probed = false;
        if (!probed) {
          probed = true;
          FILE* pf0 = fopen("/data/data/net.kir.baduk_ai/files/app/kt_input_dump_path", "r");
          if (pf0 != nullptr) {
            if (fgets(inPathBuf, sizeof(inPathBuf), pf0) != nullptr) {
              char* nl = strchr(inPathBuf, '\n');
              if (nl) *nl = 0;
            }
            fclose(pf0);
          }
        }
        if (inPathBuf[0]) inDumpPath = inPathBuf;
      }
    if (const char* id = inDumpPath) {
      static std::atomic<int> inDumped{0};
      const int dumpIdx = inDumped.fetch_add(1, std::memory_order_relaxed);
      // 两种模式：
      //   路径以 '/' 结尾 -> 目录模式，每次评估落一个 in_NNNNN.bin（标定集要的是
      //     不同局面的分布；只落第一次会得到"同一个空盘的 396 份拷贝"，用这种
      //     数据做 min-max 标定，激活量程会被单点分布撑坏，int8 直接失效）。
      //   否则 -> 老的单文件模式，只落第一次（调试单个样本时用）。
      const size_t idLen = strlen(id);
      const bool dirMode = idLen > 0 && id[idLen - 1] == '/';
      if (dirMode || dumpIdx == 0) {
        char pathBuf[600];
        const char* path = id;
        if (dirMode) {
          snprintf(pathBuf, sizeof(pathBuf), "%sin_%05d.bin", id, dumpIdx);
          path = pathBuf;
        }
        if (FILE* f = fopen(path, "wb")) {
          auto put = [&](const char* tag, const std::vector<float>& v) {
            char t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            strncpy(t, tag, 7);
            fwrite(t, 1, 8, f);
            int64_t n = (int64_t)v.size();
            fwrite(&n, sizeof(int64_t), 1, f);
            if (n > 0) fwrite(v.data(), sizeof(float), (size_t)n, f);
          };
          int32_t hdr[3] = {computeHandle->nnXLen, computeHandle->nnYLen, in->symmetry};
          fwrite(hdr, sizeof(int32_t), 3, f);
          {
            int32_t sy = in->symmetry;
            fwrite(&sy, sizeof(int32_t), 1, f);   // symmetry of the row that owns SP/GL/MK
          }
          put("SP", computeHandle->spatial);
          put("GL", computeHandle->global);
          put("MK", computeHandle->maskBuf);
          fclose(f);
        }
      }
    }

    bool headComputed = false;
    // 拆分模式：图只有一个输出、元素数 = area*cTrunk → 它是主干特征图，
    // 5 个头在 CPU 侧算（与 litertbackend 的 split 分支同一套 computeNNHead）。
    {
      // (headComputed 声明提升到外层作用域，Stage3 的门要用)
      // tap 模式（原版 BadukAI/zhizi 的切法）：图输出三个张量，
      //   [0] conv1p 输出 (area*cP1)  [1] conv1g 后 biasg (area*cP1)  [2] value conv1 (area*cV1)
      // 主干末端的 norm/激活与头部第一层卷积都已在图内算完 —— 图边界量程只有 ~10，
      // int8 步长 0.08 级；而在主干原始输出处切图时量程上千、步长 ~8，特征会被压平。
      if (computeHandle->hasHead && computeHandle->outputTensors.size() == 3) {
        const int areaS = computeHandle->nnXLen * computeHandle->nnYLen;
        const size_t wantP = (size_t)areaS * (size_t)computeHandle->headWeights.cP1;
        const size_t wantV = (size_t)areaS * (size_t)computeHandle->headWeights.cV1;
        auto& ot = computeHandle->outputTensors;
        // conv1p 与 conv1g 的通道数完全相同（都是 cP1），靠元素数区分不了；
        // SNPE 的 GetOutputTensorNames 顺序也不保证等于我们传入的顺序，
        // 一旦两支路换位，policy 会整体错而 value 正常 —— 必须按张量名认领。
        //
        // 实测（b18_taps）：传进去的是层名，但 SNPE 解析出来的是张量名，
        //   model.policy_head.conv1p/918      <- p 支路
        //   model.policy_head.biasg/bias/921  <- g 支路（converter 把 scale+bias 折进 conv，
        //                                       张量名里没有 "conv1g"，只有 "biasg"）
        //   model.value_head.conv1/944        <- v 支路
        // 早期只认 "conv1g"，导致 idxG=-1 退回声明顺序，p/g 对调、policy 全错。
        int idxP = -1, idxG = -1, idxV = -1;
        const auto& ol = computeHandle->outputLayers;
        for (size_t i = 0; i < ol.size() && i < ot.size(); i++) {
          const std::string& nm = ol[i].name;
          // The original app's export names the taps PartitionedCall/OutputOp
          // (conv1p, Conv2d 384->48), OutputOp_1 (g branch) and OutputOp_2
          // (value conv1) -- match the suffixed names first so plain
          // "OutputOp" does not claim all three.
          const bool isG = nm.find("OUTG1") != std::string::npos ||
                           nm.find("biasg") != std::string::npos ||
                           nm.find("conv1g") != std::string::npos ||
                           nm.find("actg") != std::string::npos ||
                           nm.find("gmish") != std::string::npos ||
                           nm.find("OutputOp_1") != std::string::npos;
          const bool isV = nm.find("OUTV1") != std::string::npos ||
                           nm.find("value_head") != std::string::npos ||
                           nm.find("OutputOp_2") != std::string::npos;
          const bool isP = nm.find("OUTP1") != std::string::npos ||
                           nm.find("conv1p") != std::string::npos ||
                           (nm.find("OutputOp") != std::string::npos && !isG && !isV);
          if (isP) idxP = (int)i;
          else if (isG) idxG = (int)i;
          else if (isV) idxV = (int)i;
        }
        if (idxP < 0 || idxG < 0 || idxV < 0) {
          // 绝不静默退回声明顺序：那会把 p/g 对调，policy 全错却看不出报错。
          static int errOnce = 0;
          if (errOnce++ < 3) {
            fprintf(stderr, "SNPE: TAP-ID-FAILED p=%d g=%d v=%d; outputs are:", idxP, idxG, idxV);
            for (size_t i = 0; i < ol.size(); i++) fprintf(stderr, " [%zu]%s", i, ol[i].name.c_str());
            fprintf(stderr, "\n");
          }
          throw std::runtime_error("SNPE: cannot identify the three tap outputs by name");
        }
        if (areaS > 0 && ot[idxP].size() == wantP && ot[idxG].size() == wantP && ot[idxV].size() == wantV) {
          std::vector<float> mask((size_t)areaS, 1.0f);
          if (computeHandle->maskBuf.size() == (size_t)areaS) mask = computeHandle->maskBuf;
          float maskSum = 0.0f;
          for (size_t i = 0; i < mask.size(); i++) maskSum += mask[i];
          if (!(maskSum > 0.0f)) maskSum = (float)areaS;
          computeHandle->raw.assign((size_t)kRawOutputs, 0.0f);
          kago::computeNNHeadTaps(computeHandle->headWeights, computeHandle->nnXLen,
                                  computeHandle->nnYLen,
                                  ot[idxP].data(), ot[idxG].data(), ot[idxV].data(),
                                  mask.data(), maskSum,
                                  computeHandle->raw.data() + kPolicyOffset,
                                  computeHandle->raw.data() + kValueOffset,
                                  computeHandle->raw.data() + kScoreOffset,
                                  computeHandle->raw.data() + kOwnershipOffset);
          for (int i = 0; i < areaS + 1; i++)
            computeHandle->raw[kOptimisticPolicyOffset + i] =
                computeHandle->raw[kPolicyOffset + i];
          headComputed = true;
          static int loggedTaps = 0;
          if (loggedTaps++ < 1)
            fprintf(stderr, "SNPE: tap model, head computed on CPU (cP1=%d cV1=%d)\n",
                    computeHandle->headWeights.cP1, computeHandle->headWeights.cV1);
        }
      }
      if (computeHandle->hasHead && computeHandle->outputTensors.size() == 1) {
        const int areaS = computeHandle->nnXLen * computeHandle->nnYLen;
        const size_t want = (size_t)areaS * (size_t)computeHandle->headWeights.cTrunk;
        if (areaS > 0 && computeHandle->outputTensors[0].size() == want) {
          std::vector<float> mask((size_t)areaS, 1.0f);
          if (computeHandle->maskBuf.size() == (size_t)areaS)
            mask = computeHandle->maskBuf;
          float maskSum = 0.0f;
          for (size_t i = 0; i < mask.size(); i++) maskSum += mask[i];
          if (!(maskSum > 0.0f)) maskSum = (float)areaS;
          computeHandle->raw.assign((size_t)kRawOutputs, 0.0f);
          kago::computeNNHead(computeHandle->headWeights, computeHandle->nnXLen,
                              computeHandle->nnYLen,
                              computeHandle->outputTensors[0].data(), mask.data(), maskSum,
                              computeHandle->raw.data() + kPolicyOffset,
                              computeHandle->raw.data() + kValueOffset,
                              computeHandle->raw.data() + kScoreOffset,
                              computeHandle->raw.data() + kOwnershipOffset);
          // 这个导出没有独立的 optimistic 头，镜像 policy 即可
          for (int i = 0; i < areaS + 1; i++)
            computeHandle->raw[kOptimisticPolicyOffset + i] =
                computeHandle->raw[kPolicyOffset + i];
          headComputed = true;
          static int logged = 0;
          if (logged++ < 1)
            fprintf(stderr, "SNPE: split model, head computed on CPU (cTrunk=%d)\n",
                    computeHandle->headWeights.cTrunk);
        }
      }
      if (headComputed) {
        // 头已经写进 raw，跳过下面按元素数识别输出的整图打包。
        // 但先落盘（与整网路径的 KATAGO_RAW_DUMP 同一格式），否则拆分拿不到对比样本。
      if (rawDumpPath == nullptr) {
        static char rawPathBuf[512];
        static bool probed = false;
        if (!probed) {
          probed = true;
          FILE* rf0 = fopen("/data/data/net.kir.baduk_ai/files/app/kt_raw_dump_path", "r");
          if (rf0 != nullptr) {
            if (fgets(rawPathBuf, sizeof(rawPathBuf), rf0) != nullptr) {
              char* nl = strchr(rawPathBuf, '\n');
              if (nl) *nl = 0;
            }
            fclose(rf0);
          }
        }
        if (rawPathBuf[0]) rawDumpPath = rawPathBuf;
      }
        if (const char* rd = rawDumpPath) {
          static std::atomic<int> rawDumped{0};
          if (rawDumped.fetch_add(1) == 0) {
            if (FILE* rf = fopen(rd, "wb")) {
              int hdr[4] = {area, kPolicyOffset, kValueOffset, in->symmetry};
              fwrite(hdr, sizeof(int), 3, rf);
              fwrite(computeHandle->raw.data(), sizeof(float), computeHandle->raw.size(), rf);
              { int64_t npol = (int64_t)computeHandle->policy.size();
                    fwrite(&npol, sizeof(int64_t), 1, rf);
                    if (npol > 0) fwrite(computeHandle->policy.data(), sizeof(float), (size_t)npol, rf); }
              fclose(rf);
            }
          }
        }
        // 不再 return：下面的 Stage3 会按 headComputed 跳过，但 blend、
        // copyOutputsWithSymmetry、value/ownership 输出必须照常执行——
        // 早退会让 out.policyProbs 永远为空，搜索拿到空 policy 等于随机选点
        // （实测着法全是边线，而 raw dump 里 policy 明明是对的）。
      }
    }

    if (!headComputed) {
    // Stage 3: identify outputs by element count (mirrors litert's packRaw --
    // converters disagree on order, and reading positionally can pick the
    // one-float pass tensor as the policy) and lay them out in raw.
    // Two policy layouts exist, selected by count exactly like onnxbackend's
    // numPolicyChannels branch:
    //   1ch: policy = area                 (base logits only)
    //   2ch: policy = area*2               (base + optimism logits; the
    //        bound tensor is NATIVE/NHWC, so the channels interleave at
    //        stride2) and pass = 2         (base + optimism pass)
    // outputTensors is already filled in place (persistent, see above).
    computeHandle->raw.assign((size_t)kRawOutputs, 0.0f);
    {
      std::vector<std::vector<float>>& ots = computeHandle->outputTensors;
      int iPol = -1, iPol2 = -1, iPass = -1, iPass2 = -1;
      int iValue = -1, iScore = -1, iOwn = -1;
      // SNPE returns bound outputs in ITS OWN order (measured: ownership first,
      // then pass, policy, score, value), not the order SetOutputLayers was
      // given. Assigning by arrival used to let the first area-sized tensor
      // (ownership) claim iPol, after which iOwn stayed -1: ownership packed as
      // all zeros (the "situation" display collapses) while the real policy
      // tensor was ignored. So: collect first, assign after -- two passes.
      std::vector<int> areaTensors;
      for (size_t i = 0; i < ots.size(); i++) {
        const size_t n = ots[i].size();
        if (n == (size_t)area * 2) {
          iPol2 = (int)i;  // two-channel policy (base + optimism)
        } else if (n == (size_t)area) {
          areaTensors.push_back((int)i);
        } else if (n == 2) {
          iPass2 = (int)i;  // two-channel pass (base + optimism)
        } else if (n == 1) {
          if (iPass < 0) iPass = (int)i;
        } else if (n == 3) {
          if (iValue < 0) iValue = (int)i;
        } else if (n == 4 || n == 6) {
          if (iScore < 0) iScore = (int)i;
        }
      }
      // Two area-sized tensors (policy + ownership) cannot be told apart by
      // count, and SNPE's return order is not the SetOutputLayers order --
      // measured on a11b dlc it was ownership FIRST. Trusting the order packed
      // the ownership map as the policy: its0/1 values softmax to a flat
      // distribution, which is exactly the "every move is wrong" symptom (and
      // it silently poisoned the20b dlc too, whose engine-side policy was
      // never cross-checked against snpe-net-run). KataGo's ownership head is
      // the one whose tensor name says so in every export seen so far
      // (OutputOwnership_0231, vownership/w/325_0231), so pick by name and
      // fall back to arrival order only when the name carries no hint.
      auto looksLikeOwnership = [&](int idx) {
        std::string s = computeHandle->outputLayers[(size_t)idx].name;
        for (char& c : s) c = (char)tolower((unsigned char)c);
        return s.find("own") != std::string::npos;
      };
      if (iPol2 >= 0) {
        // Two-channel policy present: the remaining area-sized tensor (if any)
        // is the ownership map.
        for (int idx : areaTensors) {
          if (looksLikeOwnership(idx)) { iOwn = idx; break; }
        }
        if (iOwn < 0 && !areaTensors.empty()) iOwn = areaTensors[0];
      } else if (areaTensors.size() >= 1) {
        // Single-channel policy: the non-ownership area tensor is the policy,
        // the ownership-named one (when present) is ownership.
        for (int idx : areaTensors) {
          if (!looksLikeOwnership(idx)) { iPol = idx; break; }
        }
        if (iPol < 0) iPol = areaTensors[0];
        for (int idx : areaTensors) {
          if (idx != iPol && looksLikeOwnership(idx)) { iOwn = idx; break; }
        }
        if (iOwn < 0 && areaTensors.size() >= 2) {
          for (int idx : areaTensors) {
            if (idx != iPol) { iOwn = idx; break; }
          }
        }
      }
      if (iPol < 0 && iPol2 < 0) {
        std::string sizes;
        for (size_t i = 0; i < ots.size(); i++) {
          if (i) sizes += ",";
          sizes += std::to_string(ots[i].size());
        }
        fail("Neural net: no policy tensor among " + std::to_string(ots.size()) +
             " output(s) (sizes: " + sizes + ") for a " + std::to_string(area) +
             "-point board -- not a recognised KataGo export, policy would be all zeros");
      }
      auto copyInto = [&](size_t offset, int idx, size_t maxCount) {
        if (idx < 0) return;
        const std::vector<float>& src = ots[(size_t)idx];
        const size_t n = src.size() < maxCount ? src.size() : maxCount;
        std::copy(src.begin(), src.begin() + n, computeHandle->raw.begin() + offset);
      };
      if (iPol2 >= 0) {
        // Two-channel policy: split base / optimism according to the tensor's
        // ACTUAL dims, because converters differ on whether the bound node
        // output is NHWC [1,H,W,2] (channels interleaved at stride2) or the
        // transposed NCHW [1,2,H,W] (channels in two contiguous halves).
        // Reading it the wrong way silently scrambles the policy -- which is
        // what made every move choice wrong.
        const std::vector<float>& p2 = ots[(size_t)iPol2];
        const std::vector<int>& dims = computeHandle->outputLayers[iPol2].dims;
        bool channelLast = dims.size() == 4 && dims[3] == 2 && dims[1] != 2;
        // KATAGO_POL_NCHW=1 强制按 NCHW 解析（调试用）
        if (const char* e = getenv("KATAGO_POL_NCHW")) { if (atoi(e) != 0) channelLast = false; }
        if (channelLast) {
          for (size_t i = 0; i < (size_t)area && i * 2 + 1 < p2.size(); i++) {
            computeHandle->raw[kPolicyOffset + i] = p2[i * 2];
            computeHandle->raw[kOptimisticPolicyOffset + i] = p2[i * 2 + 1];
          }
        } else {
          const size_t half = p2.size() / 2;
          for (size_t i = 0; i < (size_t)area && i < half; i++) {
            computeHandle->raw[kPolicyOffset + i] = p2[i];
            computeHandle->raw[kOptimisticPolicyOffset + i] = p2[half + i];
          }
        }
      } else {
        const std::vector<float>& pol = ots[(size_t)iPol];
        const size_t n = pol.size() < (size_t)area ? pol.size() : (size_t)area;
        std::copy(pol.begin(), pol.begin() + n, computeHandle->raw.begin() + kPolicyOffset);
        // Single-channel export has no optimistic-policy head; mirror policy so
        // the optimism blend below is a no-op rather than a zeroed read.
        std::copy(pol.begin(), pol.begin() + n,
                  computeHandle->raw.begin() + kOptimisticPolicyOffset);
      }
      if (iPass2 >= 0) {
        const std::vector<float>& pp = ots[(size_t)iPass2];
        const float base = pp.size() > 0 ? pp[0] : 0.0f;
        computeHandle->raw[kPolicyOffset + area] = base;
        computeHandle->raw[kOptimisticPolicyOffset + area] = pp.size() > 1 ? pp[1] : base;
      } else {
        const float pass = iPass >= 0 && !ots[(size_t)iPass].empty() ? ots[(size_t)iPass][0] : 0.0f;
        computeHandle->raw[kPolicyOffset + area] = pass;
        computeHandle->raw[kOptimisticPolicyOffset + area] = pass;
      }
      copyInto(kValueOffset, iValue, 3);
      copyInto(kScoreOffset, iScore, 6);
      copyInto(kOwnershipOffset, iOwn, (size_t)area);
    }

    // 最终 policy/value/score/ownership 落盘。整网与拆分两条路都在这里填 raw，
    // 所以同一个 env 就能拿两边的同位置输出逐点对比（拆分错在哪一目了然）。
    if (const char* rd = rawDumpPath) {
      static std::atomic<int> rawDumped{0};
      if (rawDumped.fetch_add(1) == 0) {
        if (FILE* rf = fopen(rd, "wb")) {
          int hdr[3] = {area, kPolicyOffset, kValueOffset};
          fwrite(hdr, sizeof(int), 3, rf);
          fwrite(computeHandle->raw.data(), sizeof(float), computeHandle->raw.size(), rf);
          { int64_t npol = (int64_t)computeHandle->policy.size();
                fwrite(&npol, sizeof(int64_t), 1, rf);
                if (npol > 0) fwrite(computeHandle->policy.data(), sizeof(float), (size_t)npol, rf); }
          fclose(rf);
        }
      }
    }

    }   // end of !headComputed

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

  // 搜索真正消费的是 blend 之后的 policyProbs；在它填好之后再落盘一次（追加）。
  // 只追加第一次，否则每次 eval 都涨 1452B（1.6MB 的 dump 就是这么来的）。
  if (const char* rd = rawDumpPath) {
    static std::atomic<int> polAppended{0};
    if (polAppended.fetch_add(1, std::memory_order_relaxed) == 0)
    if (FILE* rf = fopen(rd, "ab")) {
      int64_t npol = (int64_t)computeHandle->policy.size();
      fwrite(&npol, sizeof(int64_t), 1, rf);
      if (npol > 0)
        fwrite(computeHandle->policy.data(), sizeof(float), (size_t)npol, rf);
      fclose(rf);
    }
  }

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

    // Ownership map. 之前漏了这一段：raw[kOwnershipOffset] 一直有值
    // （SNPE-DUMP 实测 b18 -0.028..0.063、b28 -0.027..0.042），但从来没拷进
    // out.whiteOwnerMap，于是 kata-raw-nn 的 whiteOwnership 恒为 0、App 的
    // 归属图也拿不到数据。LiteRT 后端（litertbackend.cpp）一直有这段，
    // 两条后端对齐即可。
    if (in->includeOwnerMap && out.whiteOwnerMap != NULL) {
      SymmetryHelpers::copyOutputsWithSymmetry(raw + kOwnershipOffset, out.whiteOwnerMap, 1,
                                               computeHandle->nnYLen, computeHandle->nnXLen,
                                               in->symmetry);
    }
  }

  // 无条件落盘计时（每 64 次 eval 覆写一次）。原来只有 KATAGO_SNPE_TIME=1 才打，
  // 而 App 注入不了 env，所以 dlc 路径一直拿不到 kt_timing.txt —— 表现为
  // "1100 visits 却没有 timing 文件"。
  {
    static std::atomic<long long> nCalls{0}, aS1{0}, aBind{0}, aExec{0},
        aPost{0}, aPack{0};
    static snpeClk::time_point tFirst{};
    const auto us = [](snpeClk::time_point a, snpeClk::time_point b) {
      return (long long)std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    aS1.fetch_add(us(t0, tStage1End), std::memory_order_relaxed);
    aBind.fetch_add(us(tStage1End, tBindEnd), std::memory_order_relaxed);
    aExec.fetch_add(us(tBindEnd, tExecEnd), std::memory_order_relaxed);
    aPost.fetch_add(us(tExecEnd, tPostEnd), std::memory_order_relaxed);
    aPack.fetch_add(us(tPostEnd, snpeClk::now()), std::memory_order_relaxed);
    const long long c = nCalls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (c == 1) tFirst = snpeClk::now();
    if (c % 64 == 0) {
      const double secs =
          std::chrono::duration<double>(snpeClk::now() - tFirst).count();
      const double k = 64.0;
      const double rate = secs > 0.2 ? (double)c / secs : 0.0;
      if (FILE* tfp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_timing.txt", "w")) {
        const long long v1 = aS1.exchange(0, std::memory_order_relaxed);
        const long long v2 = aBind.exchange(0, std::memory_order_relaxed);
        const long long v3 = aExec.exchange(0, std::memory_order_relaxed);
        const long long v4 = aPost.exchange(0, std::memory_order_relaxed);
        const long long v5 = aPack.exchange(0, std::memory_order_relaxed);
        const int dsp = (api->UtilIsRuntimeAvailable != nullptr)
                            ? (int)api->UtilIsRuntimeAvailable(kRtDsp) : -1;
        const int gpu = (api->UtilIsRuntimeAvailable != nullptr)
                            ? (int)api->UtilIsRuntimeAvailable(kRtGpu) : -1;
        const int cpu = (api->UtilIsRuntimeAvailable != nullptr)
                            ? (int)api->UtilIsRuntimeAvailable(0) : -1;
        fprintf(tfp,
                "rate=%.0f/s calls=%lld secs=%.1f | stage1=%.2f bind+quant=%.2f "
                "execute=%.2f post=%.2f pack=%.2f total=%.2f ms | DSP=%d GPU=%d CPU=%d\n",
                rate, c, secs, v1 / k, v2 / k, v3 / k, v4 / k, v5 / k,
                (v1 + v2 + v3 + v4 + v5) / k, dsp, gpu, cpu);
        fclose(tfp);
      }
    }
  }

  if (getenv("KATAGO_SNPE_TIME") != nullptr) {
    const auto ms = [](snpeClk::time_point a, snpeClk::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto tEnd = snpeClk::now();
    fprintf(stderr,
            "SNPE time: batch=%d stage1=%.2f bind+quant=%.2f execute=%.2f post=%.2f "
            "pack=%.2f total=%.2f ms\n",
            numBatchEltsFilled, ms(t0, tStage1End), ms(tStage1End, tBindEnd),
            ms(tBindEnd, tExecEnd), ms(tExecEnd, tPostEnd), ms(tPostEnd, tEnd), ms(t0, tEnd));
  }
}

}  // namespace NeuralNetSNPE

#endif  // USE_SNPE_BACKEND