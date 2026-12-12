#include "../neuralnet/snpeapi.h"

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace NeuralNetSNPE {
namespace {

std::once_flag g_once;
bool g_attempted = false;
bool g_loaded = false;
bool g_ok = false;
void* g_handle = nullptr;
std::string g_libPath;
std::string g_err;
std::vector<std::string> g_missing;
int g_resolved = 0;
int g_total = 0;
SnpeApi g_apiStorage;
SnpeApi* g_api = nullptr;

std::vector<std::string> splitPathList(const char* s) {
  std::vector<std::string> out;
  if (s == nullptr) return out;
  const char* p = s;
  while (*p != '\0') {
    const char* q = strchr(p, ':');
    const size_t n = (q != nullptr) ? (size_t)(q - p) : strlen(p);
    if (n > 0) out.emplace_back(p, n);
    if (q == nullptr) break;
    p = q + 1;
  }
  return out;
}

bool fileExists(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (f == nullptr) return false;
  fclose(f);
  return true;
}

// 依次尝试：裸名（让 ld 按 LD_LIBRARY_PATH 找）→ 把 LD_LIBRARY_PATH 的每一段
// 当目录拼绝对路径。后者是必须的：dlopen 的裸名搜索只看调用方 RUNPATH 和默认
// 目录，而 SNPE 的运行库常常只存在于 App 自己的目录里。
void* openSnpeLib(std::string* pathOut, std::string* err) {
  // App（K90/Android17）的 linker namespace 把 /vendor/lib64 放在
  // /system/lib64 前面，libSNPE.so 的依赖会绑到 vendor 的旧版
  // libbinder/libc++ 上而 dlopen 失败。这里和 main.cpp 的 pinSystemLibcxx
  // 用同一手法：先用绝对路径把 system 版关键库以 RTLD_GLOBAL 预载，
  // 后续按 soname 解析就会命中已加载的 system 版本。
  {
    const char* sysLibs[] = {
      "/system/lib64/libc++.so",
      "/system/lib64/libbinder.so",
      "/system/lib64/libbinder_ndk.so",
    };
    for (const char* p : sysLibs) {
      void* sh = dlopen(p, RTLD_LAZY | RTLD_GLOBAL);
      if (sh == nullptr) {
        const char* e = dlerror();
        fprintf(stderr, "SNPE: preload %s failed: %s\n", p, e != nullptr ? e : "(no error text)");
      }
    }
  }

  const char* names[] = {"libSNPE.so", "libsnpe.so"};
  const bool dbgDlopen = getenv("KATAGO_SNPE_DEBUG_DLOPEN") != nullptr;
  for (const char* name : names) {
    void* h = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (h != nullptr) {
      *pathOut = name;
      return h;
    }
    {
      const char* e = dlerror();
      fprintf(stderr, "SNPE dlopen(%s): %s\n", name, e != nullptr ? e : "(no error text)");
    }
  }
  const std::vector<std::string> dirs = splitPathList(getenv("LD_LIBRARY_PATH"));
  for (const std::string& dir : dirs) {
    for (const char* name : names) {
      std::string p = dir;
      if (!p.empty() && p.back() != '/') p += "/";
      p += name;
      if (!fileExists(p)) continue;
      void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (h != nullptr) {
        *pathOut = p;
        return h;
      }
      // dlerror() 会清空错误状态：调用两次时第二次返回 nullptr，赋给
      // std::string 会崩在 __strlen（实测 K90/Android17 的 tombstone:
      // #00 __strlen -> basic_string::operator= -> call_once -> loadApi）。
      // 只调用一次并先存下来。
      const char* e = dlerror();
      fprintf(stderr, "SNPE dlopen(%s): %s\n", p.c_str(), e != nullptr ? e : "(no error text)");
      if (err != nullptr && err->empty()) {
        *err = (e != nullptr) ? e : "dlopen failed (no dlerror text)";
      }
    }
  }
  pathOut->clear();
  return nullptr;
}

#define LOAD_SYM(field, sym)                                       \
  do {                                                             \
    g_api->field = (decltype(g_api->field))dlsym(g_handle, sym);   \
    g_total++;                                                     \
    if (g_api->field != nullptr) {                                 \
      g_resolved++;                                                \
    } else {                                                       \
      g_missing.emplace_back(sym);                                 \
    }                                                              \
  } while (0)

void doLoad(std::string* err) {
  g_attempted = true;
  g_api = &g_apiStorage;

  // Reference engine (0x3f0b98) calls setenv("ADSP_LIBRARY_PATH",
  // ";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp", 1) at the
  // very start of main, before any SNPE call. The SNPE library reads this
  // when it initializes the DSP backend during Build. Setting it in the
  // shell is not sufficient — must be set in-process before dlopen.
  setenv("ADSP_LIBRARY_PATH",
         ";/system/lib/rfsa/adsp;/system/vendor/lib/rfsa/adsp;/dsp", 1);

  g_handle = openSnpeLib(&g_libPath, err);
  if (g_handle == nullptr) {
    if (err != nullptr) {
      if (err->empty()) *err = "找不到 libSNPE.so（裸名与 LD_LIBRARY_PATH 各段都试过）";
      *err = "dlopen: " + *err;
    }
    return;
  }

  // 容器
  LOAD_SYM(DlContainerOpen, "Snpe_DlContainer_Open");
  LOAD_SYM(DlContainerDelete, "Snpe_DlContainer_Delete");
  LOAD_SYM(DlContainerOpenBuffer, "Snpe_DlContainer_OpenBuffer");
  LOAD_SYM(DlContainerSave, "Snpe_DlContainer_Save");
  // 运行期顺序列表
  LOAD_SYM(RuntimeListCreate, "Snpe_RuntimeList_Create");
  LOAD_SYM(RuntimeListAdd, "Snpe_RuntimeList_Add");
  LOAD_SYM(RuntimeListDelete, "Snpe_RuntimeList_Delete");
  // 字符串列表
  LOAD_SYM(StringListCreate, "Snpe_StringList_Create");
  LOAD_SYM(StringListAppend, "Snpe_StringList_Append");
  LOAD_SYM(StringListSize, "Snpe_StringList_Size");
  LOAD_SYM(StringListAt, "Snpe_StringList_At");
  LOAD_SYM(StringListDelete, "Snpe_StringList_Delete");
  // builder
  LOAD_SYM(SNPEBuilderCreate, "Snpe_SNPEBuilder_Create");
  LOAD_SYM(SNPEBuilderDelete, "Snpe_SNPEBuilder_Delete");
  LOAD_SYM(SNPEBuilderSetRuntimeProcessorOrder, "Snpe_SNPEBuilder_SetRuntimeProcessorOrder");
  LOAD_SYM(SNPEBuilderSetPerformanceProfile, "Snpe_SNPEBuilder_SetPerformanceProfile");
  LOAD_SYM(SNPEBuilderSetProfilingLevel, "Snpe_SNPEBuilder_SetProfilingLevel");
  LOAD_SYM(SNPEBuilderSetExecutionPriorityHint, "Snpe_SNPEBuilder_SetExecutionPriorityHint");
  LOAD_SYM(SNPEBuilderSetUseUserSuppliedBuffers, "Snpe_SNPEBuilder_SetUseUserSuppliedBuffers");
  LOAD_SYM(SNPEBuilderSetOutputLayers, "Snpe_SNPEBuilder_SetOutputLayers");
  LOAD_SYM(SNPEBuilderSetInitCacheMode, "Snpe_SNPEBuilder_SetInitCacheMode");
  LOAD_SYM(SNPEBuilderSetAcceleratedInit, "Snpe_SNPEBuilder_SetAcceleratedInit");
  LOAD_SYM(SNPEBuilderSetCacheCompatibilityMode, "Snpe_SNPEBuilder_SetCacheCompatibilityMode");
  LOAD_SYM(SNPEBuilderSetDebugMode, "Snpe_SNPEBuilder_SetDebugMode");
  LOAD_SYM(SNPEBuilderValidateCache, "Snpe_SNPEBuilder_ValidateCache");
  LOAD_SYM(SNPEBuilderBuild, "Snpe_SNPEBuilder_Build");
  LOAD_SYM(SNPEBuilderSave, "Snpe_SNPEBuilder_Save");
  // SNPE 本体
  LOAD_SYM(SNPEDelete, "Snpe_SNPE_Delete");
  LOAD_SYM(SNPEGetInputTensorNames, "Snpe_SNPE_GetInputTensorNames");
  LOAD_SYM(SNPEGetOutputTensorNames, "Snpe_SNPE_GetOutputTensorNames");
  LOAD_SYM(SNPEGetInputOutputBufferAttributes, "Snpe_SNPE_GetInputOutputBufferAttributes");
  LOAD_SYM(SNPEExecuteUserBuffers, "Snpe_SNPE_ExecuteUserBuffers");
  // 量化用户缓冲。参考引擎（libkatago.so 反汇编 0x11ac24–0x11ade0）走的就是这条：
  // UserBufferMap → 属性 → TF-N 编码取 min/step → 建缓冲 → Add。`.dlc` 是量化容器，
  // 必须按 TF-N 做定点转换。Snpe_UserBufferMap_* / Snpe_Util_CreateUserBuffer 等
  // 在这份库里全部实测导出（llvm-nm -D 已核），不是臆测。
  LOAD_SYM(UserBufferMapCreate, "Snpe_UserBufferMap_Create");
  LOAD_SYM(UserBufferMapDelete, "Snpe_UserBufferMap_Delete");
  LOAD_SYM(UserBufferMapAdd, "Snpe_UserBufferMap_Add");
  LOAD_SYM(IBufferAttributesDelete, "Snpe_IBufferAttributes_Delete");
  LOAD_SYM(IBufferAttributesGetElementSize, "Snpe_IBufferAttributes_GetElementSize");
  LOAD_SYM(IBufferAttributesGetEncodingRef, "Snpe_IBufferAttributes_GetEncoding_Ref");
  LOAD_SYM(IBufferAttributesGetEncodingType, "Snpe_IBufferAttributes_GetEncodingType");
  LOAD_SYM(IBufferAttributesGetDims, "Snpe_IBufferAttributes_GetDims");
  LOAD_SYM(TfNGetMin, "Snpe_UserBufferEncodingTfN_GetMin");
  LOAD_SYM(TfNGetQuantizedStepSize, "Snpe_UserBufferEncodingTfN_GetQuantizedStepSize");
  LOAD_SYM(TensorShapeCreateDimsSize, "Snpe_TensorShape_CreateDimsSize");
  LOAD_SYM(TensorShapeDelete, "Snpe_TensorShape_Delete");
  LOAD_SYM(TensorShapeRank, "Snpe_TensorShape_Rank");
  LOAD_SYM(TensorShapeAt, "Snpe_TensorShape_At");
  LOAD_SYM(UtilCreateUserBuffer, "Snpe_Util_CreateUserBuffer");
  LOAD_SYM(UserBufferEncodingFloatCreate, "Snpe_UserBufferEncodingFloat_Create");
  LOAD_SYM(UserBufferEncodingFloatDelete, "Snpe_UserBufferEncodingFloat_Delete");
  LOAD_SYM(UserBufferEncodingFloatNCreate, "Snpe_UserBufferEncodingFloatN_Create");
  LOAD_SYM(UserBufferEncodingFloatNDelete, "Snpe_UserBufferEncodingFloatN_Delete");
  LOAD_SYM(UserBufferEncodingTfNCreate, "Snpe_UserBufferEncodingTfN_Create");
  LOAD_SYM(UserBufferEncodingTfNDelete, "Snpe_UserBufferEncodingTfN_Delete");
  LOAD_SYM(IUserBufferDelete, "Snpe_IUserBuffer_Delete");
  // 用户缓冲（ApplicationBufferMap，float 直填，作为量化路径不可用时的兜底）
  LOAD_SYM(ApplicationBufferMapCreate, "Snpe_ApplicationBufferMap_Create");
  LOAD_SYM(ApplicationBufferMapDelete, "Snpe_ApplicationBufferMap_Delete");
  LOAD_SYM(ApplicationBufferMapClear, "Snpe_ApplicationBufferMap_Clear");
  LOAD_SYM(ApplicationBufferMapAddFloat, "Snpe_ApplicationBufferMap_AddFloat");
  // util
  LOAD_SYM(UtilGetLibraryVersion, "Snpe_Util_GetLibraryVersion");
  LOAD_SYM(UtilGetLastError, "Snpe_Util_GetLastError");
  LOAD_SYM(ErrorCodeGetLastErrorCode, "Snpe_ErrorCode_getLastErrorCode");
  LOAD_SYM(ErrorCodeGetLastErrorString, "Snpe_ErrorCode_GetLastErrorString");
  LOAD_SYM(ErrorCodeGetLastInfoString, "Snpe_ErrorCode_getLastInfoString");
  LOAD_SYM(UtilIsRuntimeAvailable, "Snpe_Util_IsRuntimeAvailable");
  LOAD_SYM(UtilInitializeLogging, "Snpe_Util_InitializeLogging");
  LOAD_SYM(UtilSetLogLevel, "Snpe_Util_SetLogLevel");

  g_ok = g_api->ok();
  g_loaded = true;
  if (!g_ok && err != nullptr) {
    std::string m;
    for (size_t i = 0; i < g_missing.size(); i++) {
      if (i != 0) m += ", ";
      m += g_missing[i];
    }
    *err = "libSNPE.so 缺关键符号: " + m;
  }
}

#undef LOAD_SYM

}  // namespace

SnpeApi* getApi() { return g_loaded ? (g_ok ? g_api : nullptr) : nullptr; }

bool loadApi(std::string* err) {
  std::call_once(g_once, [&] { doLoad(err); });
  if (!g_loaded) {
    if (err != nullptr && err->empty()) *err = "SNPE 尚未尝试加载";
    return false;
  }
  if (!g_ok && err != nullptr && err->empty()) *err = "libSNPE.so 关键符号不全";
  if (g_ok) {
    // Log level. SNPE's default is VERBOSE and it is not free: our runs
    // emitted ~12k stderr lines per search (124,180 lines for ten genmoves)
    // while the reference engine's whole session is85 lines -- it plainly
    // lowers the level. WARN keeps the diagnostics that matter (the
    // option-66 graph-setting warnings, transport errors) and drops the
    // INFO/VERBOSE chatter that is itself per-eval overhead.
    // KATAGO_SNPE_LOGLEVEL overrides (0=fatal 1=error 2=warn 3=info 4=verbose).
    static std::once_flag logOnce;
    std::call_once(logOnce, [] {
      int level = 2;
      if (const char* env = getenv("KATAGO_SNPE_LOGLEVEL")) level = atoi(env);
      if (g_api->UtilInitializeLogging != nullptr) g_api->UtilInitializeLogging(level);
      if (g_api->UtilSetLogLevel != nullptr) g_api->UtilSetLogLevel(level);
      fprintf(stderr, "SNPE: log level = %d (0=fatal 1=error 2=warn 3=info 4=verbose)\n",
              level);
    });
  }
  return g_ok;
}

bool isLoaded() { return g_loaded; }

int resolvedCount() { return g_resolved; }
int totalCount() { return g_total; }

std::string describe() {
  std::string s = "libSNPE.so: ";
  s += g_loaded ? (g_ok ? "已加载且符号齐全" : "已加载但符号不全") : "未加载";
  if (!g_libPath.empty()) s += "\n  路径: " + g_libPath;
  s += "\n  符号: " + std::to_string(g_resolved) + "/" + std::to_string(g_total);
  if (!g_missing.empty()) {
    s += "\n  缺失:";
    for (const std::string& m : g_missing) s += " " + m;
  }
  if (!g_err.empty()) s += "\n  错误: " + g_err;
  return s;
}

void unloadApi() {
  if (g_handle != nullptr) {
    dlclose(g_handle);
    g_handle = nullptr;
  }
  g_api = nullptr;
  g_loaded = false;
  g_ok = false;
  g_attempted = false;
}

}  // namespace NeuralNetSNPE