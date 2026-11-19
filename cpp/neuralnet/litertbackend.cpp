#include "../neuralnet/litertbackend.h"

#ifdef USE_LITERT_BACKEND

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sched.h>
#include <dlfcn.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/logger.h"
#include "../neuralnet/desc.h"
#include "../neuralnet/modelversion.h"
#include "../neuralnet/nninputs.h"
#include "../neuralnet/nneval.h"
#include "../neuralnet/sidecardesc.h"

// Not part of the public C API, but exported by libLiteRt.so and needed to see why
// LiteRtCreateCompiledModel fails: the compiler's own diagnostics are logged at debug
// level, which is below the default threshold and otherwise lost.
#include "litert/c/internal/litert_logging.h"

namespace NeuralNetLiteRT {

namespace {

// Logger::write takes a std::string and appends the newline itself; there is no
// printf-style overload, so every message is formatted first.
void logLine(Logger* logger, const std::string& s) {
  if (logger != nullptr) logger->write(s);
}

// 把当前线程绑到本机频率最高的一档核心。
//
// NN 线程做的是纯计算（CPU 头）,被调度到小核或低频核上会直接慢 2 倍以上
// （实测 SM8550：全核 6.0ms/次 vs 绑大核 2.7ms/次）。降优先级的 nice 值在
// 普通 App 权限下改不了（需要 CAP_SYS_NICE），但 sched_setaffinity 对自己
// 线程是允许的，所以这里只做亲和性。失败就静默跳过，绝不因为绑核失败而不跑。
// 设 KATAGO_NO_PIN=1 可关闭，便于对照测试。
void pinCurrentThreadToBigCores(Logger* logger) {
  if (getenv("KATAGO_NO_PIN") != nullptr) return;
  const int kMaxCores = getenv("KATAGO_PIN_CORES") ? atoi(getenv("KATAGO_PIN_CORES")) : 4;
  const double kFrac = 0.85;

  long maxFreq = 0;
  long freq[CPU_SETSIZE];
  int n = 0;
  for (int i = 0; i < CPU_SETSIZE && n < CPU_SETSIZE; i++) {
    std::string path =
        "/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq";
    std::ifstream in(path);
    long v = 0;
    if (!(in >> v) || v <= 0) continue;
    freq[n++] = v;
    if (v > maxFreq) maxFreq = v;
  }
  if (maxFreq <= 0) return;

  cpu_set_t set;
  CPU_ZERO(&set);
  int chosen = 0;
  // 从高到低挑，保证只取最高的一档。
  const long threshold = (long)(maxFreq * kFrac);
  for (long want = maxFreq; want >= threshold && chosen < kMaxCores;) {
    long nextWant = 0;
    for (int i = 0; i < n; i++) {
      if (freq[i] <= want && freq[i] >= threshold && !CPU_ISSET(i, &set)) {
        CPU_SET(i, &set);
        if (freq[i] > nextWant) nextWant = freq[i];
        chosen++;
      }
    }
    if (nextWant == 0 || nextWant >= want) break;
    want = nextWant;
  }
  if (chosen <= 0) return;

  if (sched_setaffinity(0, sizeof(set), &set) == 0) {
    std::string cpus;
    for (int i = 0; i < CPU_SETSIZE; i++)
      if (CPU_ISSET(i, &set)) cpus += (cpus.empty() ? "" : ",") + std::to_string(i);
    logLine(logger, "LiteRT: NN thread pinned to CPU " + cpus + " (max_freq=" +
                        std::to_string(maxFreq) + " kHz)");
  }
}

std::string envOrEmpty(const char* name) {
  const char* v = getenv(name);
  return v != nullptr ? std::string(v) : std::string();
}

bool fileExists(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return (bool)f;
}

// Directory the running executable was loaded from. Used to find the vendor libraries when
// this engine is dropped into an app that launches it by path and controls the environment.
std::string selfExePath() {
  char buf[4096];
  const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) return std::string();
  return std::string(buf, (size_t)n);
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

// Logs the model's signature tensors with their real shapes. Gated by
// KATAGO_LITERT_DUMP because it is a diagnostic, not part of normal operation: a
// graph that fails to compile still has a readable signature, and that is often the
// only clue why. Writes to stderr rather than through Logger, which is null in GTP
// mode and would swallow it.
void logModelIO(LiteRtModel model) {
  LiteRtParamIndex numSubgraphs = 0;
  if(LiteRtGetNumModelSubgraphs(model, &numSubgraphs) != kLiteRtStatusOk || numSubgraphs == 0) {
    fprintf(stderr, "LiteRT dump: model has no subgraph\n");
    return;
  }
  LiteRtParamIndex mainIdx = 0;
  const bool haveMain = (LiteRtGetMainModelSubgraphIndex(model, &mainIdx) == kLiteRtStatusOk);
  for(LiteRtParamIndex s = 0; s < numSubgraphs; s++) {
    LiteRtSubgraph sg = nullptr;
    if(LiteRtGetModelSubgraph(model, s, &sg) != kLiteRtStatusOk || sg == nullptr) continue;
    const char* sgName = nullptr;
    LiteRtGetSubgraphName(sg, &sgName);
    fprintf(stderr, "LiteRT dump: subgraph %u '%s'%s\n", (unsigned)s, sgName != nullptr ? sgName : "?",
            (haveMain && s == mainIdx) ? " (main)" : "");

    LiteRtParamIndex numOps = 0;
    if(LiteRtGetNumSubgraphOps(sg, &numOps) == kLiteRtStatusOk) {
      int hist[512];
      for(int k = 0; k < 512; k++) hist[k] = 0;
      for(LiteRtParamIndex k = 0; k < numOps; k++) {
        LiteRtOp op = nullptr;
        if(LiteRtGetSubgraphOp(sg, k, &op) != kLiteRtStatusOk || op == nullptr) continue;
        LiteRtOpCode code;
        if(LiteRtGetOpCode(op, &code) != kLiteRtStatusOk) continue;
        const int c = (int)code;
        if(c >= 0 && c < 512) hist[c]++;
      }
      fprintf(stderr, "LiteRT dump:   ops=%u :", (unsigned)numOps);
      for(int k = 0; k < 512; k++) {
        if(hist[k] > 0) fprintf(stderr, " %d x%d", k, hist[k]);
      }
      fprintf(stderr, "\n");
    }
    for(int pass = 0; pass < 2; pass++) {
      const bool isInput = (pass == 0);
      LiteRtParamIndex n = 0;
      LiteRtStatus st =
        isInput ? LiteRtGetNumSubgraphInputs(sg, &n) : LiteRtGetNumSubgraphOutputs(sg, &n);
      if(st != kLiteRtStatusOk) continue;
      for(LiteRtParamIndex i = 0; i < n; i++) {
        LiteRtTensor tensor = nullptr;
        LiteRtStatus tst =
          isInput ? LiteRtGetSubgraphInput(sg, i, &tensor) : LiteRtGetSubgraphOutput(sg, i, &tensor);
        if(tst != kLiteRtStatusOk || tensor == nullptr) {
          fprintf(stderr, "LiteRT dump:   %s %u (no tensor)\n", isInput ? "in " : "out", (unsigned)i);
          continue;
        }
        const char* nm = nullptr;
        LiteRtGetTensorName(tensor, &nm);
        std::string shape;
        LiteRtRankedTensorType rtt;
        rtt.element_type = kLiteRtElementTypeNone;
        if(LiteRtGetRankedTensorType(tensor, &rtt) == kLiteRtStatusOk) {
          shape = std::string(elementTypeName(rtt.element_type)) + "[";
          for(unsigned int d = 0; d < rtt.layout.rank; d++) {
            if(d) shape += ",";
            shape += std::to_string(rtt.layout.dimensions[d]);
          }
          shape += "]";
        }
        else shape = "(unranked)";
        fprintf(stderr, "LiteRT dump:   %s %u %s %s\n", isInput ? "in " : "out", (unsigned)i,
                nm != nullptr ? nm : "?", shape.c_str());
      }
    }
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
// ---- TFLite delegate 执行层 -------------------------------------------------
//
// libLiteRt.so 就是 TFLite 运行时，并导出了完整的 TFLite C API（207 个 TfLite*），
// 所以不需要引入 libtensorflowlite.so：直接用 libLiteRt.so 建 interpreter，
// 再挂 libQnnTFLiteDelegate.so 提供的 delegate。
//
// 全部通过 dlopen/dlsym 取符号：TFLite 的 C API 头在 litert SDK 里没有，
// 而签名是稳定的 ABI，自己声明即可，避免多引一份头文件依赖。
// TfLiteType 的枚举值和 LiteRtElementType 完全一致（Float32=1 / Int8=9 / UInt8=3），
// 见 litert_model_types.h 里的注释，所以可以直转。
struct TfQuantParams {
  float scale;
  int32_t zero_point;
};

struct TfApi {
  void* hLib = nullptr;
  void* hDel = nullptr;
  void* (*ModelCreateFromFile)(const char*) = nullptr;
  void* (*OptionsCreate)(void) = nullptr;
  void (*OptionsAddDelegate)(void*, void*) = nullptr;
  void (*OptionsSetNumThreads)(void*, int32_t) = nullptr;
  void* (*InterpCreate)(const void*, const void*) = nullptr;
  int32_t (*AllocateTensors)(void*) = nullptr;
  int32_t (*Invoke)(void*) = nullptr;
  int32_t (*GetInCount)(const void*) = nullptr;
  int32_t (*GetOutCount)(const void*) = nullptr;
  void* (*GetIn)(const void*, int32_t) = nullptr;
  void* (*GetOut)(const void*, int32_t) = nullptr;
  size_t (*TensorByteSize)(const void*) = nullptr;
  void* (*TensorData)(const void*) = nullptr;
  const char* (*TensorName)(const void*) = nullptr;
  int (*TensorType)(const void*) = nullptr;
  TfQuantParams (*QuantParams)(const void*) = nullptr;
  void* (*PluginCreateDelegate)(const char**, const char**, size_t) = nullptr;
};

template <typename T>
static bool tfSym(void* h, const char* name, T* out) {
  void* p = dlsym(h, name);
  if (p == nullptr) {
    fprintf(stderr, "LiteRT: TFLite 执行层缺少符号 %s\n", name);
    return false;
  }
  *out = reinterpret_cast<T>(p);
  return true;
}

// 建 TFLite interpreter + QNN delegate。失败返回 false，调用方回退到 dispatch 通路。
static bool initTfExec(ComputeContext* ctx, const std::string& graphPath,
                       const std::string& dispatchDir, Logger* logger) {
  auto* api = new TfApi();
  ctx->tfApi = api;

  // dlopen 优先用裸名：部署脚本会把它放进 LD_LIBRARY_PATH，这样 dispatch dir
  // 解析不准（比如引擎被单独拷到别的目录）时也能找到。再退回 dispatchDir。
  // 找库顺序：裸名（走 LD_LIBRARY_PATH）-> 调用方给的目录 -> LD_LIBRARY_PATH 里
  // 的每一段。之前只试前两个，而 dispatchDir 是「模型目录」不是「库目录」，
  // 于是原生 libtensorflowlite.so 一直找不到、静默回退到 libLiteRt.so，
  // 表现为各种 delegate application failure / interpreter 创建失败 / segfault。
  auto openLib = [](const char* name, const std::string& dir, int flags) -> void* {
    void* h = dlopen(name, flags);
    if (h != nullptr) return h;
    std::vector<std::string> cands;
    cands.push_back(dir + "/" + name);
    if (const char* lp = getenv("LD_LIBRARY_PATH")) {
      std::string s(lp);
      size_t pos = 0;
      while (pos <= s.size()) {
        const size_t colon = s.find(':', pos);
        const std::string part = s.substr(pos, colon == std::string::npos ? std::string::npos : colon - pos);
        if (!part.empty()) cands.push_back(part + "/" + name);
        if (colon == std::string::npos) break;
        pos = colon + 1;
      }
    }
    for (const std::string& c : cands) {
      h = dlopen(c.c_str(), flags);
      if (h != nullptr) {
        fprintf(stderr, "LiteRT: 已加载 %s\n", c.c_str());
        return h;
      }
    }
    fprintf(stderr, "LiteRT: dlopen %s 失败（试了 %zu 个路径）: %s\n", name, cands.size(), dlerror());
    return nullptr;
  };
  // 优先用原生的 libtensorflowlite.so（BadukAI / 阿Q 就是这么做的）。
  // 原因：QnnTFLiteDelegate 自己实现 TfLiteDelegate 接口，不 import 任何 TFLite
  // 符号（未定义 TfLite* 符号数 = 0），所以耦合点是 TfLiteDelegate 结构体 ABI
  // 而不是符号。LiteRT 2.3.2 内部的 TFLite 改过这个结构体布局，delegate 挂上
  // 去会 "delegate application failure"；原生 TFLite 2.12~2.16.1 实测都能
  // 191/191 全量委托、0.85ms/次。
  // 找不到 libtensorflowlite.so 时退回 libLiteRt.so（它内部也是 TFLite 运行时）。
  api->hLib = openLib("libtensorflowlite.so", dispatchDir, RTLD_NOW | RTLD_GLOBAL);
  if (api->hLib == nullptr) {
    api->hLib = openLib("libLiteRt.so", dispatchDir, RTLD_NOW | RTLD_GLOBAL);
  }
  if (api->hLib == nullptr) return false;
  bool ok = true;
  ok &= tfSym(api->hLib, "TfLiteModelCreateFromFile", &api->ModelCreateFromFile);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsCreate", &api->OptionsCreate);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsAddDelegate", &api->OptionsAddDelegate);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsSetNumThreads", &api->OptionsSetNumThreads);
  ok &= tfSym(api->hLib, "TfLiteInterpreterCreate", &api->InterpCreate);
  ok &= tfSym(api->hLib, "TfLiteInterpreterAllocateTensors", &api->AllocateTensors);
  ok &= tfSym(api->hLib, "TfLiteInterpreterInvoke", &api->Invoke);
  ok &= tfSym(api->hLib, "TfLiteInterpreterGetInputTensorCount", &api->GetInCount);
  ok &= tfSym(api->hLib, "TfLiteInterpreterGetOutputTensorCount", &api->GetOutCount);
  ok &= tfSym(api->hLib, "TfLiteInterpreterGetInputTensor", &api->GetIn);
  ok &= tfSym(api->hLib, "TfLiteInterpreterGetOutputTensor", &api->GetOut);
  ok &= tfSym(api->hLib, "TfLiteTensorByteSize", &api->TensorByteSize);
  ok &= tfSym(api->hLib, "TfLiteTensorData", &api->TensorData);
  ok &= tfSym(api->hLib, "TfLiteTensorName", &api->TensorName);
  ok &= tfSym(api->hLib, "TfLiteTensorType", &api->TensorType);
  ok &= tfSym(api->hLib, "TfLiteTensorQuantizationParams", &api->QuantParams);
  if (!ok) return false;

  // delegate 库：和 libLiteRt.so 放一起
  api->hDel = openLib("libQnnTFLiteDelegate.so", dispatchDir, RTLD_NOW | RTLD_LOCAL);
  if (api->hDel == nullptr) return false;
  if (!tfSym(api->hDel, "tflite_plugin_create_delegate", &api->PluginCreateDelegate)) return false;

  // 键名必须和 QnnTFLiteDelegate 内部一致；写错会走到 "requires valid backend"
  // 然后空指针崩溃（踩过）。perf mode: 1=burst 2=sustained_high 3=high_perf 8=balanced。
  // 实测 20b：2 -> 0.846ms/次，8 -> 1.859ms/次，所以默认 2。
  const char* perf = getenv("KATAGO_HTP_PERF");
  // skel 目录只在确实存在时才显式传；否则交给 ADSP_LIBRARY_PATH（部署脚本会设）。
  // skel 目录必须显式传给 delegate。只靠 ADSP_LIBRARY_PATH 不够 —— 实测不传
  // 就会 "delegate application failure"（探针传了所以能跑，引擎没传所以挂不上）。
  std::string skelDir;
  if (const char* e = getenv("KATAGO_SKEL_DIR")) {
    skelDir = e;
  } else {
    struct stat st;
    const std::string graphDir = dirOf(graphPath);
    const std::string cands[] = {
        graphDir + "/hexagon",
        dirOf(graphDir) + "/hexagon",
        dispatchDir + "/hexagon",
        dirOf(dispatchDir) + "/hexagon",
    };
    for (const std::string& c : cands) {
      if (stat(c.c_str(), &st) == 0) { skelDir = c; break; }
    }
  }
  if (!skelDir.empty()) {
    fprintf(stderr, "LiteRT: delegate skel dir = %s\n", skelDir.c_str());
  }
  std::vector<const char*> keys = {"backend_type", "htp_performance_mode", "log_level"};
  std::vector<const char*> vals = {"htp", perf != nullptr ? perf : "2", "0"};
  if (!skelDir.empty()) {
    keys.push_back("skel_library_dir");
    vals.push_back(skelDir.c_str());
  }
  // delegate 库里还有这些键（从 libQnnTFLiteDelegate.so 的字符串里挖出来的），
  // 默认不传，用环境变量逐个试。htp_use_conv_hmx 最可疑：HMX 是骁龙 NPU 里
  // 专门跑卷积的硬件单元，不走它等于用通用单元。
  static std::string optBuf[4];
  const struct { const char* env; const char* key; int slot; } extra[] = {
      {"KATAGO_HTP_HMX", "htp_use_conv_hmx", 0},
      {"KATAGO_HTP_OPT", "htp_optimization_strategy", 1},
      {"KATAGO_HTP_PREC", "htp_precision", 2},
      {"KATAGO_QNN_CACHE", "cache_dir", 3},
  };
  for (const auto& e : extra) {
    if (const char* v = getenv(e.env)) {
      optBuf[e.slot] = v;
      keys.push_back(e.key);
      vals.push_back(optBuf[e.slot].c_str());
      fprintf(stderr, "LiteRT: delegate %s=%s\n", e.key, v);
    }
  }
  ctx->tfDelegate = api->PluginCreateDelegate(keys.data(), vals.data(), keys.size());
  if (ctx->tfDelegate == nullptr) {
    fprintf(stderr, "LiteRT: QnnTFLiteDelegate 创建失败\n");
    return false;
  }

  ctx->tfModel = api->ModelCreateFromFile(graphPath.c_str());
  if (ctx->tfModel == nullptr) {
    fprintf(stderr, "LiteRT: TFLite 模型加载失败 %s\n", graphPath.c_str());
    return false;
  }
  void* opts = api->OptionsCreate();
  api->OptionsAddDelegate(opts, ctx->tfDelegate);
  // 线程数与探针一致（探针用 4 能跑通，这里原来写 1）。可用 KATAGO_TFLITE_THREADS 覆盖。
  int tfThreads = 4;
  if (const char* e = getenv("KATAGO_TFLITE_THREADS")) {
    const int v = atoi(e);
    if (v > 0) tfThreads = v;
  }
  api->OptionsSetNumThreads(opts, tfThreads);
  fprintf(stderr, "LiteRT: TFLite exec: model=%s threads=%d delegateKeys=%d\n",
          graphPath.c_str(), tfThreads, (int)keys.size());
  for (size_t i = 0; i < keys.size(); i++) {
    fprintf(stderr, "LiteRT:   %s=%s\n", keys[i], vals[i]);
  }
  ctx->tfInterp = api->InterpCreate(ctx->tfModel, opts);
  if (ctx->tfInterp == nullptr) {
    fprintf(stderr, "LiteRT: TFLite interpreter 创建失败 (in=%d out=%d)\n",
            api->GetInCount(ctx->tfModel), api->GetOutCount(ctx->tfModel));
    return false;
  }
  if (api->AllocateTensors(ctx->tfInterp) != 0) {
    fprintf(stderr, "LiteRT: TFLite AllocateTensors 失败\n");
    return false;
  }
  logLine(logger, "LiteRT: 执行层 = TFLite interpreter + QnnTFLiteDelegate"
                      "（KATAGO_EXEC=litert 可回退到 dispatch）");
  return true;
}

void createSlot(ComputeContext* ctx, int index, bool isInput, LiteRtTensor tensor, BufferSlot& slot) {
  // TFLite 执行层：缓冲就是 interpreter 自己的张量内存，直接拿，不需要 managed buffer。
  if (ctx->useTfExec) {
    auto* api = reinterpret_cast<TfApi*>(ctx->tfApi);
    void* t = isInput ? api->GetIn(ctx->tfInterp, index) : api->GetOut(ctx->tfInterp, index);
    if (t == nullptr) throw std::runtime_error("LiteRT: TFLite 张量取不到");
    slot.elementType = (LiteRtElementType)api->TensorType(t);
    slot.size = api->TensorByteSize(t);
    slot.host = api->TensorData(t);
    const char* nm = api->TensorName(t);
    if (nm != nullptr) slot.name = nm;
    const TfQuantParams q = api->QuantParams(t);
    slot.scale = q.scale;
    slot.zeroPoint = q.zero_point;
    slot.perTensorQuantized = (q.scale != 1.0f || q.zero_point != 0);
    slot.buffer = nullptr;
    slot.locked = false;
    if (slot.host == nullptr) throw std::runtime_error("LiteRT: TFLite 张量没有可写内存");
    return;
  }
  LiteRtRankedTensorType rtt;
  rtt.element_type = kLiteRtElementTypeNone;
  require(LiteRtGetRankedTensorType(tensor, &rtt), "LiteRtGetRankedTensorType");
  slot.elementType = rtt.element_type;
  {
    const char* nm = nullptr;
    if (LiteRtGetTensorName(tensor, &nm) == kLiteRtStatusOk && nm != nullptr) {
      slot.name = nm;
    }
  }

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

  {
    const LiteRtStatus st =
        LiteRtCreateManagedTensorBuffer(ctx->env, chosen, &rtt, bytes, &slot.buffer);
    if (st != kLiteRtStatusOk) {
      // 失败原因全打出来：是哪个张量、什么类型、算出多大——否则只有一句
      // "RuntimeFailure" 完全无从下手。
      std::string shape;
      for (size_t d = 0; d < rtt.layout.rank; d++) {
        shape += (d ? "x" : "") + std::to_string(rtt.layout.dimensions[d]);
      }
      char msg[512];
      snprintf(msg, sizeof(msg),
               "LiteRtCreateManagedTensorBuffer failed: %s %s '%s' type=%d shape=%s "
               "numElements=%zu elementSize=%zu reqSize=%zu bytes=%zu bufType=%d status=%d",
               isInput ? "input" : "output", std::to_string(index).c_str(),
               slot.name.c_str(), (int)rtt.element_type, shape.c_str(), tensorSize, esize,
               reqSize, bytes, (int)chosen, (int)st);
      throw std::runtime_error(std::string("LiteRT: ") + msg);
    }
  }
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

  // Identify each output by its element count rather than by position. Converters do not
  // agree on order: one export emits (pass, policy, value, score, ownership), another emits
  // (policy, pass, value, score, ownership). Reading positionally picks the pass tensor as
  // the policy, which is a single float, so the policy comes out almost all zeros and the
  // engine plays legal but meaningless moves.
  int iPol = -1, iPass = -1, iValue = -1, iScore = -1, iOwn = -1;
  for (size_t i = 0; i < h->outputTensors.size(); i++) {
    const size_t n = h->outputTensors[i].size();
    if (n == (size_t)area) {
      // Policy and ownership are both one value per point; exports list policy first.
      if (iPol < 0) iPol = (int)i;
      else if (iOwn < 0) iOwn = (int)i;
    } else if (n == 1) {
      if (iPass < 0) iPass = (int)i;
    } else if (n == 3) {
      if (iValue < 0) iValue = (int)i;
    } else if (n == 4 || n == 6) {
      if (iScore < 0) iScore = (int)i;
    }
  }

  // 找不到 policy 张量时绝不能静默返回全 0 —— policy 全零会让引擎下出合法但毫无意义的
  // 着法，而且日志里一个字都没有，只能靠对拍才查得出来。把实际拿到的输出尺寸全列出来。
  if (iPol < 0) {
    std::string sizes;
    for (size_t i = 0; i < h->outputTensors.size(); i++) {
      if (i) sizes += ",";
      sizes += std::to_string(h->outputTensors[i].size());
    }
    fprintf(stderr,
            "LiteRT: ERROR: no policy tensor among %zu output(s) (sizes: %s) for a %dx%d "
            "board (expect %d elements). This is not a recognised KataGo export - policy "
            "would be all zeros and moves would be meaningless.\n",
            h->outputTensors.size(), sizes.c_str(), h->nnXLen, h->nnYLen, area);
  }

  const std::vector<float> empty;
  const std::vector<float>& pol = iPol >= 0 ? h->outputTensors[iPol] : empty;
  const size_t polCount = pol.size();

  auto copyInto = [&](int offset, int tensorIdx, size_t maxCount) {
    if (tensorIdx < 0 || (size_t)tensorIdx >= h->outputTensors.size()) return;
    const std::vector<float>& src = h->outputTensors[tensorIdx];
    const size_t n = src.size() < maxCount ? src.size() : maxCount;
    std::copy(src.begin(), src.begin() + n, h->raw.begin() + offset);
  };

  if (!h->pytorchLayout) {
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
    const float pass = (iPass >= 0 && !h->outputTensors[iPass].empty()) ? h->outputTensors[iPass][0] : 0.0f;
    h->raw[kPolicyOffset + area] = pass;
    h->raw[kOptimisticPolicyOffset + area] = pass;
    copyInto(kValueOffset, iValue, 3);
    copyInto(kScoreOffset, iScore, 6);
    copyInto(kOwnershipOffset, iOwn, (size_t)area);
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
  // The graph is compiled for batch 1 and the accelerator takes one row at a time, so
  // asking for more only makes the engine pad. CpuLocal keeps the batch at 1 regardless
  // of concurrency and gets parallelism from server threads instead, which is how this
  // backend scales.
  return NeuralNet::BatchPolicy::CpuLocal;
}

int getNumEffectiveDevices(ConfigParser& cfg, const std::vector<int>& gpuIdxByServerThread) {
  (void)cfg;
  (void)gpuIdxByServerThread;
  return 1;
}

LoadedModel* loadModelFile(const std::string& file, const std::string& expectedSha256) {
  auto model = std::make_unique<LoadedModel>();

  // The full parser is tried first and kept as the normal path: complete descriptors
  // keep upstream's exact behaviour, including its own validation.
  bool parsed = false;
  std::string fullErr;
  try {
    ModelDesc::loadFromFileMaybeGZipped(file, model->desc, expectedSha256);
    parsed = true;
  }
  catch(const std::exception& e) {
    fullErr = e.what();
  }

  if(!parsed) {
    // Sidecar descriptors carry only the leading fields, and their version belongs to a
    // newer format than this engine implements, so the full parser rejects them. Recover
    // what is there; the graph supplies the rest in createComputeContext.
    SidecarDesc::Header hdr;
    std::string sidecarErr;
    if(!SidecarDesc::readHeader(file, hdr, sidecarErr)) {
      throw std::runtime_error(
        "Neural net: cannot parse descriptor " + file + ": " + fullErr +
        " | sidecar read failed: " + sidecarErr
      );
    }

    model->sidecarVersion = hdr.version;
    model->desc.name = hdr.name;
    // Head layout is gated on modelVersion, and every sidecar we handle is a modern
    // graph. Report the newest version this engine implements; the file's own number
    // would read as "newer than supported" everywhere else in the engine.
    model->desc.modelVersion = NNModelVersion::defaultModelVersion;
    model->desc.numInputChannels = hdr.numInputChannels;
    model->desc.numInputGlobalChannels = hdr.numInputGlobalChannels;
    model->desc.metaEncoderVersion = 0;
    model->desc.numInputMetaChannels = NNModelVersion::getNumInputMetaChannels(0);
    model->desc.numValueChannels = 3;
    model->desc.numScoreValueChannels = 6;
    model->desc.numOwnershipChannels = 1;
    // Refined from the graph's real policy tensor in createComputeContext.
    model->desc.numPolicyChannels = 1;
    // The sidecar has no room for the post-processing multipliers, so the built-in
    // defaults apply, exactly as they do for descriptors older than version 13.
    model->desc.postProcessParams = ModelPostProcessParams();
    // There is no layer structure to walk; the summary getters read these instead.
    model->desc.archSummary.present = true;

    model->loadNote =
      "descriptor recovered from the sidecar header, which declares version " +
      std::to_string(hdr.version) + "; the full parse reported: " + fullErr;
  }

  model->descriptorPath = file;
  model->graphPath = siblingTflite(file);

  if(!fileExists(model->graphPath)) {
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

  // KATAGO_LITERT_VERBOSE=1 raises LiteRT's log threshold. Without it the compiler's
  // diagnostics for a failed LiteRtCreateCompiledModel are logged below the default
  // level and never reach logcat, so the failure has no visible cause.
  if(getenv("KATAGO_LITERT_VERBOSE") != nullptr) {
    // A real logger is required: passing nullptr to LiteRtSetMinLoggerSeverity is
    // rejected, and the default threshold then hides the compiler's diagnostics.
    LiteRtLogger lg = nullptr;
    if(LiteRtCreateLogger(&lg) == kLiteRtStatusOk && lg != nullptr) {
      LiteRtSetMinLoggerSeverity(lg, kLiteRtLogSeverityVerbose);
      LiteRtSetDefaultLogger(lg);
    }
  }

  // Where libLiteRt dlopen's the vendor libraries from. Default to the model's own
  // directory: on device the model, the dispatch library and the QNN runtime are
  // normally pushed together.
  //
  // Two separate directories, not one: the dispatch library runs the graph, the
  // compiler plugin turns a graph into an accelerator-executable one. The plugin is
  // only shipped in the _jit NPU runtime archive; without it LiteRtCreateCompiledModel
  // fails for every graph, including trivial ones, and QNN is never reached.
  // Where the vendor libraries live. The order matters when this engine is dropped into an
  // app that launches it by path: the env var wins, then a litert/ subdirectory beside the
  // executable (self-contained bundle, no environment needed), then the executable's own
  // directory, then the model's directory.
  auto hasFile = [](const std::string& dir, const char* name) {
    struct stat st;
    return !dir.empty() && stat((dir + "/" + name).c_str(), &st) == 0;
  };
  const std::string exeDir = dirOf(selfExePath());
  const std::string modelDir = dirOf(loadedModel->graphPath);
  std::string dispatchDir = envOrEmpty("LITERT_DISPATCH_LIB_DIR");
  if (dispatchDir.empty() && hasFile(exeDir + "/litert", "libLiteRtDispatch_Qualcomm.so"))
    dispatchDir = exeDir + "/litert";
  if (dispatchDir.empty() && hasFile(exeDir, "libLiteRtDispatch_Qualcomm.so")) dispatchDir = exeDir;
  if (dispatchDir.empty() && hasFile(modelDir, "libLiteRtDispatch_Qualcomm.so")) dispatchDir = modelDir;
  if (dispatchDir.empty()) dispatchDir = modelDir;

  std::string pluginDir = envOrEmpty("LITERT_COMPILER_PLUGIN_LIB_DIR");
  if (pluginDir.empty()) pluginDir = dispatchDir;

  LiteRtEnvOption opts[2];
  opts[0].tag = kLiteRtEnvOptionTagCompilerPluginLibraryDir;
  opts[0].value.type = kLiteRtAnyTypeString;
  opts[0].value.str_value = pluginDir.c_str();
  opts[1].tag = kLiteRtEnvOptionTagDispatchLibraryDir;
  opts[1].value.type = kLiteRtAnyTypeString;
  opts[1].value.str_value = dispatchDir.c_str();

  require(LiteRtCreateEnvironment(2, opts, &ctx->env), "LiteRtCreateEnvironment");

  require(LiteRtCreateModelFromFile(ctx->env, loadedModel->graphPath.c_str(), &ctx->model),
          "LiteRtCreateModelFromFile");

  if(getenv("KATAGO_LITERT_DUMP") != nullptr) logModelIO(ctx->model);

  require(LiteRtCreateOptions(&ctx->options), "LiteRtCreateOptions");
  // NPU only. CPU is the fallback, and it is reachable without going through
  // this backend at all (hybrid dispatches to Eigen for that).
  //
  // KATAGO_LITERT_FORCE_CPU compiles with the default accelerator set instead, which
  // separates "the NPU path cannot compile this graph" from "the graph cannot compile".
  if(getenv("KATAGO_LITERT_FORCE_CPU") != nullptr) {
    // Diagnostic: compile for the CPU so a failure here means the graph itself is the
    // problem, not the NPU path.
    require(LiteRtSetOptionsHardwareAccelerators(ctx->options, kLiteRtHwAcceleratorCpu),
            "LiteRtSetOptionsHardwareAccelerators(Cpu)");
  }
  else {
    require(LiteRtSetOptionsHardwareAccelerators(ctx->options, kLiteRtHwAcceleratorNpu),
            "LiteRtSetOptionsHardwareAccelerators(Npu)");
  }

  // 执行层二选一。必须在任何 LiteRT 编译动作之前决定，否则默认路径会被
  // dispatch 带崩：
  //   - TFLite delegate（默认）：只需要 model，完全不碰 dispatch，因此不会触发
  //     dispatch/plugin 在不同 Android 上的加载/ABI 失败
  //     （2.2.0 的 libLiteRtCompilerPlugin_Qualcomm.so 引用新版 Android 已移除的
  //      android::base::MappedFile::Create；2.3.2 修了这个，但 dispatch 初始化
  //      在 SM8550 上仍会在 QNN 后端初始化阶段挂掉）；
  //   - LiteRT dispatch（KATAGO_EXEC=litert 或 TFLite 初始化失败时才走）。
  const char* execEnv = getenv("KATAGO_EXEC");
  const bool wantTf = (execEnv == nullptr) || (std::string(execEnv) != "litert");
  if (wantTf) {
    ctx->useTfExec = initTfExec(ctx.get(), loadedModel->graphPath, dispatchDir, logger);
  }
  logLine(logger, "LiteRT: dispatch dir " + dispatchDir);

  if (!ctx->useTfExec) {
    require(LiteRtCreateCompiledModel(ctx->env, ctx->model, ctx->options, &ctx->compiled),
            "LiteRtCreateCompiledModel");
  } else {
    logLine(logger, "LiteRT: 跳过 compiled model（走 TFLite delegate）");
  }

  bool fully = false;
  if (!ctx->useTfExec && LiteRtCompiledModelIsFullyAccelerated(ctx->compiled, &fully) == kLiteRtStatusOk) {
    // stderr rather than Logger: logger is null in GTP mode, and this is the one line that
    // says whether the graph is on the accelerator or partly on the CPU.
    fprintf(stderr, "LiteRT: compiled %s, fully accelerated: %s\n", loadedModel->graphPath.c_str(),
            fully ? "yes" : "no");
    if (!fully) {
      fprintf(stderr,
              "LiteRT: warning: the graph is only partly on the NPU; some ops fell back to the CPU. "
              "Check that libLiteRtDispatch_Qualcomm.so matches this SoC's Hexagon version.\n");
    }
  }
  ctx->acceleratorName = "NPU";
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;

  // 执行层已在前面决定（必须早于 LiteRtCreateCompiledModel，见那里的注释）。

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
  ctx->pytorchLayout = !ctx->outputNames.empty() && ctx->outputNames[0].rfind("output_", 0) == 0;

  // The policy channel count comes off the graph, not the descriptor: a sidecar
  // descriptor has no room for it, and packRaw needs it to split the policy tensor into
  // policy and optimistic policy. Output 0 is the policy tensor in both conventions, and
  // its element count is channels * (area + 1).
  {
    const int plane = nnXLen * nnYLen + 1;
    LiteRtTensor tensor = nullptr;
    bool haveShape = false;
    if(plane > 0 && LiteRtGetSignatureOutputTensorByIndex(signature, 0, &tensor) == kLiteRtStatusOk &&
       tensor != nullptr) {
      LiteRtRankedTensorType rtt;
      rtt.element_type = kLiteRtElementTypeNone;
      if(LiteRtGetRankedTensorType(tensor, &rtt) == kLiteRtStatusOk && rtt.layout.rank > 0) {
        int64_t count = 1;
        haveShape = true;
        for(unsigned int d = 0; d < rtt.layout.rank; d++) {
          if(rtt.layout.dimensions[d] <= 0) { haveShape = false; break; }
          count *= (int64_t)rtt.layout.dimensions[d];
        }
        if(haveShape && count > 0 && (count % plane) == 0) {
          const int64_t channels = count / plane;
          if(channels >= 1 && channels <= 8) ctx->numPolicyChannels = (int)channels;
        }
        else {
          haveShape = false;
        }
      }
    }
    if(!haveShape && logger != nullptr) {
      logLine(logger,
              "LiteRT: could not read a static shape for the policy output; assuming 1 policy channel");
    }
  }

  if(logger != nullptr) {
    std::string inNames, outNames;
    for(size_t i = 0; i < ctx->inputNames.size(); i++) {
      if(i) inNames += ", ";
      inNames += ctx->inputNames[i];
    }
    for(size_t i = 0; i < ctx->outputNames.size(); i++) {
      if(i) outNames += ", ";
      outNames += ctx->outputNames[i];
    }
    logLine(logger, "LiteRT: " + std::string(ctx->pytorchLayout ? "pytorch" : "onnx") + " layout, inputs [" +
                      inNames + "], outputs [" + outNames + "]");
    logLine(logger, "LiteRT: policy channels " + std::to_string(ctx->numPolicyChannels));
    if(!loadedModel->loadNote.empty()) logLine(logger, "LiteRT: " + loadedModel->loadNote);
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

  // createComputeHandle 由每个 NN server thread 各调用一次，正好在这里绑核。
  pinCurrentThreadToBigCores(logger);

  auto h = std::make_unique<ComputeHandle>();
  h->context = context;
  // ModelDesc does not carry the board size; it is a per-call parameter of
  // createComputeContext, so the context is where it lives.
  h->nnXLen = context->nnXLen;
  h->nnYLen = context->nnYLen;
  h->numSpatialFeatures = loadedModel->desc.numInputChannels;
  h->numGlobalFeatures = loadedModel->desc.numInputGlobalChannels;

  // 拆分式导出：主干在 .tflite、头在同一个 .bin.gz 里。解析成功就记下，
  // getOutput 看到图只有 1 个输出时会走 CPU 补算头的分支。
  // 完整 5 头图解析会失败（文件里没有 policyhead/valuehead 段），hasHead 保持 false。
  {
    std::string headErr;
    if (kago::loadNNHeadWeights(loadedModel->descriptorPath, &h->headWeights, &headErr)) {
      h->hasHead = true;
      fprintf(stderr, "LiteRT: split model detected, head weights loaded: %s\n",
              kago::describeNNHead(h->headWeights).c_str());
    }
    else {
      fprintf(stderr, "LiteRT: no CPU head available (%s): %s\n",
              loadedModel->descriptorPath.c_str(), headErr.c_str());
    }
  }
  h->useNHWC = inputsUseNHWC;
  h->pytorchLayout = context->pytorchLayout;
  // From the graph's real policy tensor, resolved at context creation. The sidecar
  // descriptor does not carry a channel count, and packRaw depends on this one.
  h->numPolicyChannels = context->numPolicyChannels;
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

  // ---- KataGo 图契约 ----
  // 图的每个输入都由 (rowSpatialBuf, rowGlobalBuf) 唯一确定，角色由 KataGo 的图定义，
  // 不按模型特判——20b / 40b 走同一张图，只是宽度不同：
  //   spatial   = rowSpatialBuf            numInputChannels x nnY x nnX
  //   global    = rowGlobalBuf             numInputGlobalChannels
  //   gEmbed    = rowGlobalBuf . ginputw   cTrunk（导出把 initialMatMul 切成了外部输入）
  //   maskSqrt  = sqrt(sum(mask))          mask = spatial 第 0 通道
  //   invMask   = 1 / sum(mask)
  // 认不出角色的输入说明这不是我们认识的 KataGo 导出：直接拒绝加载。
  // 绝不静默清零——清零正是 mask 标量那个 bug 的成因，图在除零、主干整个算错，
  // 而日志一片安静，只能靠对拍才查得出来。
  {
    const size_t spatialCount = (size_t)h->nnXLen * (size_t)h->nnYLen * (size_t)h->numSpatialFeatures;
    std::vector<size_t> scalars;
    std::vector<size_t> unknown;

    for (size_t i = 0; i < h->inputs.size(); i++) {
      const size_t esize = elementSize(h->inputs[i].elementType);
      const size_t count = esize > 0 ? h->inputs[i].size / esize : 0;
      if (spatialCount > 0 && count == spatialCount) {
        if (h->spatialInputIdx >= 0) unknown.push_back(i);
        else h->spatialInputIdx = (int)i;
      } else if (h->numGlobalFeatures > 0 && count == (size_t)h->numGlobalFeatures) {
        if (h->globalInputIdx >= 0) unknown.push_back(i);
        else h->globalInputIdx = (int)i;
      } else if (count == 1) {
        scalars.push_back(i);
      } else if ((size_t)h->nnXLen * (size_t)h->nnYLen == count) {
        // InputMask。官方 dumponnx 导出把它单列成输入，值等于 spatial 第 0 通道
        // （eigenbackend: *mask = input->chip(0,0)）。40b 上被 101 个节点消费，不是废弃输入。
        if (h->maskInputIdx >= 0) unknown.push_back(i);
        else h->maskInputIdx = (int)i;
      } else if (h->hasHead && count == (size_t)h->headWeights.cTrunk) {
        if (h->gEmbedInputIdx >= 0) unknown.push_back(i);
        else h->gEmbedInputIdx = (int)i;
      } else {
        unknown.push_back(i);
      }
    }

    // 两个 mask 标量的 shape 都是 [1]，形状分不开。用量化 scale：sqrt(sum) 量级 ~19、
    // 1/sum 量级 ~0.003，量化器标定出的 scale 差几个数量级，直接可比（scale 大 = 值大）。
    // float32 图没有 scale，退回契约里的节点名——那是 KataGo 自己的 TF 节点名，
    // 同一导出管线产出的所有模型一致。
    if (scalars.size() == 2) {
      size_t a = scalars[0], b = scalars[1];
      bool resolved = false;
      if (h->inputs[a].perTensorQuantized && h->inputs[b].perTensorQuantized &&
          h->inputs[a].scale > 0.0f && h->inputs[b].scale > 0.0f) {
        if (h->inputs[a].scale < h->inputs[b].scale) std::swap(a, b);
        h->maskSqrtInputIdx = (int)a;
        h->invMaskInputIdx = (int)b;
        resolved = true;
      } else {
        const std::string& na = h->inputs[a].name;
        const std::string& nb = h->inputs[b].name;
        const bool aSqrt = na.find("sqrt") != std::string::npos;
        const bool bSqrt = nb.find("sqrt") != std::string::npos;
        const bool aInv = na.find("inv_mask") != std::string::npos;
        const bool bInv = nb.find("inv_mask") != std::string::npos;
        if (aSqrt && bInv) { h->maskSqrtInputIdx = (int)a; h->invMaskInputIdx = (int)b; resolved = true; }
        else if (bSqrt && aInv) { h->maskSqrtInputIdx = (int)b; h->invMaskInputIdx = (int)a; resolved = true; }
      }
      if (!resolved) {
        throw std::runtime_error(
            "LiteRT: the two 1-element inputs are not identifiable as (sqrt(sum mask), "
            "1/sum mask) by quantization scale or by name. names: '" +
            h->inputs[a].name + "', '" + h->inputs[b].name +
            "' -- not a KataGo export this engine understands.");
      }
    } else if (scalars.size() == 1) {
      const std::string& n = h->inputs[scalars[0]].name;
      if (n.find("sqrt") != std::string::npos) h->maskSqrtInputIdx = (int)scalars[0];
      else if (n.find("inv_mask") != std::string::npos) h->invMaskInputIdx = (int)scalars[0];
      else throw std::runtime_error(
          "LiteRT: single 1-element input '" + n +
          "' is not a known KataGo graph input -- refusing to guess and zero it.");
    } else if (scalars.size() > 2) {
      throw std::runtime_error(
          "LiteRT: " + std::to_string(scalars.size()) +
          " one-element inputs; KataGo's graph declares at most 2 (sqrt(sum mask), "
          "1/sum mask). Refusing to guess.");
    }

    if (!unknown.empty()) {
      std::string msg = "LiteRT: graph input(s) not covered by the KataGo contract:";
      for (size_t i : unknown) {
        const size_t esize = elementSize(h->inputs[i].elementType);
        msg += " #" + std::to_string(i) + " name='" + h->inputs[i].name + "' elems=" +
               std::to_string(esize ? h->inputs[i].size / esize : 0);
      }
      msg += " -- not a KataGo export this engine understands.";
      throw std::runtime_error(msg);
    }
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
    line += "], spatialInput=" + std::to_string(h->spatialInputIdx) +
           " globalInput=" + std::to_string(h->globalInputIdx) +
           " gEmbedInput=" + std::to_string(h->gEmbedInputIdx) + ", " +
           std::to_string(h->outputs.size()) + " outputs";
    for (size_t i = 0; i < h->inputs.size(); i++) {
      const size_t es = elementSize(h->inputs[i].elementType);
      const size_t cnt = es ? h->inputs[i].size / es : 0;
      const char* role = "UNASSIGNED";
      if ((int)i == h->spatialInputIdx) role = "spatial";
      else if ((int)i == h->globalInputIdx) role = "global";
      else if ((int)i == h->maskInputIdx) role = "mask";
      else if ((int)i == h->gEmbedInputIdx) role = "gEmbed";
      else if ((int)i == h->maskSqrtInputIdx) role = "maskSqrt";
      else if ((int)i == h->invMaskInputIdx) role = "invMask";
      line += " [in" + std::to_string(i) + " elems=" + std::to_string(cnt) + " " + role +
              (h->inputs[i].host != nullptr ? "" : " NO-HOST") + "]";
    }
    logLine(logger, line);
    fprintf(stderr, "LiteRT: %s\n", line.c_str());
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
  // LiteRT's Qualcomm dispatch registers a handle's tensor buffers with the QNN context on
  // every run. Two handles registering concurrently makes QNN reject the second as a
  // duplicate memory handle, so runs are serialized.
  static std::mutex runMutex;
  std::lock_guard<std::mutex> runLock(runMutex);

  // 分段计时：一次推理的耗时要拆开看，否则只知道"慢"不知道慢在哪。
  // runMutex 已经把并发挡在外面，所以这些 static 累加器不需要原子操作。
  // 每 64 次打一行汇总，避免日志淹没真正的搜索输出。
  using clk = std::chrono::steady_clock;
  static long long accInput = 0, accInvoke = 0, accRead = 0, accHead = 0;
  static long long nCalls = 0;
  const auto tRowBegin = clk::now();
  auto tMark = tRowBegin;

  (void)buffers;
  if (numBatchEltsFilled < 1) throw std::runtime_error("LiteRT: getOutput called with an empty batch");
  if (h->spatialInputIdx < 0) throw std::runtime_error("LiteRT: graph has no input shaped like the board");
  if (h->outputs.empty()) throw std::runtime_error("LiteRT: graph has no outputs");
  if ((int)outputs.size() < numBatchEltsFilled) {
    throw std::runtime_error("LiteRT: " + std::to_string(numBatchEltsFilled) +
                             " rows requested but only " + std::to_string(outputs.size()) +
                             " output slots available");
  }

  std::vector<LiteRtTensorBuffer> inBufs;
  inBufs.reserve(h->inputs.size());
  for(size_t i = 0; i < h->inputs.size(); i++) inBufs.push_back(h->inputs[i].buffer);

  std::vector<LiteRtTensorBuffer> outBufs;
  outBufs.reserve(h->outputs.size());
  for(size_t i = 0; i < h->outputs.size(); i++) outBufs.push_back(h->outputs[i].buffer);

  const int area = h->nnXLen * h->nnYLen;

  // The graph is compiled for batch 1, so a multi-row request is served one row at a
  // time. CpuLocal pins nnMaxBatchSize to 2, which is what makes this reachable.
  for (int row = 0; row < numBatchEltsFilled; row++) {
    NNResultBuf* in = inputBufs[row];

    // Stage 1: apply the requested symmetry to the input features. Done here rather
    // than by the accelerator so the graph stays small and identical for all eight
    // symmetries.
    std::vector<float> spatial((size_t)area * h->numSpatialFeatures);
    SymmetryHelpers::copyInputsWithSymmetry(in->rowSpatialBuf.data(), spatial.data(), 1, h->nnYLen,
                                            h->nnXLen, h->numSpatialFeatures, h->useNHWC, in->symmetry);
    // 调试：把实际喂给图的空间输入（已按 symmetry 变换）落盘，供 PC 端用同一个输入复现，
    // 否则本地 TFLite 解释器算出来的中间张量没法和设备上的对拍。
    if (const char* inDump = getenv("KATAGO_INPUT_DUMP")) {
      if (FILE* fp = fopen(inDump, "wb")) {
        int hdr[3] = {in->symmetry, (int)h->numSpatialFeatures, (int)h->numGlobalFeatures};
        fwrite(hdr, sizeof(int), 3, fp);
        fwrite(spatial.data(), sizeof(float), spatial.size(), fp);
        if (h->numGlobalFeatures > 0 && in->rowGlobalBuf.size() >= (size_t)h->numGlobalFeatures) {
          std::vector<float> g((size_t)h->numGlobalFeatures);
          SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), g.data(), 1, 1, 1,
                                                  h->numGlobalFeatures, false, in->symmetry);
          fwrite(g.data(), sizeof(float), g.size(), fp);
        }
        fclose(fp);
      }
    }

    // A tensor the accelerator owns has no host mapping; those are the dangling inputs an
    // export can leave behind, already bound by the runtime. Writing would throw.
    if (h->inputs[h->spatialInputIdx].host != nullptr) {
      writeFloats(h->inputs[h->spatialInputIdx], spatial.data(), spatial.size());
    }

    // InputMask = 已做对称变换的 spatial 第 0 通道，布局与 spatial 的 [y][x] 一致。
    // 必须和 spatial 同时写，否则图里 101 个消费点全在读未初始化的值。
    if (h->maskInputIdx >= 0 && h->inputs[h->maskInputIdx].host != nullptr) {
      const size_t areaM = (size_t)h->nnXLen * (size_t)h->nnYLen;
      const size_t nchM = (size_t)h->numSpatialFeatures;
      std::vector<float> maskBuf(areaM);
      if (h->useNHWC)
        for (size_t i = 0; i < areaM; i++) maskBuf[i] = spatial[i * nchM];
      else
        for (size_t i = 0; i < areaM; i++) maskBuf[i] = spatial[i];
      writeFloats(h->inputs[h->maskInputIdx], maskBuf.data(), maskBuf.size());
    }

    // Mask-normalisation scalars. The graph divides by them, so zeroing is not
    // harmless -- it corrupts the trunk. The mask is input channel 0
    // (eigenbackend.cpp: *mask = input->chip(0,0); computeMaskSum sums it).
    if (h->maskSqrtInputIdx >= 0 || h->invMaskInputIdx >= 0) {
      const size_t area = (size_t)h->nnXLen * (size_t)h->nnYLen;
      const size_t nch = (size_t)h->numSpatialFeatures;
      float maskSum = 0.0f;
      if (h->useNHWC) {
        for (size_t i = 0; i < area; i++) maskSum += spatial[i * nch];
      } else {
        for (size_t i = 0; i < area; i++) maskSum += spatial[i];
      }
      if (!(maskSum > 0.0f)) maskSum = (float)area;
      if (h->maskSqrtInputIdx >= 0 && h->inputs[h->maskSqrtInputIdx].host != nullptr) {
        const float v = std::sqrt(maskSum);
        writeFloats(h->inputs[h->maskSqrtInputIdx], &v, 1);
      }
      if (h->invMaskInputIdx >= 0 && h->inputs[h->invMaskInputIdx].host != nullptr) {
        const float v = 1.0f / maskSum;
        writeFloats(h->inputs[h->invMaskInputIdx], &v, 1);
      }
    }

    const int nGlobal = h->numGlobalFeatures > 0 ? h->numGlobalFeatures
                                                : (h->hasHead ? h->headWeights.numGlobalFeatures : 0);
    // 全局通路：图把 initialMatMul 的输出切成了外部输入（cTrunk 个 float）。不写它，
    // 主干就少一整条通路（eigenbackend 里是 initialMatMul + addNCBiasInplace 到每个
    // 空间点）。这里即使 rowGlobalBuf 不够长也必须把输入清零，否则读到的是未初始化内存。
    if (h->gEmbedInputIdx >= 0 && h->hasHead) {
      const bool haveGlobal = nGlobal > 0 && in->rowGlobalBuf.size() >= (size_t)nGlobal;
      if (haveGlobal) {
        std::vector<float> global((size_t)nGlobal);
        SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1,
                                                nGlobal, false, in->symmetry);
        if (h->globalInputIdx >= 0 && h->inputs[h->globalInputIdx].host != nullptr) {
          writeFloats(h->inputs[h->globalInputIdx], global.data(), global.size());
        }
        std::vector<float> emb;
        std::string err;
        if (kago::computeGlobalEmbedding(h->headWeights, global.data(), nGlobal, &emb, &err)) {
          if (h->inputs[h->gEmbedInputIdx].host != nullptr) {
            writeFloats(h->inputs[h->gEmbedInputIdx], emb.data(), emb.size());
          }
          static int dbg = 0;
          if (dbg++ < 2) {
            fprintf(stderr, "LiteRT: global embedding nGlobal=%d emb[0..3]=%.4f %.4f %.4f %.4f\n",
                    nGlobal, emb.size() > 0 ? emb[0] : 0.0f, emb.size() > 1 ? emb[1] : 0.0f,
                    emb.size() > 2 ? emb[2] : 0.0f, emb.size() > 3 ? emb[3] : 0.0f);
          }
        } else {
          static int warn = 0;
          if (warn++ < 3) {
            fprintf(stderr, "LiteRT: global embedding failed: %s\n", err.c_str());
          }
          if (h->inputs[h->gEmbedInputIdx].host != nullptr) {
            memset(h->inputs[h->gEmbedInputIdx].host, 0, h->inputs[h->gEmbedInputIdx].size);
          }
        }
      } else {
        static int warn = 0;
        if (warn++ < 3) {
          fprintf(stderr, "LiteRT: no global features, zeroing embed input (nGlobal=%d rowGlobal=%zu)\n",
                  nGlobal, in->rowGlobalBuf.size());
        }
        if (h->inputs[h->gEmbedInputIdx].host != nullptr) {
          memset(h->inputs[h->gEmbedInputIdx].host, 0, h->inputs[h->gEmbedInputIdx].size);
        }
      }
    } else if (nGlobal > 0 && in->rowGlobalBuf.size() >= (size_t)nGlobal &&
               h->globalInputIdx >= 0 && h->inputs[h->globalInputIdx].host != nullptr) {
      std::vector<float> global((size_t)nGlobal);
      SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1,
                                              nGlobal, false, in->symmetry);
      writeFloats(h->inputs[h->globalInputIdx], global.data(), global.size());
    }

    // Stage 2: one inference call.
    const auto tStage2 = clk::now();
    accInput += std::chrono::duration_cast<std::chrono::microseconds>(tStage2 - tMark).count();
    tMark = tStage2;
    if (h->context->useTfExec) {
      // TFLite 执行层：输入已经直接写进 interpreter 的张量内存，这里只要 Invoke。
      // 省掉了 dispatch 通路每次调用的 QnnMem_register/deRegister。
      auto* api = reinterpret_cast<TfApi*>(h->context->tfApi);
      if (api->Invoke(h->context->tfInterp) != 0) {
        throw std::runtime_error("LiteRT: TfLiteInterpreterInvoke 失败");
      }
    } else {
      require(LiteRtRunCompiledModel(h->context->compiled, h->context->signatureIndex, inBufs.size(),
                                     inBufs.data(), outBufs.size(), outBufs.data()),
              "LiteRtRunCompiledModel");
    }
    const auto tStage3 = clk::now();
    accInvoke += std::chrono::duration_cast<std::chrono::microseconds>(tStage3 - tMark).count();
    tMark = tStage3;

    // Stage 3: read the outputs back as floats, one vector per graph output in graph
    // order. Keeping them separate rather than concatenating is what lets packRaw tell
    // the policy tensor from the value tensor.
    h->outputTensors.assign(h->outputs.size(), std::vector<float>());
    for(size_t i = 0; i < h->outputs.size(); i++) {
      const size_t esize = elementSize(h->outputs[i].elementType);
      if (esize == 0) continue;
      const size_t count = h->outputs[i].size / esize;
      h->outputTensors[i].assign(count, 0.0f);
      readFloats(h->outputs[i], h->outputTensors[i].data(), count);
    }
    accRead += std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tMark).count();
    tMark = clk::now();

    // One-shot structural dump of the raw graph outputs. A converted graph does not
    // advertise which channel is the policy and which is the value; printing per-channel
    // statistics for the first inference is what identifies the layout without guessing.
    if (getenv("KATAGO_LITERT_DUMP_OUTPUT") != nullptr && !h->dumpedOutputs) {
      h->dumpedOutputs = true;
      const int board = h->nnXLen * h->nnYLen;
      for (size_t t2 = 0; t2 < h->outputTensors.size(); t2++) {
        const std::vector<float>& v = h->outputTensors[t2];
        if (v.empty() || board <= 0) continue;
        const int ch = (int)(v.size() / (size_t)board);
        double gmn = 0.0, gmx = -1e30;
        for (size_t k = 0; k < v.size(); k++) { gmn = std::min(gmn, (double)v[k]); gmx = std::max(gmx, (double)v[k]); }
        fprintf(stderr, "LiteRT out dump: tensor %zu count=%zu  implies %d channel(s) x %d board, min=%.4f max=%.4f\n",
                t2, v.size(), ch, board, gmn, (double)gmx);
        // Per-channel means: a policy channel averages near a constant, a value channel
        // sits off zero, and a trunk feature map fills 256 unrelated channels.
        const int show = ch > 12 ? 12 : ch;
        for (int c = 0; c < show; c++) {
          double s = 0.0; float mn = 1e30f, mx = -1e30f;
          for (int p = 0; p < board; p++) { const float x = v[(size_t)c * board + p]; s += x; mn = std::min(mn, x); mx = std::max(mx, x); }
          fprintf(stderr, "  ch%-4d mean=%9.5f min=%9.5f max=%9.5f\n", c, (double)(s / board), (double)mn, (double)mx);
        }
      }
    }

    // Stage 4: postprocess. The raw buffer holds logits; no activation is applied here,
    // matching the Eigen backend, because the caller does softmax / tanh / sigmoid.
    //
    // 拆分式导出：图里只有主干，头在 .bin.gz 里。判据是"输出只有 1 个，且元素数正好等于
    // area*cTrunk"——用形状判断而不是文件名，避免依赖各家命名习惯。
    bool headComputed = false;
    if (h->hasHead && h->outputTensors.size() == 1) {
      const int area = h->nnXLen * h->nnYLen;
      const size_t want = (size_t)area * (size_t)h->headWeights.cTrunk;
      if (area > 0 && h->outputTensors[0].size() == want) {
        // 调试：把主干输出落盘，供 PC 上用 Python 复现头部计算、快速试不同解释。
        if (const char* dumpPath = getenv("KATAGO_HEAD_DUMP")) {
          if (FILE* fp = fopen(dumpPath, "wb")) {
            const int dmy = h->outputTensors[0].size();
            fwrite(&dmy, sizeof(int), 1, fp);
            fwrite(&h->nnXLen, sizeof(int), 1, fp);
            fwrite(&h->nnYLen, sizeof(int), 1, fp);
            fwrite(&h->headWeights.cTrunk, sizeof(int), 1, fp);
          fwrite(h->outputTensors[0].data(), sizeof(float), dmy, fp);
          fclose(fp);
          }
        }
        std::vector<float> mask((size_t)area, 1.0f);
        std::fill(h->raw.begin(), h->raw.end(), 0.0f);
        kago::computeNNHead(h->headWeights, h->nnXLen, h->nnYLen,
                            h->outputTensors[0].data(), mask.data(), (float)area,
                            h->raw.data() + kPolicyOffset,
                            h->raw.data() + kValueOffset,
                            h->raw.data() + kScoreOffset,
                            h->raw.data() + kOwnershipOffset);
        // 这个导出没有独立的 optimistic 头，镜像 policy 即可
        for (int i = 0; i < area + 1; i++) {
          h->raw[kOptimisticPolicyOffset + i] = h->raw[kPolicyOffset + i];
        }
        headComputed = true;
        if (!h->dumpedOutputs) {
          h->dumpedOutputs = true;
          fprintf(stderr, "LiteRT: split model, head computed on CPU (cTrunk=%d cP1=%d cV2=%d numScore=%d)\n",
                  h->headWeights.cTrunk, h->headWeights.cP1,
                  h->headWeights.cV2, h->headWeights.numScore);
        }
        accHead += std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tMark).count();
        nCalls++;
        if (nCalls >= 64) {
          const double k = 64.0 * 1000.0;
          fprintf(stderr,
                  "LiteRT-TIME per call (avg of 64): input=%.2fms invoke=%.2fms read=%.2fms head=%.2fms total=%.2fms\n",
                  accInput / k, accInvoke / k, accRead / k, accHead / k,
                  (accInput + accInvoke + accRead + accHead) / k);
          accInput = accInvoke = accRead = accHead = 0;
          nCalls = 0;
        }
      }
    }
    if (!headComputed) {
      packRaw(h);
    }

    const float* raw = h->raw.data();
    const float optimism = (float)in->policyOptimism;

    if ((int)h->policy.size() != area) h->policy.resize(area);
    for (int point = 0; point < area; point++) {
      h->policy[point] = raw[kPolicyOffset + point] +
                         (raw[kOptimisticPolicyOffset + point] - raw[kPolicyOffset + point]) * optimism;
    }

    NNOutput& out = *outputs[row];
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
      SymmetryHelpers::copyOutputsWithSymmetry(raw + kOwnershipOffset, out.whiteOwnerMap, 1, h->nnYLen,
                                               h->nnXLen, in->symmetry);
    }
  }
}

}  // namespace NeuralNetLiteRT

#endif  // USE_LITERT_BACKEND