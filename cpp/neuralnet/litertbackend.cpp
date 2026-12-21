#include "../neuralnet/litertbackend.h"

#ifdef USE_LITERT_BACKEND

#include <chrono>
#include <time.h>   // clock_gettime(CLOCK_THREAD_CPUTIME_ID)
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <atomic>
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

// 取值同 TfLiteType：float32=1 / uint8=3 / int8=9。只列本引擎实际会遇到的。
size_t elementSize(TfElementType t) {
  switch (t) {
    case kElemFloat32: return 4;
    case kElemUInt8:
    case kElemInt8:    return 1;
    default:           return 0;
  }
}

const char* elementTypeName(TfElementType t) {
  switch (t) {
    case kElemFloat32: return "float32";
    case kElemInt8:    return "int8";
    case kElemUInt8:   return "uint8";
    default:           return "other";
  }
}

// Logs the model's signature tensors with their real shapes. Gated by

float quantize(float x, float scale, int64_t zeroPoint, bool unsignedTensor) {
  if (scale <= 0.0f) return x;  // unquantized tensor
  // 用 float 而不是 long double：ARM64 上 long double 是 128 位四精度，
  // 每次除法慢一个量级。这里每次推理要转 7942+361+19 个元素，
  // 实测 0.39ms/次 —— 换成 float 后降到 0.04ms 左右。
  float q = x / scale + (float)zeroPoint;
  // uint8 张量的合法码值是 0..255，int8 是 -128..127。原来一律按 int8 夹，
  // 大于 127 的值被砍成 127 —— delegate 把 IO 改成 uint8 后就是系统性错值。
  const float lo = unsignedTensor ? 0.0f : -128.0f;
  const float hi = unsignedTensor ? 255.0f : 127.0f;
  if (q > hi) return hi;
  if (q < lo) return lo;
  return q;
}

// Writes n floats into a slot, converting to the tensor's element type when the
// graph is quantized. Writing floats into an int8 tensor would not error -- it
// would silently produce garbage and an engine that plays like it has no idea
// what it is doing, so the conversion is mandatory, not an optimisation.
void writeFloats(BufferSlot& slot, const float* src, size_t n) {
  if (slot.host == nullptr) throw std::runtime_error("LiteRT: cannot write to a non-host-addressable buffer");
  if (slot.elementType == kElemFloat32) {
    if (n > slot.size / sizeof(float)) throw std::runtime_error("LiteRT: input buffer too small");
    memcpy(slot.host, src, n * sizeof(float));
    return;
  }
  if (slot.elementType == kElemInt8 || slot.elementType == kElemUInt8) {
    if (n > slot.size) throw std::runtime_error("LiteRT: input buffer too small");
    const bool isUnsigned = slot.elementType == kElemUInt8;
    if (isUnsigned) {
      uint8_t* d = (uint8_t*)slot.host;
      for (size_t i = 0; i < n; i++) {
        const float q = quantize(src[i], slot.scale, slot.zeroPoint, true);
        d[i] = (uint8_t)(q + 0.5f);
      }
    } else {
      int8_t* d = (int8_t*)slot.host;
      for (size_t i = 0; i < n; i++) {
        const float q = quantize(src[i], slot.scale, slot.zeroPoint, false);
        d[i] = (int8_t)(q < 0.0f ? q - 0.5f : q + 0.5f);
      }
    }
    return;
  }
  throw std::runtime_error(std::string("LiteRT: unsupported input element type ") +
                           elementTypeName(slot.elementType));
}

void readFloats(const BufferSlot& slot, float* dst, size_t n) {
  if (slot.host == nullptr) throw std::runtime_error("LiteRT: cannot read from a non-host-addressable buffer");
  if (slot.elementType == kElemFloat32) {
    memcpy(dst, slot.host, n * sizeof(float));
    return;
  }
  if (slot.elementType == kElemInt8 || slot.elementType == kElemUInt8) {
    // 有符号与无符号必须分开读：把 uint8 当 int8 读，码值 >127 会变成负数，
    // 得到的特征图偶发整块错（手测表现为胜率瞬跳一下又恢复）。
    if (slot.elementType == kElemUInt8) {
      const uint8_t* s = (const uint8_t*)slot.host;
      for (size_t i = 0; i < n; i++) {
        if (!slot.perTensorQuantized) dst[i] = (float)s[i];
        else dst[i] = ((float)s[i] - (float)slot.zeroPoint) * slot.scale;
      }
    } else {
      const int8_t* s = (const int8_t*)slot.host;
      for (size_t i = 0; i < n; i++) {
        if (!slot.perTensorQuantized) dst[i] = (float)s[i];
        else dst[i] = ((float)s[i] - (float)slot.zeroPoint) * slot.scale;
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
  int32_t (*TensorNumDims)(const void*) = nullptr;
  int32_t (*TensorDim)(const void*, int32_t) = nullptr;
  TfQuantParams (*QuantParams)(const void*) = nullptr;
  void* (*PluginCreateDelegate)(const char**, const char**, size_t) = nullptr;
  // TfLiteInterpreterOptionsSetUseNNAPI(bool)：启用 TFLite 内置的
  // StatefulNnApiDelegate（NnApi/Hexagon 路径），对应原版引擎
  // （libkatago.so 0x118407 创建 StatefulNnApiDelegate，从未使用
  // QnnTFLiteDelegate）。
  void (*OptionsSetUseNNAPI)(void*, bool) = nullptr;
  // TfLiteInterpreterOptionsSetUseXNNPACK(bool)：TFLite 默认开 XNNPack，
  // 它会把 conv/fc 切成自己的分区。int8 + per-channel 权重在这条路径上
  // 报 "Input tensor N lacks data"，关掉它才能判断是不是 XNNPack 的问题。
  void (*OptionsSetUseXNNPACK)(void*, bool) = nullptr;
  void (*InterpOptionsDelete)(void*) = nullptr;
  void (*InterpDelete)(void*) = nullptr;
  void (*ModelDelete)(void*) = nullptr;
  void (*DelegateDelete)(void*) = nullptr;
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
    // App 传进来的 LD_LIBRARY_PATH 是 `:/vendor/lib64:/system/vendor/lib64:...`，
    // 把 vendor 分区排在 /system/lib64 前面。libLiteRt.so 依赖 libEGL.so /
    // libGLESv3.so，它们的 DT_NEEDED libc++.so 因此先命中 vendor 的旧版
    // （1.05MB，没有 std::__1::__hash_memory），而 Android 17 的 /system/lib64
    // libEGL.so 恰恰需要这个符号 —— dlopen 直接失败，报出来的却是「最后一个
    // 候选路径 not found」，把真正原因盖住了。
    //
    // 这里在进程里先用**绝对路径**把系统 libc++.so 载入：一旦它进到已加载表，
    // 后续 libEGL 的 DT_NEEDED 按 SONAME 命中它，就不会再去 vendor 找。
    // 引擎自己是 -static-libstdc++ 链接的 PIE，符号查表里可执行文件排在前面，
    // 所以预载不会顶掉引擎内部用的那份。
    static bool preloaded = false;
    if (!preloaded) {
      preloaded = true;
      void* syscxx = dlopen("/system/lib64/libc++.so", RTLD_NOW | RTLD_GLOBAL);
      fprintf(stderr, "LiteRT: 预载 /system/lib64/libc++.so -> %s (%s)\n",
              syscxx != nullptr ? "OK" : "FAIL",
              syscxx != nullptr ? "" : (dlerror() ? dlerror() : ""));
    }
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
    // 逐个候选打印各自的 dlerror()：dlerror() 只保留最后一次调用的错误，
    // 只在循环外打一条会把「第一个（正确）路径到底为什么失败」丢掉——
    // 实测就是这种情形：App 的 native lib 目录里明明有 libLiteRt.so，
    // dlopen 打开、分配 soinfo、链接到 libGLESv3 之后整体回滚，
    // 而外层只报出最后一个候选（/system/vendor/lib/libLiteRt.so not found）。
    std::string lastErr;
    for (size_t i = 0; i < cands.size(); i++) {
      const std::string& c = cands[i];
      h = dlopen(c.c_str(), flags);
      if (h != nullptr) {
        fprintf(stderr, "LiteRT: 已加载 %s\n", c.c_str());
        return h;
      }
      const char* e = dlerror();
      fprintf(stderr, "LiteRT:   dlopen[%zu/%zu] %s -> %s\n", i + 1, cands.size(),
              c.c_str(), e ? e : "(null)");
      if (e) lastErr = e;
    }
    fprintf(stderr, "LiteRT: dlopen %s 失败（试了 %zu 个路径）: %s\n", name, cands.size(),
            lastErr.empty() ? "(no error)" : lastErr.c_str());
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
  // 「dlopen 成功」不等于「能用」：BadukAI 自带的 libtensorflowlite.so 是定制
  // 构建，只导出 tflite::impl::* 的 C++ 符号（参考引擎直接链接那套，所以它能
  // 跑），完全没有 TFLite C API —— dlopen 成功、dlsym 却全空，23 个符号一起报
  // 缺失后初始化失败。关键符号缺失同样要换库：优先 dispatchDir（模型目录）里
  // 那份原生 libtensorflowlite.so（部署时放一份进去），再退回 libLiteRt.so。
  // App 自带那份保持原样，App 的其他功能与参考引擎都不受影响。
  if (api->hLib != nullptr && dlsym(api->hLib, "TfLiteInterpreterCreate") == nullptr) {
    fprintf(stderr, "LiteRT: libtensorflowlite.so 缺少 TFLite C API"
                    "（TfLiteInterpreterCreate），改试模型目录 / dispatchDir 里那份\n");
    dlclose(api->hLib);
    api->hLib = nullptr;
    // 模型目录优先：BadukAI 那种把引擎和自带库放同一目录的布局里，
    // dispatchDir 会先解析成 exeDir（同一份缺 C API 的库），只有模型目录
    // 那份是部署时另放的原生库。每份都验符号，缺的跳过。
    // 再往上找一两级：模型常被丢进子目录（files/app/external_model/），而
    // 原生库习惯放在上一级（files/app/libtensorflowlite.so）——只查模型自己
    // 那级会让"复制一对 tflite+存根就能跑"变成崩溃（int8_20b 就是这么炸的）。
    std::vector<std::string> tryDirs;
    const std::string modelDirOfGraph = dirOf(graphPath);
    tryDirs.push_back(modelDirOfGraph);
    std::string parentDir = dirOf(modelDirOfGraph);
    if (!parentDir.empty() && parentDir != modelDirOfGraph) {
      tryDirs.push_back(parentDir);
      std::string grandDir = dirOf(parentDir);
      if (!grandDir.empty() && grandDir != parentDir && grandDir != modelDirOfGraph)
        tryDirs.push_back(grandDir);
    }
    if (dispatchDir != modelDirOfGraph) tryDirs.push_back(dispatchDir);
    for (const std::string& d : tryDirs) {
      if (d.empty()) continue;
      const std::string p = d + "/libtensorflowlite.so";
      struct stat st;
      if (stat(p.c_str(), &st) != 0) continue;
      void* h = dlopen(p.c_str(), RTLD_NOW | RTLD_GLOBAL);
      if (h == nullptr) continue;
      if (dlsym(h, "TfLiteInterpreterCreate") == nullptr) {
        fprintf(stderr, "LiteRT: %s 也缺 C API，跳过\n", p.c_str());
        dlclose(h);
        continue;
      }
      fprintf(stderr, "LiteRT: 已加载 %s\n", p.c_str());
      api->hLib = h;
      break;
    }
  }
  if (api->hLib == nullptr) {
    api->hLib = openLib("libLiteRt.so", dispatchDir, RTLD_NOW | RTLD_GLOBAL);
  }
  if (api->hLib == nullptr) return false;
  bool ok = true;
  ok &= tfSym(api->hLib, "TfLiteModelCreateFromFile", &api->ModelCreateFromFile);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsCreate", &api->OptionsCreate);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsAddDelegate", &api->OptionsAddDelegate);
  ok &= tfSym(api->hLib, "TfLiteInterpreterOptionsSetUseNNAPI", &api->OptionsSetUseNNAPI);
  // 可选：这个 libtensorflowlite.so 没导出该符号（XNNPack 可能根本没编进去）。
  tfSym(api->hLib, "TfLiteInterpreterOptionsSetUseXNNPACK", &api->OptionsSetUseXNNPACK);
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
  // shape 接口：用来自动判断 NHWC/NCHW（QNN delegate 要求 NHWC）。
  ok &= tfSym(api->hLib, "TfLiteTensorNumDims", &api->TensorNumDims);
  ok &= tfSym(api->hLib, "TfLiteTensorDim", &api->TensorDim);
  ok &= tfSym(api->hLib, "TfLiteTensorQuantizationParams", &api->QuantParams);
  // 释放函数「取到就用、取不到就跳过」：个别版本没导出（2.16.1 就没有
  // TfLiteDelegateDelete），不该让整个执行层起不来。进程退出时系统会回收。
  tfSym(api->hLib, "TfLiteInterpreterOptionsDelete", &api->InterpOptionsDelete);
  tfSym(api->hLib, "TfLiteInterpreterDelete", &api->InterpDelete);
  tfSym(api->hLib, "TfLiteModelDelete", &api->ModelDelete);
  tfSym(api->hLib, "TfLiteDelegateDelete", &api->DelegateDelete);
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
    // skel 必须和加载到的那份 QNN 后端库配套：版本不匹配时 delegate 会报
    // "Qnn backend library version X is mismatched" 然后 "Failed to load skel 1002"，
    // 挂上就失败。所以优先用「libtensorflowlite.so 所在运行库」旁边的 hexagon
    // （我们的 runtime/ 是 lib/ 与 hexagon/ 并列），其次才是模型目录里那份
    // （App 内置时模型目录的 skel 与 APK 自带的 QNN 库配套，也能用）。
    std::vector<std::string> cands;
    {
      Dl_info di;
      void* sym = dlsym(api->hLib, "TfLiteModelCreateFromFile");
      if (sym != nullptr && dladdr(sym, &di) != 0 && di.dli_fname != nullptr) {
        const std::string libDir = dirOf(di.dli_fname);
        cands.push_back(dirOf(libDir) + "/hexagon");
        cands.push_back(libDir + "/hexagon");
      }
    }
    cands.push_back(graphDir + "/hexagon");
    cands.push_back(dirOf(graphDir) + "/hexagon");
    cands.push_back(dispatchDir + "/hexagon");
    for (const std::string& c : cands) {
      if (stat(c.c_str(), &st) == 0) { skelDir = c; break; }
    }
  }
  if (!skelDir.empty()) {
    fprintf(stderr, "LiteRT: delegate skel dir = %s\n", skelDir.c_str());
  }
  std::vector<const char*> keys = {"backend_type", "htp_performance_mode", "log_level"};
  // HTP 性能档位用文件覆盖（App 不给注入环境变量）：htp_perf=<0..4>。
  // 实测 4 线程下 DSP ~0.6ms/次（≈1667/s 天花板），换档位是少数还能动的旋钮。
  std::string perfOverride;
  {
    FILE* tf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_htp_perf", "r");
    if (tf != nullptr) {
      char buf[16] = {0};
      if (fgets(buf, sizeof(buf), tf) != nullptr) perfOverride = buf;
      fclose(tf);
      while (!perfOverride.empty() &&
             (perfOverride.back() == '\n' || perfOverride.back() == '\r' ||
              perfOverride.back() == ' '))
        perfOverride.pop_back();
      if (!perfOverride.empty())
        fprintf(stderr, "LiteRT: htp_performance_mode overridden -> %s\n",
                perfOverride.c_str());
    }
  }
  // KATAGO_QNN_LOG 提高 QNN delegate 日志级别，用来查哪些算子被丢回 CPU
  // （HTP 不支持的算子每次都要 NPU↔CPU 全图同步，是 invoke 变慢的头号嫌疑）。
  const char* qlog = getenv("KATAGO_QNN_LOG");
  // KATAGO_QNN_BACKEND 覆盖后端（htp/cpu/gpu）。用来验证 HTP 是否真的在执行：
  // 若 QNN-CPU 的 invoke 与 HTP 同量级，说明时间根本不在 NPU 上。
  const char* qbe = getenv("KATAGO_QNN_BACKEND");
  static std::string perfBuf;
  if (!perfOverride.empty()) perfBuf = perfOverride;
  const char* perfUse = !perfOverride.empty() ? perfBuf.c_str()
                                              : (perf != nullptr ? perf : "2");
  std::vector<const char*> vals = {qbe != nullptr ? qbe : "htp", perfUse,
                                   qlog != nullptr ? qlog : "0"};
  // KATAGO_QNN_PROF 打开 QNN 逐算子 profiling，值就是 profiling 级别：
  // 1=BASIC（只有 create/reset/free，没有逐算子数据），2=DETAILED（逐算子耗时），
  // 3=DIAGNOSTIC。输出走 QNN logger，要配合 KATAGO_QNN_LOG>=3 才看得到。
  if (const char* prof = getenv("KATAGO_QNN_PROF")) {
    keys.push_back("profiling");
    vals.push_back(*prof ? prof : "1");
  }
  if (!skelDir.empty()) {
    keys.push_back("skel_library_dir");
    vals.push_back(skelDir.c_str());
  }
  // delegate 库里还有这些键（从 libQnnTFLiteDelegate.so 的字符串里挖出来的），
  // 默认不传，用环境变量逐个试。htp_use_conv_hmx 最可疑：HMX 是骁龙 NPU 里
  // 专门跑卷积的硬件单元，不走它等于用通用单元。
  static std::string optBuf[5];
  const struct { const char* env; const char* key; int slot; } extra[] = {
      {"KATAGO_HTP_HMX", "htp_use_conv_hmx", 0},
      {"KATAGO_HTP_OPT", "htp_optimization_strategy", 1},
      {"KATAGO_HTP_PREC", "htp_precision", 2},
      {"KATAGO_QNN_CACHE", "cache_dir", 3},
      // 日志里 "HTP backend use fold relu: 0"。QNN 会把部分 RELU 物化成独立的
      // q::ReluMinMax（图准备日志里被切 107 次），打开这个开关让它融进产生它的
      // 内核：实测 invoke 1.41 -> 1.35ms（-4%）。可用环境变量覆盖回 0。
      {"KATAGO_HTP_FOLD_RELU", "htp_use_fold_relu", 4},
  };
  bool foldReluSeen = false;
  // HMX = 骁龙 NPU 里专门跑矩阵乘/卷积的硬件单元。默认不传这个键，等于让 QNN
  // 自己决定走不走 HMX；注释里一直怀疑「不走 HMX 等于用通用单元」。用文件开关
  // 做 A/B：kt_htp_hmx = 0/1。
  std::string hmxOverride;
  {
    FILE* tf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_htp_hmx", "r");
    if (tf != nullptr) {
      char buf[16] = {0};
      if (fgets(buf, sizeof(buf), tf) != nullptr) hmxOverride = buf;
      fclose(tf);
      while (!hmxOverride.empty() && (hmxOverride.back() == '\n' ||
                                      hmxOverride.back() == '\r' ||
                                      hmxOverride.back() == ' '))
        hmxOverride.pop_back();
    }
  }
  if (!hmxOverride.empty()) {
    static std::string hmxBuf = hmxOverride;
    optBuf[0] = hmxBuf;
    keys.push_back("htp_use_conv_hmx");
    vals.push_back(optBuf[0].c_str());
    fprintf(stderr, "LiteRT: delegate htp_use_conv_hmx=%s\n", optBuf[0].c_str());
  }
  for (const auto& e : extra) {
    if (const char* v = getenv(e.env)) {
      optBuf[e.slot] = v;
      keys.push_back(e.key);
      vals.push_back(optBuf[e.slot].c_str());
      fprintf(stderr, "LiteRT: delegate %s=%s\n", e.key, v);
      if (e.slot == 4) foldReluSeen = true;
    }
  }
  if (!foldReluSeen) {
    optBuf[4] = "1";
    keys.push_back("htp_use_fold_relu");
    vals.push_back(optBuf[4].c_str());
  }
  // 默认启用 HTP 上下文缓存：QNN delegate 首次要全量编译 HTP 图（分钟级，
  // 用户看到的就是"卡在初始化"），之后 RESTORE 模式秒开。缓存落在模型目录的
  // 上一级（App 的 files 目录，模型重新导入不会清掉它）；KATAGO_QNN_CACHE
  // 显式设置时仍以其为准。
  if (getenv("KATAGO_QNN_CACHE") == nullptr) {
    const std::string modelDir = dirOf(graphPath);
    const std::string cacheDir = dirOf(modelDir);
    if (!cacheDir.empty() && cacheDir != modelDir) {
      optBuf[3] = cacheDir;
      keys.push_back("cache_dir");
      vals.push_back(optBuf[3].c_str());
      fprintf(stderr, "LiteRT: delegate cache_dir=%s\n", cacheDir.c_str());
    }
  }
  // 原版引擎走的是 TFLite 内置的 StatefulNnApiDelegate（NnApi/Hexagon 路径），
  // 从不使用 QnnTFLiteDelegate。KATAGO_EXEC=nnapi 切到同一路径，用于和原版对齐
  // 测量；默认仍是 QnnTFLiteDelegate。
  std::string execOverride;
  {
    FILE* tf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_exec", "r");
    if (tf != nullptr) {
      char buf[16] = {0};
      if (fgets(buf, sizeof(buf), tf) != nullptr) execOverride = buf;
      fclose(tf);
      while (!execOverride.empty() &&
             (execOverride.back() == '\n' || execOverride.back() == '\r' ||
              execOverride.back() == ' '))
        execOverride.pop_back();
    }
  }
  const char* execEnv = !execOverride.empty() ? execOverride.c_str() : getenv("KATAGO_EXEC");
  if (!execOverride.empty())
    fprintf(stderr, "LiteRT: exec layer overridden -> %s\n", execOverride.c_str());
  const bool useNnApi = execEnv != nullptr && strcmp(execEnv, "nnapi") == 0;
  const bool forceNoDelegate = execEnv != nullptr && strcmp(execEnv, "cpu") == 0;
  // KATAGO_NO_DELEGATE=1: 不挂任何 delegate，纯 TFLite CPU。用来区分
  // "模型本身坏了" 和 "delegate + 图分区有问题" —— 两者报的错很像。
  // 另外支持模型目录放一个 no_delegate.marker 文件来按模型切换（App 里没法
  // 注入环境变量，这样不用重打包就能做 CPU 对照实验）。
  const bool noDelegate = forceNoDelegate || getenv("KATAGO_NO_DELEGATE") != nullptr ||
                          fileExists(dirOf(graphPath) + "/no_delegate.marker") ||
                          fileExists(dirOf(dirOf(graphPath)) + "/no_delegate.marker");
  if (noDelegate) {
    ctx->execKind = 0;
    ctx->tfDelegate = nullptr;
    fprintf(stderr, "LiteRT: 执行层 = TFLite interpreter + 纯 CPU（KATAGO_NO_DELEGATE=1）\n");
  } else if (useNnApi) {
    ctx->execKind = 1;
    if (api->OptionsSetUseNNAPI == nullptr) {
      fprintf(stderr, "LiteRT: 当前 libtensorflowlite.so 没有 TfLiteInterpreterOptionsSetUseNNAPI\n");
      return false;
    }
    ctx->tfDelegate = nullptr;
    fprintf(stderr, "LiteRT: 执行层 = TFLite interpreter + StatefulNnApiDelegate（KATAGO_EXEC=nnapi）\n");
  } else {
    ctx->execKind = 2;
    for (size_t i = 0; i < keys.size(); i++) {
      ctx->delKeys.push_back(keys[i] != nullptr ? keys[i] : "");
      ctx->delVals.push_back(vals[i] != nullptr ? vals[i] : "");
    }
    // cache_dir 的公共前缀：每线程再加 /qnn_t<N>，避免多线程同时编译/恢复同一份
    // HTP 缓存（上次每线程解释器方案就是这么挂的：抢不到的线程静默回退 CPU）。
    for (size_t i = 0; i < ctx->delKeys.size(); i++) {
      if (ctx->delKeys[i] == "cache_dir") {
        ctx->qnnCacheBase = ctx->delVals[i];
        break;
      }
    }
    ctx->tfDelegate = api->PluginCreateDelegate(keys.data(), vals.data(), keys.size());
    if (ctx->tfDelegate == nullptr) {
      fprintf(stderr, "LiteRT: QnnTFLiteDelegate 创建失败\n");
      return false;
    }
    fprintf(stderr, "LiteRT: 执行层 = TFLite interpreter + QnnTFLiteDelegate（KATAGO_EXEC=litert 可回退到 dispatch）\n");
  }

  ctx->tfModel = api->ModelCreateFromFile(graphPath.c_str());
  if (ctx->tfModel == nullptr) {
    fprintf(stderr, "LiteRT: TFLite 模型加载失败 %s\n", graphPath.c_str());
    return false;
  }
  void* opts = api->OptionsCreate();
  if (ctx->tfDelegate != nullptr) {
    api->OptionsAddDelegate(opts, ctx->tfDelegate);
  } else if (useNnApi && api->OptionsSetUseNNAPI != nullptr) {
    api->OptionsSetUseNNAPI(opts, true);
  }
  // noDelegate 时两个分支都不进：opts 上不挂任何 delegate。
  // 线程数与探针一致（探针用 4 能跑通，这里原来写 1）。可用 KATAGO_TFLITE_THREADS 覆盖。
  int tfThreads = 4;
  if (const char* e = getenv("KATAGO_TFLITE_THREADS")) {
    const int v = atoi(e);
    if (v > 0) tfThreads = v;
  }
  api->OptionsSetNumThreads(opts, tfThreads);
  ctx->tfThreads = tfThreads;
  // KATAGO_NO_XNNPACK=1：关掉内置 XNNPack。默认开着，它会抢走 conv/fc。
  if (getenv("KATAGO_NO_XNNPACK") != nullptr && api->OptionsSetUseXNNPACK != nullptr) {
    api->OptionsSetUseXNNPACK(opts, false);
    fprintf(stderr, "LiteRT: XNNPack disabled (KATAGO_NO_XNNPACK=1)\n");
  }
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

  // 可选快图 <base>_maskless.tflite：满盘（mask 全非零）时主图的 43 个掩码乘法
  // 全是恒等变换，换快图省掉它们 invoke 0.95 -> 0.81ms（老模型 0.88）。
  // 文件不存在、或 I/O 张量名与主图对不上（handle 绑定时再验一次），都退回单图。
  {
    const std::string suffix = ".tflite";
    std::string fastPath = graphPath;
    if (fastPath.size() > suffix.size() &&
        fastPath.compare(fastPath.size() - suffix.size(), suffix.size(), suffix) == 0) {
      fastPath = fastPath.substr(0, fastPath.size() - suffix.size()) + "_maskless.tflite";
      struct stat st;
      if (stat(fastPath.c_str(), &st) == 0) {
        ctx->tfModelFast = api->ModelCreateFromFile(fastPath.c_str());
        if (ctx->tfModelFast != nullptr) {
          void* optsFast = api->OptionsCreate();
          if (ctx->tfDelegate != nullptr) api->OptionsAddDelegate(optsFast, ctx->tfDelegate);
          api->OptionsSetNumThreads(optsFast, tfThreads);
          if (getenv("KATAGO_NO_XNNPACK") != nullptr && api->OptionsSetUseXNNPACK != nullptr)
            api->OptionsSetUseXNNPACK(optsFast, false);
          ctx->tfInterpFast = api->InterpCreate(ctx->tfModelFast, optsFast);
          if (ctx->tfInterpFast != nullptr && api->AllocateTensors(ctx->tfInterpFast) == 0) {
            fprintf(stderr, "LiteRT: maskless fast graph loaded %s\n", fastPath.c_str());
          } else {
            fprintf(stderr, "LiteRT: maskless fast graph init failed, disabled\n");
            if (ctx->tfInterpFast != nullptr && api->InterpDelete != nullptr)
              api->InterpDelete(ctx->tfInterpFast);
            ctx->tfInterpFast = nullptr;
            if (api->ModelDelete != nullptr) api->ModelDelete(ctx->tfModelFast);
            ctx->tfModelFast = nullptr;
          }
        }
      }
    }
  }

  logLine(logger, "LiteRT: 执行层 = TFLite interpreter + QnnTFLiteDelegate"
                      "（KATAGO_EXEC=litert 可回退到 dispatch）");
  return true;
}

void createSlot(ComputeContext* ctx, int index, bool isInput, BufferSlot& slot,
                void* interpOverride = nullptr) {
  // TFLite 的 interpreter 张量内存本来就是 host 可寻址的：直接拿来用，
  // 不需要 managed buffer / lock / requirements 那一套。
  auto* api = reinterpret_cast<TfApi*>(ctx->tfApi);
  void* interp = interpOverride != nullptr ? interpOverride : ctx->tfInterp;
  void* t = isInput ? api->GetIn(interp, index) : api->GetOut(interp, index);
  if (t == nullptr) throw std::runtime_error("TFLite: 张量取不到");
  slot.elementType = (TfElementType)api->TensorType(t);
  slot.size = api->TensorByteSize(t);
  if (api->TensorNumDims != nullptr && api->TensorDim != nullptr) {
    const int32_t nd = api->TensorNumDims(t);
    slot.numDims = (nd > 0 && nd <= 4) ? (int)nd : 0;
    for (int k = 0; k < slot.numDims; k++) slot.dims[k] = api->TensorDim(t, k);
  }
  slot.host = api->TensorData(t);
  const char* nm = api->TensorName(t);
  if (nm != nullptr) slot.name = nm;
  const TfQuantParams q = api->QuantParams(t);
  slot.scale = q.scale;
  slot.zeroPoint = q.zero_point;
  slot.perTensorQuantized = (q.scale != 1.0f || q.zero_point != 0);
  if (slot.host == nullptr) throw std::runtime_error("TFLite: 张量没有可写的 host 内存");
}

void destroySlots(std::vector<BufferSlot>& slots) {
  // 张量内存归 interpreter 所有，这里只清本引擎持有的指针，不释放。
  for (size_t i = 0; i < slots.size(); i++) slots[i].host = nullptr;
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
    fprintf(stderr, "LITE-DBG iPol=%d iPass=%d iValue=%d iScore=%d iOwn=%d | raw724=%.3f %.3f %.3f\n",
            iPol, iPass, iValue, iScore, iOwn,
            h->raw[kValueOffset], h->raw[kValueOffset+1], h->raw[kValueOffset+2]);
    fprintf(stderr, "LITE-POL raw[0..9]=");
    for (int q = 0; q < 10; q++) fprintf(stderr, "%.2f ", h->raw[kPolicyOffset + q]);
    fprintf(stderr, "| pol[0..9]=");
    for (int q = 0; q < 10 && q < (int)polCount; q++) fprintf(stderr, "%.2f ", pol[q]);
    fprintf(stderr, "\n");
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
  // 图是按 batch 1 静态形状编译的，getOutput 里的 Invoke 逐行走，每行一次完整
  // 的图调度 + 缓冲区注册。改成更大的 batch policy 不会让 NPU 一次处理多行，
  // 因为 Invoke 循环和输入张量形状都写死了 batch=1。
  //
  // 要真正拿到 batch 收益，必须在转换阶段把图改成带 batch 维的动态形状，
  // 再在后端按 batch 维写入多行、调用一次 Invoke。在图改动之前这里保持
  // CpuLocal：并发从 NN server 线程数拿，这正是当前后端的扩展方式。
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
      { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_sidecar.txt", "a");
        if (fp) { fprintf(fp, "FAILED: %s | fullErr: %s\n", sidecarErr.c_str(), fullErr.c_str()); fclose(fp); } }
      throw std::runtime_error(
        "Neural net: cannot parse descriptor " + file + ": " + fullErr +
        " | sidecar read failed: " + sidecarErr
      );
    }
    { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_sidecar.txt", "a");
      if (fp) { fprintf(fp, "OK: name=%s ver=%d in=%d glob=%d\n", hdr.name.c_str(), hdr.version, hdr.numInputChannels, hdr.numInputGlobalChannels); fclose(fp); } }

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
  ctx->nnXLen = nnXLen;
  ctx->nnYLen = nnYLen;
  ctx->acceleratorName = "NPU";

  // 运行库目录：dlopen 原生 libtensorflowlite.so / libQnnTFLiteDelegate.so 用，
  // 也用来给 delegate 定位 hexagon skel。顺序：环境变量 -> 可执行文件旁的 litert/ ->
  // 可执行文件目录 -> 模型目录。
  auto hasFile = [](const std::string& dir, const char* name) {
    struct stat st;
    return !dir.empty() && stat((dir + "/" + name).c_str(), &st) == 0;
  };
  const std::string exeDir = dirOf(selfExePath());
  const std::string modelDir = dirOf(loadedModel->graphPath);
  std::string dispatchDir = envOrEmpty("KATAGO_TFLITE_LIB_DIR");
  if (dispatchDir.empty() && hasFile(exeDir + "/litert", "libtensorflowlite.so")) dispatchDir = exeDir + "/litert";
  if (dispatchDir.empty() && hasFile(exeDir, "libtensorflowlite.so")) dispatchDir = exeDir;
  if (dispatchDir.empty() && hasFile(modelDir, "libtensorflowlite.so")) dispatchDir = modelDir;
  if (dispatchDir.empty()) dispatchDir = modelDir;

  // 执行层：原生 libtensorflowlite.so + QnnTFLiteDelegate。这条后端只有这一条执行
  // 路径，所以失败就是硬错误（initTfExec 里会把 dlopen 结果、delegate 键、skel
  // 目录全部打出来）。
  if (!initTfExec(ctx.get(), loadedModel->graphPath, dispatchDir, logger)) {
    throw std::runtime_error(
        "TFLite: 执行层初始化失败（需要 libtensorflowlite.so + libQnnTFLiteDelegate.so "
        "+ 与 QNN 后端库配套的 hexagon skel 目录）。具体原因见上面 LiteRT: 开头的诊断行。");
  }
  logLine(logger, "TFLite: dispatch dir " + dispatchDir);

  // 张量名、个数、policy 通道数全部从 interpreter 读，不依赖任何签名元数据。
  auto* api = reinterpret_cast<TfApi*>(ctx->tfApi);
  const int numInputs = (int)api->GetInCount(ctx->tfInterp);
  const int numOutputs = (int)api->GetOutCount(ctx->tfInterp);
  for (int i = 0; i < numInputs; i++) {
    const char* nm = api->TensorName(api->GetIn(ctx->tfInterp, i));
    ctx->inputNames.push_back(nm != nullptr ? nm : "");
  }
  for (int i = 0; i < numOutputs; i++) {
    const char* nm = api->TensorName(api->GetOut(ctx->tfInterp, i));
    ctx->outputNames.push_back(nm != nullptr ? nm : "");
  }
  ctx->pytorchLayout = !ctx->outputNames.empty() && ctx->outputNames[0].rfind("output_", 0) == 0;

  // policy 通道数 = 输出 0 的元素数 / (area + 1)。输出是 float32，用字节数推即可。
  {
    const int plane = nnXLen * nnYLen + 1;
    void* t = api->GetOut(ctx->tfInterp, 0);
    if (plane > 0 && t != nullptr) {
      const int64_t count = (int64_t)(api->TensorByteSize(t) / sizeof(float));
      if (count > 0 && (count % plane) == 0) {
        const int64_t channels = count / plane;
        if (channels >= 1 && channels <= 8) ctx->numPolicyChannels = (int)channels;
      }
    }
  }

  if (logger != nullptr) {
    std::string inNames, outNames;
    for (size_t i = 0; i < ctx->inputNames.size(); i++) { if (i) inNames += ", "; inNames += ctx->inputNames[i]; }
    for (size_t i = 0; i < ctx->outputNames.size(); i++) { if (i) outNames += ", "; outNames += ctx->outputNames[i]; }
    logLine(logger, "TFLite: " + std::string(ctx->pytorchLayout ? "pytorch" : "onnx") + " layout, inputs [" +
                        inNames + "], outputs [" + outNames + "]");
    logLine(logger, "TFLite: policy channels " + std::to_string(ctx->numPolicyChannels));
    if (!loadedModel->loadNote.empty()) logLine(logger, "TFLite: " + loadedModel->loadNote);
  }

  return ctx.release();
}

void freeComputeContext(ComputeContext* computeContext) {
  if (computeContext == nullptr) return;
  // 释放顺序：interpreter -> delegate -> model（delegate 在 interpreter 之后销毁，
  // 否则 interpreter 析构时还会访问已经没了的 delegate）。
  if (computeContext->tfApi != nullptr) {
    auto* api = reinterpret_cast<TfApi*>(computeContext->tfApi);
    if (computeContext->tfInterpFast != nullptr && api->InterpDelete != nullptr)
      api->InterpDelete(computeContext->tfInterpFast);
    if (computeContext->tfInterp != nullptr && api->InterpDelete != nullptr)
      api->InterpDelete(computeContext->tfInterp);
    if (computeContext->tfDelegate != nullptr && api->DelegateDelete != nullptr)
      api->DelegateDelete(computeContext->tfDelegate);
    if (computeContext->tfModelFast != nullptr && api->ModelDelete != nullptr)
      api->ModelDelete(computeContext->tfModelFast);
    if (computeContext->tfModel != nullptr && api->ModelDelete != nullptr)
      api->ModelDelete(computeContext->tfModel);
  }
  delete computeContext;
}

// 每线程建一份 delegate + 解释器。创建期必须串行：多线程同时对同一 cache_dir
// 做 HTP 图编译/恢复会互相踩（上次方案的失败点），而且每线程给独立的
// <cache>/qnn_t<N> 目录，缓存文件也不再共享。
static std::mutex g_threadInterpCreateMutex;
static std::atomic<int> g_threadInterpSeq{0};

static void* makeThreadInterp(ComputeContext* ctx, void* model, int threadSlot) {
  auto* api = reinterpret_cast<TfApi*>(ctx->tfApi);
  if (api == nullptr || model == nullptr) return nullptr;
  void* opts = api->OptionsCreate();
  if (opts == nullptr) return nullptr;

  std::vector<const char*> kp, vp;
  std::vector<std::string> owned;   // keep the per-thread cache_dir string alive
  for (size_t i = 0; i < ctx->delKeys.size(); i++) {
    if (ctx->delKeys[i] == "cache_dir" && !ctx->qnnCacheBase.empty()) {
      owned.push_back(ctx->qnnCacheBase + "/qnn_t" + std::to_string(threadSlot));
      kp.push_back(ctx->delKeys[i].c_str());
      vp.push_back(owned.back().c_str());
    } else {
      kp.push_back(ctx->delKeys[i].c_str());
      vp.push_back(ctx->delVals[i].c_str());
    }
  }
  void* delegate = nullptr;
  if (ctx->execKind == 2) {
    delegate = api->PluginCreateDelegate(kp.data(), vp.data(), kp.size());
    if (delegate == nullptr) {
      fprintf(stderr, "LiteRT: thread %d QNN delegate 创建失败\n", threadSlot);
      return nullptr;
    }
    api->OptionsAddDelegate(opts, delegate);
  } else if (ctx->execKind == 1 && api->OptionsSetUseNNAPI != nullptr) {
    api->OptionsSetUseNNAPI(opts, true);
  }
  api->OptionsSetNumThreads(opts, ctx->tfThreads);
  if (getenv("KATAGO_NO_XNNPACK") != nullptr && api->OptionsSetUseXNNPACK != nullptr) {
    api->OptionsSetUseXNNPACK(opts, false);
  }
  void* interp = api->InterpCreate(model, opts);
  if (interp == nullptr) {
    fprintf(stderr, "LiteRT: thread %d interpreter 创建失败\n", threadSlot);
    return nullptr;
  }
  if (api->AllocateTensors(interp) != 0) {
    fprintf(stderr, "LiteRT: thread %d AllocateTensors 失败\n", threadSlot);
    return nullptr;
  }
  fprintf(stderr, "LiteRT: thread %d per-thread interpreter ready (cache=%s)\n",
          threadSlot, owned.empty() ? "(shared)" : owned.back().c_str());
  return interp;
}

ComputeHandle* createComputeHandle(ComputeContext* context, const LoadedModel* loadedModel, Logger* logger,
                                   int maxBatchSize, bool requireExactNNLen, bool inputsUseNHWC,
                                   int gpuIdxForThisThread, int serverThreadIdx) {
  (void)maxBatchSize;
  (void)requireExactNNLen;
  (void)gpuIdxForThisThread;
  (void)serverThreadIdx;

  // 这条后端没有 compiled model（不编译，直接 interpreter + delegate）。

  // createComputeHandle 由每个 NN server thread 各调用一次，正好在这里绑核。
  pinCurrentThreadToBigCores(logger);

  auto h = std::make_unique<ComputeHandle>();
  h->context = context;

  // 每线程一份解释器 + delegate。创建串行化；任一步失败就退回共享解释器
  // （ownInterp=false，getOutput 会继续用全局锁），不静默降级成 CPU 图。
  {
    const int slot = g_threadInterpSeq.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_threadInterpCreateMutex);
    h->interp = makeThreadInterp(context, context->tfModel, slot);
    if (h->interp != nullptr) {
      if (context->tfModelFast != nullptr) {
        h->interpFast = makeThreadInterp(context, context->tfModelFast, slot);
      }
      h->ownInterp = true;
      context->perThread = true;
    } else {
      fprintf(stderr, "LiteRT: thread %d 回退到共享解释器（将使用全局锁）\n", slot);
    }
  }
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
      FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_sidecar.txt", "a");
      if (fp) { fprintf(fp, "HEAD OK: %s\n", kago::describeNNHead(h->headWeights).c_str()); fclose(fp); }
    }
    else {
      FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_sidecar.txt", "a");
      if (fp) { fprintf(fp, "HEAD FAIL: %s\n", headErr.c_str()); fclose(fp); }
    }
  }
  h->useNHWC = inputsUseNHWC;
  h->pytorchLayout = context->pytorchLayout;
  // From the graph's real policy tensor, resolved at context creation. The sidecar
  // descriptor does not carry a channel count, and packRaw depends on this one.
  h->numPolicyChannels = context->numPolicyChannels;
  h->outputNames = context->outputNames;

  // 输入张量：个数与视图都从 interpreter 取（同一个 .tflite，顺序稳定）。
  {
    auto* tfApi = reinterpret_cast<TfApi*>(context->tfApi);
    const int numInputs = (int)tfApi->GetInCount(context->tfInterp);
    for (int i = 0; i < numInputs; i++) {
      BufferSlot slot;
      createSlot(context, i, true, slot, h->interp);
      h->inputs.push_back(slot);
    }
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

    { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_in.txt", "a");
      if (fp) { fprintf(fp, "hasHead=%d cTrunk=%d spatialCount=%zu\n", (int)h->hasHead,
        h->hasHead ? h->headWeights.cTrunk : -1, spatialCount); fclose(fp); } }
    for (size_t i = 0; i < h->inputs.size(); i++) {
      const size_t esize = elementSize(h->inputs[i].elementType);
      const size_t count = esize > 0 ? h->inputs[i].size / esize : 0;
      { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_in.txt", "a");
        if (fp) { fprintf(fp, "in[%zu] name=%s elemType=%d size=%zu esize=%zu count=%zu\n",
          i, h->inputs[i].name.c_str(), (int)h->inputs[i].elementType,
          h->inputs[i].size, esize, count); fclose(fp); } }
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

    // 自动判断 NHWC/NCHW：QNN 的 TFLite delegate 要求 NHWC，但引擎默认按 NCHW 喂。
    // 从 spatial 输入的 shape 判断：NHWC 是 [1,19,19,22]，NCHW 是 [1,22,19,19]。
    if (h->spatialInputIdx >= 0) {
      const BufferSlot& sp = h->inputs[h->spatialInputIdx];
      if (sp.numDims == 4 && sp.dims[1] == h->nnYLen && sp.dims[2] == h->nnXLen) {
        h->useNHWC = true;
        fprintf(stderr, "LiteRT: spatial input is NHWC %dx%d, enabling NHWC feed\n",
                sp.dims[1], sp.dims[2]);
      } else if (sp.numDims == 4 && sp.dims[1] == h->numSpatialFeatures) {
        h->useNHWC = false;
        fprintf(stderr, "LiteRT: spatial input is NCHW, using NCHW feed\n");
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

  {
    auto* tfApi = reinterpret_cast<TfApi*>(context->tfApi);
    const int numOutputs = (int)tfApi->GetOutCount(context->tfInterp);
    for (int i = 0; i < numOutputs; i++) {
      BufferSlot slot;
      createSlot(context, i, false, slot, h->interp);
      h->outputs.push_back(slot);
    }

    // 快图槽位。两张图同源转换，I/O 张量名应当逐个一致——对不上就禁用快图，
    // 宁可慢也不能把输入写错张量。getOutput 里靠 O(1) swap 在两组之间切换。
    if (context->tfInterpFast != nullptr) {
      const int nIn = (int)tfApi->GetInCount(context->tfInterp);
      bool namesOk = (int)tfApi->GetInCount(context->tfInterpFast) == nIn &&
                     (int)tfApi->GetOutCount(context->tfInterpFast) == numOutputs;
      for (int i = 0; namesOk && i < nIn; i++) {
        const char* a = tfApi->TensorName(tfApi->GetIn(context->tfInterp, i));
        const char* b = tfApi->TensorName(tfApi->GetIn(context->tfInterpFast, i));
        if (a == nullptr || b == nullptr || strcmp(a, b) != 0) namesOk = false;
      }
      for (int i = 0; namesOk && i < numOutputs; i++) {
        const char* a = tfApi->TensorName(tfApi->GetOut(context->tfInterp, i));
        const char* b = tfApi->TensorName(tfApi->GetOut(context->tfInterpFast, i));
        if (a == nullptr || b == nullptr || strcmp(a, b) != 0) namesOk = false;
      }
      if (namesOk) {
        for (int i = 0; i < nIn; i++) {
          BufferSlot s;
          createSlot(context, i, true, s, h->interpFast);
          h->inputsFast.push_back(s);
        }
        for (int i = 0; i < numOutputs; i++) {
          BufferSlot s;
          createSlot(context, i, false, s, h->interpFast);
          h->outputsFast.push_back(s);
        }
        h->hasFastModel = true;
        if (logger != nullptr)
          logLine(logger, "LiteRT: maskless fast graph bound (I/O names match)");
      } else {
        fprintf(stderr, "LiteRT: maskless fast graph I/O names differ; fast path disabled\n");
      }
    }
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

// Default warmup (one query at batch size 1): absorbs one-time runtime setup
// before the handle serves search queries.
NeuralNet::WarmupConfig getWarmupConfig(const ComputeHandle* computeHandle) {
  (void)computeHandle;
  return NeuralNet::WarmupConfig();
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
  // LiteRT's Qualcomm dispatch registers a handle's tensor buffers with the QNN
  // context on every run. Two handles registering concurrently makes QNN reject
  // the second as a duplicate memory handle, so runs are serialized.
  //
  // 锁的范围是「写输入 → AllocateTensors → Invoke → 读输出」——这四步都碰
  // context->tfInterp（所有 NN 线程共享一份）。之后的头计算只碰 h 自己的
  // outputTensors / raw（createComputeHandle 每个 NN server 线程各一份，
  // 见 nneval.cpp:675），所以可以放到锁外与别的线程的 NPU 推理重叠。
  //
  // 历史教训：曾经把锁收到只包 Invoke 就挂死 120s。当时归因给 QNN 并发进
  // delegate，实际原因是 HeadPool::run 用了单个 job 槽位，并发调用互相覆盖
  // job_ / remaining_，cvDone_ 永远等不到。那个问题现在由
  // HeadPool::concurrentMtx_ 单独解决，与本锁无关。
  //
  // 不能收得比「写输入」更窄：输入缓冲区是解释器的张量内存，写到一半被别的
  // 线程 Invoke 掉，QNN 会拿到撕裂的输入。
  static std::mutex runMutex;
  // defer_lock：校验阶段不碰解释器，不用锁；真正的加锁在行循环里，
  // 覆盖「写输入 → invoke → 读输出」，读完立刻放开让头在锁外跑。
  std::unique_lock<std::mutex> runLock(runMutex, std::defer_lock);

  // 分段计时：一次推理的耗时要拆开看，否则只知道"慢"不知道慢在哪。
  // 锁现在只覆盖到读输出，头/策略组装在锁外，多个线程会并发累加，所以必须原子。
  // 每 64 次打一行汇总，避免日志淹没真正的搜索输出。
  using clk = std::chrono::steady_clock;
  static std::atomic<long long> accInput{0}, accInvoke{0}, accRead{0}, accHead{0}, accAlloc{0};
  // invoke 的墙钟时间里有多少是本线程真在算、多少是在等 NPU 返回。
  // CLOCK_THREAD_CPUTIME_ID 只累计本线程 CPU 时间；两者之差就是等待。
  static std::atomic<long long> accInvokeCpu{0};
  static std::atomic<long long> nCalls{0};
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

  const int area = h->nnXLen * h->nnYLen;

  // The graph is compiled for batch 1, so a multi-row request is served one row at a
  // time. CpuLocal pins nnMaxBatchSize to 2, which is what makes this reachable.
  for (int row = 0; row < numBatchEltsFilled; row++) {
    // 本行的「写输入 → invoke → 读输出」全程持锁：三步都碰共享的解释器张量
    // 内存。读完就放开，让头/策略组装与别的线程的 NPU 推理重叠。
    // 每线程有自己的解释器时张量内存互不相干，锁整个跳过；退回共享解释器的
    // 线程才需要串行（它们之间会互相踩张量）。
    if (!h->ownInterp) runLock.lock();
    // tMark 在循环外设的，会把等锁时间算进 input。拿到锁之后重新起表，
    // 否则 input 读出来是 6ms（全是在锁上排队），分阶段数字没法用。
    tMark = clk::now();
    NNResultBuf* in = inputBufs[row];

    // Stage 1: apply the requested symmetry to the input features. Done here rather
    // than by the accelerator so the graph stays small and identical for all eight
    // symmetries.
    // 每个 NN 线程常驻复用输入缓冲。原来这里（以及 mask/global/输出张量）每次
    // eval 都在堆上分配：spatial 一项就是 31KB，8 个 NN 线程并发 malloc 会互相
    // 抢锁，实测 input 阶段 0.56~0.87ms —— 比真正要做的对称变换多一个数量级。
    // 改成 thread_local 后只分配一次，后续 resize 不再申请内存。
    static thread_local std::vector<float> spatial;
    spatial.resize((size_t)area * (size_t)h->numSpatialFeatures);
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

    // 满盘派发：mask 第 0 通道全非零（19×19 满盘恒真）时，主图里那 43 个掩码
    // 乘法全是恒等变换，换到免掩码快图省 0.14ms（0.95 -> 0.81，老模型 0.88）。
    // 小棋盘有 0 就留在主图，数值与单图路径逐位一致。swap 是 O(1)，
    // 下面所有写入点因此完全不需要知道有两套图。
    if (h->hasFastModel) {
      const size_t areaF = (size_t)h->nnXLen * (size_t)h->nnYLen;
      const size_t nchF = (size_t)h->numSpatialFeatures;
      bool allValid = true;
      for (size_t i = 0; i < areaF; i++) {
        if ((h->useNHWC ? spatial[i * nchF] : spatial[i]) == 0.0f) {
          allValid = false;
          break;
        }
      }
      if (allValid != h->fastActive) {
        h->inputs.swap(h->inputsFast);
        h->outputs.swap(h->outputsFast);
        h->fastActive = allValid;
      }
    }
    void* activeInterp = h->ownInterp
                             ? (h->fastActive ? h->interpFast : h->interp)
                             : (h->fastActive ? h->context->tfInterpFast
                                              : h->context->tfInterp);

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
      static thread_local std::vector<float> maskBuf;
      maskBuf.resize(areaM);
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
        static thread_local std::vector<float> global;
        global.resize((size_t)nGlobal);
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
          { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_gemb.txt", "a");
            if (fp) { fprintf(fp, "OK nGlobal=%d emb[0..3]=%.4f %.4f %.4f %.4f\n", nGlobal,
              emb.size()>0?emb[0]:0.0f, emb.size()>1?emb[1]:0.0f,
              emb.size()>2?emb[2]:0.0f, emb.size()>3?emb[3]:0.0f); fclose(fp); } }
        } else {
          { FILE* fp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_gemb.txt", "a");
            if (fp) { fprintf(fp, "FAIL: %s\n", err.c_str()); fclose(fp); } }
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
      static thread_local std::vector<float> global;
      global.resize((size_t)nGlobal);
      SymmetryHelpers::copyInputsWithSymmetry(in->rowGlobalBuf.data(), global.data(), 1, 1, 1,
                                              nGlobal, false, in->symmetry);
      writeFloats(h->inputs[h->globalInputIdx], global.data(), global.size());
    }

    // Stage 2: one inference call.
    const auto tStage2 = clk::now();
    accInput.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(tStage2 - tMark).count(),
                       std::memory_order_relaxed);
    tMark = tStage2;
    // 原版引擎（libkatago.so 0x11858c-0x1185d0）在每次 Invoke 之前都先调一次
    // InterpreterAllocateTensors，然后才 Interpreter::Invoke，并且是多解释器循环。
    // AllocateTensors 会让 QNN delegate 重新把张量缓冲区绑定到 NPU 上下文，
    // 跳过它会让 delegate 沿用上一轮的绑定，NPU 侧可能因此多走一次重配置。
    // 但对 int8 图它有反效果：重新分配会把权重张量的运行时缓冲区摘掉，
    // delegate 随后报 "Input tensor N lacks data"。KATAGO_NO_ALLOC_PER_INVOKE=1 关掉。
    {
      auto* api = reinterpret_cast<TfApi*>(h->context->tfApi);
      // 每次评估都 AllocateTensors 会让 QNN delegate 重新把张量缓冲区绑到 NPU
      // 上下文——这部分很可能就是 invoke 里 cpu 时间的大头。用一个文件开关做 A/B
      // （App 不给我们注入环境变量，KT_SKIP_ALLOC=0/1 放在模型目录上一级）。
      bool skipAlloc = getenv("KATAGO_NO_ALLOC_PER_INVOKE") != nullptr;
      {
        static int cached = -1;
        if (cached < 0) {
          cached = 0;
          FILE* tf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_skip_alloc", "r");
          if (tf != nullptr) {
            int v = 0;
            if (fscanf(tf, "%d", &v) == 1) cached = (v != 0);
            fclose(tf);
          }
        }
        if (cached) skipAlloc = true;
      }
      struct timespec c0, c1, c2;
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c0);
      if (!skipAlloc && api->AllocateTensors != nullptr &&
          api->AllocateTensors(activeInterp) != 0) {
        throw std::runtime_error("TFLite: TfLiteInterpreterAllocateTensors 失败");
      }
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c1);
      if (api->Invoke(activeInterp) != 0) {
        throw std::runtime_error("TFLite: TfLiteInterpreterInvoke 失败");
      }
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &c2);
      const long long allocUs =
          (long long)(c1.tv_sec - c0.tv_sec) * 1000000LL + (c1.tv_nsec - c0.tv_nsec) / 1000;
      const long long invokeUs =
          (long long)(c2.tv_sec - c1.tv_sec) * 1000000LL + (c2.tv_nsec - c1.tv_nsec) / 1000;
      accAlloc.fetch_add(allocUs, std::memory_order_relaxed);
      accInvokeCpu.fetch_add(invokeUs, std::memory_order_relaxed);
    }
    const auto tStage3 = clk::now();
    accInvoke.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(tStage3 - tMark).count(),
                        std::memory_order_relaxed);
    tMark = tStage3;

    // Stage 3: read the outputs back as floats, one vector per graph output in graph
    // order. Keeping them separate rather than concatenating is what lets packRaw tell
    // the policy tensor from the value tensor.
    // 复用输出张量的容量：assign 会丢掉上一轮的 allocation，
    // 每个输出都要重新 malloc 一次。resize + fill 保留 capacity。
    h->outputTensors.resize(h->outputs.size());
    for(size_t i = 0; i < h->outputs.size(); i++) {
      const size_t esize = elementSize(h->outputs[i].elementType);
      if (esize == 0) { h->outputTensors[i].clear(); continue; }
      const size_t count = h->outputs[i].size / esize;
      h->outputTensors[i].resize(count);
      std::fill(h->outputTensors[i].begin(), h->outputTensors[i].end(), 0.0f);
      readFloats(h->outputs[i], h->outputTensors[i].data(), count);
    }
    // 一次性把「delegate 准备之后」的输出张量元信息 + 原始字节 + 本引擎转换结果
    // 落盘。同一个模型在 PC 解释器上算得对、在设备上算得偏时，差别只可能在
    // delegate 把 IO 张量改成了什么类型 / 量化参数上，光看日志里的 float 值查不出来。
    {
      static std::atomic<int> dumped{0};
      if (dumped.fetch_add(1) < 4) {
        FILE* df = fopen("/data/data/net.kir.baduk_ai/files/app/kt_litert_dump.txt", "a");
        if (df == nullptr) df = fopen("/data/local/tmp/kt_litert_dump.txt", "a");
        if (df != nullptr) {
          for (size_t i = 0; i < h->outputs.size(); i++) {
            const BufferSlot& sl = h->outputs[i];
            fprintf(df, "LITERT-DUMP out%zu name=%s elemType=%d bytes=%zu scale=%.8f zp=%d "
                        "quant=%d rawbytes=",
                    i, sl.name.empty() ? "?" : sl.name.c_str(), (int)sl.elementType,
                    sl.size, (double)sl.scale, (int)sl.zeroPoint,
                    sl.perTensorQuantized ? 1 : 0);
            const size_t nraw = sl.size < 16 ? sl.size : 16;
            for (size_t k = 0; k < nraw; k++)
              fprintf(df, "%d%s", (int)((const uint8_t*)sl.host)[k], k + 1 < nraw ? "," : "");
            fprintf(df, " converted=");
            const size_t nconv = h->outputTensors[i].size() < 8 ? h->outputTensors[i].size() : 8;
            for (size_t k = 0; k < nconv; k++)
              fprintf(df, "%.5f%s", (double)h->outputTensors[i][k], k + 1 < nconv ? "," : "");
            fprintf(df, "\n");
          }
          fclose(df);
        }
      }
    }
    accRead.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tMark).count(),
                      std::memory_order_relaxed);
    tMark = clk::now();

    // 输出已经拷进 h->outputTensors（每个 NN 线程自己的），解释器那份不再需要。
    // 从这里到本行结束只碰 per-thread 状态，放开锁让别的线程进 NPU。
    if (!h->ownInterp) runLock.unlock();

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
        accHead.fetch_add(std::chrono::duration_cast<std::chrono::microseconds>(clk::now() - tMark).count(),
                          std::memory_order_relaxed);
      }
    }
    if (!headComputed) {
      packRaw(h);
    }
    // 计时打印放在分支外：拆分式导出（1 输出，CPU 算头）和整图式导出（5 输出，
    // 头在图里）都要出数，否则只有前者能拿到分阶段耗时，后者完全没数据。
    // 锁放开之后多个线程会并发递增，用 fetch_add 找「正好到 64」的那一个来打印，
    // 交换式清零保证两个线程不会同时打同一份数据。
    const long long callNo = nCalls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (callNo == 64) {
      const double k = 64.0 * 1000.0;
      const long long ni = accInput.exchange(0, std::memory_order_relaxed);
      const long long nv = accInvoke.exchange(0, std::memory_order_relaxed);
      const long long nc = accInvokeCpu.exchange(0, std::memory_order_relaxed);
      const long long nr = accRead.exchange(0, std::memory_order_relaxed);
      const long long nh = accHead.exchange(0, std::memory_order_relaxed);
      // invoke_cpu 是 invoke 墙钟里本线程真在算的部分，差值 = 等 NPU。
      // invoke_cpu << invoke  -> 卡在 NPU（图本身慢）
      // invoke_cpu ≈ invoke  -> 卡在 CPU（我们或 QNN 的 CPU 侧代码）
      const long long na = accAlloc.exchange(0, std::memory_order_relaxed);
      const double tIn = ni / k, tInv = nv / k, tAlloc = na / k, tCpu = nc / k,
                   tRead = nr / k, tHead = nh / k;
      // 客观吞吐：从引擎启动到此刻的总调用数 / 墙钟秒数。分阶段均值与实测 v/s
      // 对不上时（比如持锁 0.65ms 却跑出 2500/s），靠这个数判断到底谁错了。
      static const auto t0 = clk::now();
      static std::atomic<long long> totalCalls{0};
      const long long tc = totalCalls.fetch_add(64, std::memory_order_relaxed) + 64;
      const double secs =
          std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count() / 1000.0;
      const double rate = secs > 0.5 ? (double)tc / secs : 0.0;
      fprintf(stderr,
              "LiteRT-TIME rate=%.0f/s calls=%lld | per call: input=%.2fms invoke=%.2fms (alloc %.2fms cpu %.2fms) read=%.2fms head=%.2fms total=%.2fms\n",
              rate, tc, tIn, tInv, tAlloc, tCpu, tRead, tHead, tIn + tInv + tRead + tHead);
      // App 的日志界面只收 logger 输出、不落 stderr，而引擎 stderr 又不进 gtp_logs，
      // 所以分阶段耗时在设备上根本拿不到。这里把它追加写到模型目录上一级
      // （App 私有 files/app/，和 kt_nn_threads 同目录，引擎一定能写）。
      {
        // 只保留最新一份（64 次评估一行，追加会每秒写几十行把文件撑爆）。
        FILE* tfp = fopen("/data/data/net.kir.baduk_ai/files/app/kt_timing.txt", "w");
        if (tfp != nullptr) {
          fprintf(tfp,
                  "rate=%.0f/s calls=%lld secs=%.1f | in=%.2f invoke=%.2f alloc=%.2f cpu=%.2f read=%.2f head=%.2f total=%.2f\n",
                  rate, tc, secs, tIn, tInv, tAlloc, tCpu, tRead, tHead,
                  tIn + tInv + tRead + tHead);
          fclose(tfp);
        }
      }
      nCalls.store(0, std::memory_order_relaxed);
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