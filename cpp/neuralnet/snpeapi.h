#ifndef NEURALNET_SNPEAPI_H_
#define NEURALNET_SNPEAPI_H_

// SNPE 扁平 C API 的运行期加载层。
//
// 为什么不链接：SNPE 运行库是高通专有，不能随仓库分发，也不能要求每个构建者装
// QAIRT SDK。引擎里只留函数指针表，第一次用到时 dlopen + dlsym 填满；缺库或缺
// 符号就整体回落到 Eigen，不影响其他后端。
//
// 为什么不直接 include SDK 头：写死签名就要求编译期有 SDK。扁平 C API 是稳定 ABI，
// 运行期只需要「符号存在 + 调用约定一致」。
//
// 符号名取自实际库（base.apk 内 lib/arm64-v8a/libSNPE.so，603 个 Snpe_* 导出），
// 不是凭记忆写的。这份库里没有旧式的 Snpe_UserBufferMap_Create / Snpe_UserBuffer_Create，
// 用户缓冲走 QAIRT 新一代的 ApplicationBufferMap：AddFloat 直接吃 float*，量化在
// SNPE 内部做，输出也写回我们自己那块 float 缓冲。
//
// 句柄与列表一律当不透明指针（void*），与 SDK 头里 Snpe_*_Handle_t 的布局无关。
// 枚举值集中在本文件并注明出处；改 SDK 版本时只改这里。

#include <cstddef>
#include <string>

namespace NeuralNetSNPE {

// ---- 枚举（值取自 QAIRT 的 SnpeTypes.hpp / SnpeCAPI 枚举）----
// Snpe_RuntimeType_t
enum RuntimeType : unsigned int {
  kRuntimeCpu = 0,
  kRuntimeGpuFloat32 = 1,
  kRuntimeGpuFloat16 = 2,
  kRuntimeDsp = 3,
  kRuntimeAip = 4,
};

// Snpe_PerformanceProfile_t
enum PerformanceProfile : unsigned int {
  kPerfBurst = 0,
  kPerfBalanced = 1,
  kPerfHigh = 2,
  kPerfPowerSaver = 3,
  kPerfSystemSettings = 4,
  kPerfSustainedHigh = 5,
};

// Snpe_ExecutionPriorityHint_t
enum ExecutionPriorityHint : unsigned int { kPriorityNormal = 0, kPriorityHigh = 1 };

struct SnpeApi {
  // ---- 容器：Snpe_DlContainer_* ----
  void* (*DlContainerOpen)(const char* containerPath) = nullptr;
  void (*DlContainerDelete)(void* containerHandle) = nullptr;

  // ---- 运行期顺序列表：Snpe_RuntimeList_* ----
  void* (*RuntimeListCreate)() = nullptr;
  bool (*RuntimeListAdd)(void* listHandle, unsigned int runtime) = nullptr;
  void (*RuntimeListDelete)(void* listHandle) = nullptr;

  // ---- 字符串列表：Snpe_StringList_* ----
  void* (*StringListCreate)() = nullptr;
  bool (*StringListAppend)(void* listHandle, const char* value) = nullptr;
  unsigned int (*StringListSize)(void* listHandle) = nullptr;
  const char* (*StringListAt)(void* listHandle, unsigned int index) = nullptr;
  void (*StringListDelete)(void* listHandle) = nullptr;

  // ---- builder：Snpe_SNPEBuilder_* ----
  void* (*SNPEBuilderCreate)(void* containerHandle) = nullptr;
  void (*SNPEBuilderDelete)(void* builderHandle) = nullptr;
  bool (*SNPEBuilderSetRuntimeProcessorOrder)(void* builderHandle, void* runtimeList) = nullptr;
  bool (*SNPEBuilderSetPerformanceProfile)(void* builderHandle, unsigned int profile) = nullptr;
  bool (*SNPEBuilderSetExecutionPriorityHint)(void* builderHandle, unsigned int hint) = nullptr;
  bool (*SNPEBuilderSetUseUserSuppliedBuffers)(void* builderHandle, bool useUserSupplied) = nullptr;
  bool (*SNPEBuilderSetOutputLayers)(void* builderHandle, void* outputLayerNames) = nullptr;
  bool (*SNPEBuilderSetInitCacheMode)(void* builderHandle, bool enable) = nullptr;
  bool (*SNPEBuilderValidateCache)(void* builderHandle) = nullptr;
  void* (*SNPEBuilderBuild)(void* builderHandle) = nullptr;
  bool (*SNPEBuilderSave)(void* builderHandle, const char* path) = nullptr;

  // ---- SNPE 本体：Snpe_SNPE_* ----
  void (*SNPEDelete)(void* snpeHandle) = nullptr;
  // 取张量名：返回名字个数，同时把 Snpe_StringList_t 经 outNames 带回来
  // （调用方负责 StringListDelete 释放）。
  unsigned int (*SNPEGetInputTensorNames)(void* snpeHandle, void** outNames) = nullptr;
  unsigned int (*SNPEGetOutputTensorNames)(void* snpeHandle, void** outNames) = nullptr;
  bool (*SNPEExecuteUserBuffers)(void* snpeHandle, void* inputMap, void* outputMap,
                                 unsigned int instances) = nullptr;

  // ---- 用户缓冲：Snpe_ApplicationBufferMap_* ----
  void* (*ApplicationBufferMapCreate)() = nullptr;
  void (*ApplicationBufferMapDelete)(void* mapHandle) = nullptr;
  void (*ApplicationBufferMapClear)(void* mapHandle) = nullptr;
  bool (*ApplicationBufferMapAddFloat)(void* mapHandle, const char* name, const float* data,
                                       size_t size) = nullptr;

  // ---- util：Snpe_Util_* ----
  void* (*UtilGetLibraryVersion)() = nullptr;
  const char* (*UtilGetLastError)() = nullptr;
  bool (*UtilIsRuntimeAvailable)(unsigned int runtime) = nullptr;

  // 跑起来最少需要这些。缺一个就没法工作，直接回落。
  bool ok() const {
    return DlContainerOpen != nullptr && RuntimeListCreate != nullptr &&
           SNPEBuilderCreate != nullptr && SNPEBuilderBuild != nullptr &&
           SNPEExecuteUserBuffers != nullptr && ApplicationBufferMapCreate != nullptr &&
           SNPEBuilderSetRuntimeProcessorOrder != nullptr && ApplicationBufferMapAddFloat != nullptr;
  }
};

// 已加载且符号齐全返回实例，否则 nullptr。
SnpeApi* getApi();

// 按 $LD_LIBRARY_PATH 逐段搜索并 dlopen，然后 dlsym 填表。
// 只尝试一次，之后调用直接返回缓存结果。失败时把原因写进 err，不抛异常。
bool loadApi(std::string* err);

bool isLoaded();

// 已解析符号数 / 总符号数，用于诊断。
int resolvedCount();
int totalCount();

// 诊断文本：加载到的库路径 + 缺失的符号名。
std::string describe();

// 卸载（进程退出用，正常不需要显式调）。
void unloadApi();

}  // namespace NeuralNetSNPE

#endif  // NEURALNET_SNPEAPI_H_