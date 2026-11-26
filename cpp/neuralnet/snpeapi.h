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
// 符号名取自实际库（base.apk 内 lib/arm64-v8a/libSNPE.so，导出的 Snpe_* 符号），
// 不是凭记忆写的。用户缓冲走 **量化 UserBufferMap**，不是 float 直填：
//   · Snpe_UserBufferMap_Create / Add / Delete
//   · Snpe_SNPE_GetInputOutputBufferAttributes 取每层的属性
//   · Snpe_IBufferAttributes_GetEncoding_Ref 拿到编码对象
//   · Snpe_UserBufferEncodingTfN_GetMin / GetQuantizedStepSize 取量化参数
//   · Snpe_TensorShape_CreateDimsSize 建形状，Snpe_Util_CreateUserBuffer 建缓冲
// 参考引擎（libkatago.so）反汇编 0x11ac24–0x11ade0 正是这条链，`.dlc` 是量化容器，
// 所以必须按 TF-N 编码做 float→定点 的转换，不能直接塞 float*。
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
  // Snpe_DlContainer_OpenBuffer(const uint8_t* buffer, size_t size)
  // 已用 libSNPE.so 反汇编核对：Snpe_DlContainer_OpenBuffer 的 x0/x1 原样传给
  // 内部实现，不使用 x2，因此只有两个参数。
  void* (*DlContainerOpenBuffer)(const void* buffer, size_t size) = nullptr;
  bool (*DlContainerSave)(void* containerHandle, const char* path) = nullptr;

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
  bool (*SNPEBuilderSetProfilingLevel)(void* builderHandle, unsigned int level) = nullptr;
  bool (*SNPEBuilderSetExecutionPriorityHint)(void* builderHandle, unsigned int hint) = nullptr;
  bool (*SNPEBuilderSetUseUserSuppliedBuffers)(void* builderHandle, bool useUserSupplied) = nullptr;
  bool (*SNPEBuilderSetOutputLayers)(void* builderHandle, void* outputLayerNames) = nullptr;
  bool (*SNPEBuilderSetInitCacheMode)(void* builderHandle, bool enable) = nullptr;
  bool (*SNPEBuilderSetAcceleratedInit)(void* builderHandle, bool enable) = nullptr;
  bool (*SNPEBuilderSetCacheCompatibilityMode)(void* builderHandle, bool enable) = nullptr;
  bool (*SNPEBuilderSetDebugMode)(void* builderHandle, bool enable) = nullptr;
  bool (*SNPEBuilderValidateCache)(void* builderHandle) = nullptr;
  void* (*SNPEBuilderBuild)(void* builderHandle) = nullptr;
  bool (*SNPEBuilderSave)(void* builderHandle, const char* path) = nullptr;

  // ---- SNPE 本体：Snpe_SNPE_* ----
  void (*SNPEDelete)(void* snpeHandle) = nullptr;
  // 取张量名：直接返回 Snpe_StringList_Handle_t（SDK 的 SNPE.h 原型如此——
  // 没有出参、也没有计数；旧绑定按 (handle, outNames) 传，出参恒空，I/O 表
  // 整片读不到）。计数用 StringListSize 拿。
  void* (*SNPEGetInputTensorNames)(void* snpeHandle) = nullptr;
  void* (*SNPEGetOutputTensorNames)(void* snpeHandle) = nullptr;
  // 取层属性：按【张量名】返回单个 Snpe_IBufferAttributes_Handle_t，调用方
  // Delete。不是数组出参（旧绑定把 &name 当成了二维出参，拿到的必然是空）。
  void* (*SNPEGetInputOutputBufferAttributes)(void* snpeHandle, const char* name) = nullptr;
  // 执行：两个 UserBufferMap、无 batch 参数；返回 Snpe_ErrorCode_t（0=成功，
  // 旧绑定按 bool 读会把成功当成失败）。注意它要的是 UserBufferMap——
  // ApplicationBufferMap 在 C API 里没有对应的 Execute 入口。
  int (*SNPEExecuteUserBuffers)(void* snpeHandle, void* inputMap, void* outputMap) = nullptr;

  // ---- 量化用户缓冲：Snpe_UserBufferMap_* / Snpe_Util_CreateUserBuffer ----
  void* (*UserBufferMapCreate)() = nullptr;
  void (*UserBufferMapDelete)(void* mapHandle) = nullptr;
  // 返回 Snpe_ErrorCode_t（0=成功），不是 bool。
  int (*UserBufferMapAdd)(void* mapHandle, const char* name, void* userBuffer) = nullptr;
  // 属性对象：Snpe_IBufferAttributes_*
  void (*IBufferAttributesDelete)(void* attrs) = nullptr;
  unsigned int (*IBufferAttributesGetElementSize)(void* attrs) = nullptr;
  void* (*IBufferAttributesGetEncodingRef)(void* attrs) = nullptr;
  // 编码元素类型（Snpe_UserBufferEncoding_ElementType_t）：
  // 0=unknown 1=float 2=uint8 3=float16 10=TF8 11=TF16 12=int32 14=int8 15=uint8 …
  int (*IBufferAttributesGetEncodingType)(void* attrs) = nullptr;
  // 张量维度（返回 Snpe_TensorShape_t*，用下面的 TensorShapeRank/At 读）。
  // 导出符号 Snpe_IBufferAttributes_GetDims 在 libSNPE 里存在，只是原先没绑——
  // 没有它就拿不到每层元素数，user buffer 无法按真实大小分配。
  void* (*IBufferAttributesGetDims)(void* attrs) = nullptr;
  // TF-N 编码读取是【按值返回 float】（`float GetMin(handle)`），不是出参——
  // 旧绑定按 (handle, float*) 传，min/step 永远读不到（打印出垃圾返回码）。
  // 只对 TF8/TF16（encType 10/11）的编码调用，对 FLOAT 编码调用是未定义行为。
  float (*TfNGetMin)(void* encoding) = nullptr;
  float (*TfNGetQuantizedStepSize)(void* encoding) = nullptr;
  float (*TfNGetMax)(void* encoding) = nullptr;
  // 形状与缓冲：Snpe_TensorShape_* / Snpe_Util_CreateUserBuffer
  // 注意 CreateDimsSize 的维度数组是 size_t*（64 位）——按 int* 传会让 SNPE
  // 把相邻两个 int 拼成一个垃圾维度，形状非法、CreateUserBuffer 直接返回空。
  void* (*TensorShapeCreateDimsSize)(const size_t* dims, size_t size) = nullptr;
  void (*TensorShapeDelete)(void* shape) = nullptr;
  unsigned int (*TensorShapeRank)(void* shape) = nullptr;
  int (*TensorShapeAt)(void* shape, unsigned int index) = nullptr;
  // 原型（SNPEUtil.h）：CreateUserBuffer(数据指针, 字节数, strides, 编码)——
  // 直接包装调用方自己的数组，名字是 UserBufferMap_Add 的参数而不是这里的。
  // 旧绑定按 (name, shape, numBytes) 传，参数完全对不上。
  void* (*UtilCreateUserBuffer)(void* buffer, size_t bufSize, void* strides,
                                void* encoding) = nullptr;
  void (*IUserBufferDelete)(void* userBuffer) = nullptr;
  // float 编码（Snpe_UserBufferEncodingFloat_Create）：float .dlc 的缓冲用它，
  // 传给 CreateUserBuffer 的 encoding 参数。
  void* (*UserBufferEncodingFloatCreate)() = nullptr;
  void (*UserBufferEncodingFloatDelete)(void* encoding) = nullptr;
  // FloatN 编码（fp16 缓冲）：Snpe_UserBufferEncodingFloatN_Create(bitWidth)。
  // App 的外挂主模型（kata1-tf3 系 .dlc）就是 fp16——没有这个我们的引擎跑不了
  // 它自己的旗舰模型（elementSize=2 的输入输出）。
  void* (*UserBufferEncodingFloatNCreate)(unsigned char bitWidth) = nullptr;
  void (*UserBufferEncodingFloatNDelete)(void* encoding) = nullptr;
  // TF-N 编码（Snpe_UserBufferEncodingTfN_Create(stepFor0, stepSize, bitWidth)）：
  // int8 .dlc 的缓冲用它。语义 real = (code - stepFor0) * stepSize，其中
  // stepFor0 = 码值中代表 0.0 的那个（零点），由属性里的 min/step 推出：
  // min 对应最小码 -128 → stepFor0 = -128 - min/step。
  void* (*UserBufferEncodingTfNCreate)(uint64_t stepFor0, float stepSize,
                                       unsigned char bitWidth) = nullptr;
  void (*UserBufferEncodingTfNDelete)(void* encoding) = nullptr;

  // ---- 用户缓冲（ApplicationBufferMap，float 直填，作为兜底）----
  void* (*ApplicationBufferMapCreate)() = nullptr;
  void (*ApplicationBufferMapDelete)(void* mapHandle) = nullptr;
  void (*ApplicationBufferMapClear)(void* mapHandle) = nullptr;
  // 返回 Snpe_ErrorCode_t（0=成功），不是 bool。
  int (*ApplicationBufferMapAddFloat)(void* mapHandle, const char* name, const float* data,
                                       size_t size) = nullptr;

  // ---- util：Snpe_Util_* ----
  void* (*UtilGetLibraryVersion)() = nullptr;
  const char* (*UtilGetLastError)() = nullptr;
  // Get the numeric error code set by the last SNPE operation (more reliable
  // than UtilGetLastError, which may return an empty string for CAPI errors).
  unsigned int (*ErrorCodeGetLastErrorCode)() = nullptr;
  // 错误串（无参数，返回 const char*）。ErrorCode_* 走的是 CAPI 错误通道，
  // Util_GetLastError 在 CAPI 错误下常返回空串，这个能拿到实际描述。
  const char* (*ErrorCodeGetLastErrorString)() = nullptr;
  const char* (*ErrorCodeGetLastInfoString)() = nullptr;
  bool (*UtilIsRuntimeAvailable)(unsigned int runtime) = nullptr;
  bool (*UtilInitializeLogging)(int level) = nullptr;
  bool (*UtilSetLogLevel)(int level) = nullptr;

  // 跑起来最少需要这些。缺一个就没法工作，直接回落。
  bool ok() const {
    return DlContainerOpen != nullptr && RuntimeListCreate != nullptr &&
           SNPEBuilderCreate != nullptr && SNPEBuilderBuild != nullptr &&
           SNPEExecuteUserBuffers != nullptr && UserBufferMapCreate != nullptr &&
           SNPEBuilderSetRuntimeProcessorOrder != nullptr && UserBufferMapAdd != nullptr &&
           UtilCreateUserBuffer != nullptr && TensorShapeCreateDimsSize != nullptr;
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