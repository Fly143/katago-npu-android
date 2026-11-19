#include "nnhead.h"

#include <cmath>
#include <dirent.h>
#include <fstream>
#include <thread>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <map>

#include <zlib.h>

namespace kago {

namespace {

// ---------------------------------------------------------------------------
// .bin.gz 解析
//
// 语法（官方 python/export_model_pytorch.py 定义）：
//   writeln(x)       -> x + "\n"
//   write_weights(v) -> "@BIN@" + n 个小端 float32 + "\n"
// 注意 "@BIN@" 后面不跟换行，必须按字节匹配，不能按行读。
//
// 层名是 TF 风格，类型由名字后缀和后面的参数行数决定：
//   */norm  -> name, c_in, eps, has_scale, has_bias, 然后 3~4 个浮点块
//   */actv  -> 只有名字
//   其他    -> 后面 6 个整数 = 卷积(dy,dx,ic,oc,dil_y,dil_x)
//              2 个整数 = 全连接(ic,oc)
//              1 个整数 = 偏置(oc)
// ---------------------------------------------------------------------------

struct Cursor {
  const std::string* d;
  size_t p = 0;
  std::string err;

  explicit Cursor(const std::string* data) : d(data) {}

  bool line(std::string* out) {
    size_t e = d->find('\n', p);
    if (e == std::string::npos) return false;
    *out = d->substr(p, e - p);
    p = e + 1;
    return true;
  }

  bool expectBin(size_t n, std::vector<float>* out) {
    if (p + 5 > d->size() || d->compare(p, 5, "@BIN@") != 0) {
      char buf[128];
      snprintf(buf, sizeof(buf), "期望 @BIN@，实际 %s",
               p + 16 <= d->size() ? d->substr(p, 16).c_str() : "<EOF>");
      err = buf;
      return false;
    }
    p += 5;
    if (p + 4 * n > d->size()) {
      err = "浮点块被截断";
      return false;
    }
    out->resize(n);
    if (n > 0) memcpy(out->data(), d->data() + p, 4 * n);
    p += 4 * n;
    if (p >= d->size() || (*d)[p] != '\n') {
      err = "浮点块后缺换行";
      return false;
    }
    p++;
    return true;
  }

  // 读直到 @BIN@ 之前的整数参数行。遇到非数字行则停止且不消费它。
  bool collectNumbers(std::vector<long>* out, size_t* rewindTo) {
    out->clear();
    for (;;) {
      if (p + 5 <= d->size() && d->compare(p, 5, "@BIN@") == 0) return true;
      size_t e = d->find('\n', p);
      if (e == std::string::npos) return false;
      std::string t = d->substr(p, e - p);
      size_t b = t.find_first_not_of(" \t\r");
      size_t q = t.find_last_not_of(" \t\r");
      if (b == std::string::npos) { p = e + 1; continue; }
      t = t.substr(b, q - b + 1);
      char* endp = nullptr;
      long v = strtol(t.c_str(), &endp, 10);
      if (endp == nullptr || *endp != '\0') {
        *rewindTo = e + 1 - (e + 1 - (e - t.size()));  // 回退到这一行开头
        return true;
      }
      out->push_back(v);
      p = e + 1;
    }
  }
};

bool readWholeFile(const std::string& path, std::string* out, std::string* err) {
  // .bin.gz 和 .bin 都支持：先看 gzip 魔数
  FILE* f = fopen(path.c_str(), "rb");
  if (f == nullptr) {
    *err = "打不开文件: " + path;
    return false;
  }
  std::string raw;
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof(buf), f)) > 0) raw.append(buf, n);
  fclose(f);

  if (raw.size() >= 2 && (unsigned char)raw[0] == 0x1f && (unsigned char)raw[1] == 0x8b) {
    gzFile g = gzopen(path.c_str(), "rb");
    if (g == nullptr) {
      *err = "gzopen 失败: " + path;
      return false;
    }
    raw.clear();
    int r;
    while ((r = gzread(g, buf, sizeof(buf))) > 0) raw.append(buf, (size_t)r);
    gzclose(g);
    if (r < 0) {
      *err = "解压失败（文件可能损坏）";
      return false;
    }
  }
  *out = std::move(raw);
  return true;
}

bool parseFloat(std::vector<float>* dst, size_t n, Cursor* c) {
  return c->expectBin(n, dst);
}

}  // namespace

// ---------------------------------------------------------------------------
// 头权重加载
// ---------------------------------------------------------------------------

bool loadNNHeadWeights(const std::string& path, NNHeadWeights* out, std::string* err) {
  std::string raw;
  if (!readWholeFile(path, &raw, err)) return false;

  Cursor c(&raw);
  std::string line;

  // ---- 文本头 ----
  if (!c.line(&line)) { *err = "文件头缺失"; return false; }
  if (!c.line(&line)) { *err = "版本号缺失"; return false; }
  const int version = atoi(line.c_str());
  if (!c.line(&line)) { *err = "输入通道数缺失"; return false; }
  if (!c.line(&line)) { *err = "全局通道数缺失"; return false; }
  if (!c.line(&line) || line != "trunk") { *err = "不是 trunk 开头"; return false; }

  if (!c.line(&line)) { *err = "块数缺失"; return false; }
  const int numBlocks = atoi(line.c_str());
  std::vector<long> dims;
  for (int i = 0; i < 5; i++) {
    if (!c.line(&line)) { *err = "主干维度缺失"; return false; }
    dims.push_back(atoi(line.c_str()));
  }
  // version >= 15 的官方导出会多写 trunk_norm_kind + 5 个预留行，但 BadukAI 的
  // 10008 格式没有这几行。不要按版本猜，直接扫到唯一标记 "ginputw" 为止。
  {
    bool found = false;
    for (int i = 0; i < 32 && c.p < raw.size(); i++) {
      std::string t;
      if (!c.line(&t)) break;
      size_t b = t.find_first_not_of(" \t\r");
      size_t q = t.find_last_not_of(" \t\r");
      if (b == std::string::npos) continue;
      t = t.substr(b, q - b + 1);
      if (t == "ginputw") {
        // 回退到这一行开头，交给下面的 ginputw 分支正常读
        c.p = c.p - (t.size() + 1);
        found = true;
        break;
      }
    }
    if (!found) { *err = "找不到 ginputw 标记"; return false; }
  }
  (void)numBlocks;

  out->cTrunk = (int)dims[0];
  out->epsilon = 1e-20f;

  // 跳过到头部起点：ginputw 与 trunk/norm 属于主干，这里不解析，按语法越过后继续。
  auto skipLayer = [&]() -> bool { return false; };
  (void)skipLayer;

  // ginputw：name + ic, oc + 浮点块
  if (!c.line(&line) || line != "ginputw") { *err = "ginputw 缺失"; return false; }
  if (!c.line(&line)) { *err = "ginputw ic 缺失"; return false; }
  const long gIn = atol(line.c_str());
  if (!c.line(&line)) { *err = "ginputw oc 缺失"; return false; }
  const long gOut = atol(line.c_str());
  {
    if (!parseFloat(&out->gInputW, (size_t)gIn * gOut, &c)) { *err = "ginputw 权重解析失败"; return false; }
    out->hasGInputW = true;
    out->numGlobalFeatures = (int)gIn;
    if (gOut != out->cTrunk) {
      *err = "ginputw 输出通道与 cTrunk 不一致";
      return false;
    }
  }

  // trunk/norm：name, c_in, epsilon, has_scale, has_bias + 3~4 个浮点块
  if (!c.line(&line) || line != "trunk/norm") { *err = "trunk/norm 缺失"; return false; }
  if (!c.line(&line)) { *err = "trunk/norm c_in 缺失"; return false; }
  const long tnC = atol(line.c_str());
  if (!c.line(&line)) { *err = "trunk/norm epsilon 缺失"; return false; }   // 1e-20
  if (!c.line(&line)) { *err = "trunk/norm has_scale 缺失"; return false; }
  const long tnHasScale = atol(line.c_str());
  if (!c.line(&line)) { *err = "trunk/norm has_bias 缺失"; return false; }
  {
    size_t nb = 2;  // mean, std
    if (!c.expectBin((size_t)tnC, &out->trunkMean)) { *err = "trunk/norm mean 解析失败"; return false; }
    if (!c.expectBin((size_t)tnC, &out->trunkStd)) { *err = "trunk/norm std 解析失败"; return false; }
    if (tnHasScale != 0) {
      std::vector<float> g;
      if (!c.expectBin((size_t)tnC, &g)) { *err = "trunk/norm gamma 解析失败"; return false; }
      nb++;
    }
    if (!c.expectBin((size_t)tnC, &out->trunkBeta)) { *err = "trunk/norm beta 解析失败"; return false; }
    nb++;
    out->hasTrunkNorm = (out->trunkMean.size() == (size_t)tnC);
    if (tnC != out->cTrunk) {
      fprintf(stderr, "LiteRT: warning trunk/norm c_in=%ld != cTrunk=%d\n", tnC, out->cTrunk);
    }
  }

  // trunk/actv：只有名字
  if (!c.line(&line) || line != "trunk/actv") { *err = "trunk/actv 缺失"; return false; }

  // ---- 头部各层 ----
  int guard = 0;
  while (c.p < raw.size() && guard++ < 200) {
    size_t nameStart = c.p;
    std::string nm;
    if (!c.line(&nm)) break;
    // 去掉首尾空白
    size_t b = nm.find_first_not_of(" \t\r");
    size_t q = nm.find_last_not_of(" \t\r");
    if (b == std::string::npos) continue;
    nm = nm.substr(b, q - b + 1);
    const size_t afterName = c.p;

    // 参数行
    std::vector<long> nums;
    bool hasParams = false;
    for (;;) {
      if (c.p + 5 <= raw.size() && raw.compare(c.p, 5, "@BIN@") == 0) { hasParams = true; break; }
      size_t e = raw.find('\n', c.p);
      if (e == std::string::npos) break;
      std::string t = raw.substr(c.p, e - c.p);
      size_t bb = t.find_first_not_of(" \t\r");
      if (bb == std::string::npos) { c.p = e + 1; continue; }
      t = t.substr(bb);
      char* endp = nullptr;
      long v = strtol(t.c_str(), &endp, 10);
      if (endp == nullptr || *endp != '\0') { c.p = afterName; break; }  // 不是参数，回退
      nums.push_back(v);
      c.p = e + 1;
    }

    std::vector<float> block;
    if (nm == "policyhead" || nm == "valuehead" || nm.size() == 0) {
      // 纯标记
    }
    else if (nm == "p1/intermediate_conv/w") {
      if (!hasParams || nums.size() != 6 || !parseFloat(&block, (size_t)nums[0]*nums[1]*nums[2]*nums[3], &c)) {
        *err = "p1/intermediate_conv/w 解析失败"; return false;
      }
      out->p1Conv = std::move(block);
      out->cP1 = (int)nums[3];
    }
    else if (nm == "g1/w") {
      if (!hasParams || nums.size() != 6 || !parseFloat(&block, (size_t)nums[0]*nums[1]*nums[2]*nums[3], &c)) {
        *err = "g1/w 解析失败"; return false;
      }
      out->g1Conv = std::move(block);
    }
    else if (nm == "g1/norm" || nm == "p1/norm" || nm == "v1/norm") {
      // BN 的 epsilon 是 "1e-20" 这种浮点串，通用整数收集会在这里中断，
      // 所以 BN 单独按 name, c_in, epsilon, has_scale, has_bias 的顺序读。
      if (!c.line(&line)) { *err = nm + " c_in 缺失"; return false; }
      const long bnC = atol(line.c_str());
      if (!c.line(&line)) { *err = nm + " epsilon 缺失"; return false; }
      if (!c.line(&line)) { *err = nm + " has_scale 缺失"; return false; }
      const long bnHasScale = atol(line.c_str());
      if (!c.line(&line)) { *err = nm + " has_bias 缺失"; return false; }
      std::vector<float> bnMean, bnVar, bnBeta, bnGamma;
      if (!c.expectBin((size_t)bnC, &bnMean)) { *err = nm + " mean 解析失败"; return false; }
      if (!c.expectBin((size_t)bnC, &bnVar)) { *err = nm + " std 解析失败"; return false; }
      if (bnHasScale != 0 && !c.expectBin((size_t)bnC, &bnGamma)) {
        *err = nm + " gamma 解析失败"; return false;
      }
      if (!c.expectBin((size_t)bnC, &bnBeta)) { *err = nm + " beta 解析失败"; return false; }
      if (nm == "g1/norm") {
        out->g1Mean = std::move(bnMean); out->g1Std = std::move(bnVar); out->g1Beta = std::move(bnBeta);
      }
      else if (nm == "p1/norm") {
        out->p1Mean = std::move(bnMean); out->p1Std = std::move(bnVar); out->p1Beta = std::move(bnBeta);
      }
      else {
        out->v1Mean = std::move(bnMean); out->v1Std = std::move(bnVar); out->v1Beta = std::move(bnBeta);
      }
    }
    else if (nm == "matmulg2w") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "matmulg2w 解析失败"; return false;
      }
      out->gpoolToBias = std::move(block);
    }
    else if (nm == "p1/norm") {
      if (!c.expectBin((size_t)nums[0], &out->p1Mean) ||
          !c.expectBin((size_t)nums[0], &out->p1Std) ||
          !c.expectBin((size_t)nums[0], &out->p1Beta)) {
        *err = "p1/norm 解析失败"; return false;
      }
    }
    else if (nm == "p2/w") {
      if (!hasParams || nums.size() != 6 || !parseFloat(&block, (size_t)nums[0]*nums[1]*nums[2]*nums[3], &c)) {
        *err = "p2/w 解析失败"; return false;
      }
      out->p2Conv = std::move(block);
    }
    else if (nm == "matmulpass") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "matmulpass 解析失败"; return false;
      }
      out->gpoolToPass = std::move(block);
      out->numPass = (int)nums[1];
    }
    else if (nm == "v1/w") {
      if (!hasParams || nums.size() != 6 || !parseFloat(&block, (size_t)nums[0]*nums[1]*nums[2]*nums[3], &c)) {
        *err = "v1/w 解析失败"; return false;
      }
      out->v1Conv = std::move(block);
      out->cV1 = (int)nums[3];
    }
    else if (nm == "v1/norm") {
      if (!c.expectBin((size_t)nums[0], &out->v1Mean) ||
          !c.expectBin((size_t)nums[0], &out->v1Std) ||
          !c.expectBin((size_t)nums[0], &out->v1Beta)) {
        *err = "v1/norm 解析失败"; return false;
      }
    }
    else if (nm == "v2/w") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "v2/w 解析失败"; return false;
      }
      out->v2Mul = std::move(block);
      out->cV2 = (int)nums[1];
    }
    else if (nm == "v2/b") {
      if (!hasParams || nums.size() != 1 || !parseFloat(&block, (size_t)nums[0], &c)) {
        *err = "v2/b 解析失败"; return false;
      }
      out->v2Bias = std::move(block);
    }
    else if (nm == "v3/w") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "v3/w 解析失败"; return false;
      }
      out->v3Mul = std::move(block);
      out->numValue = (int)nums[1];
    }
    else if (nm == "v3/b") {
      if (!hasParams || nums.size() != 1 || !parseFloat(&block, (size_t)nums[0], &c)) {
        *err = "v3/b 解析失败"; return false;
      }
      out->v3Bias = std::move(block);
    }
    else if (nm == "sv3/w") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "sv3/w 解析失败"; return false;
      }
      out->sv3Mul = std::move(block);
      out->numScore = (int)nums[1];
    }
    else if (nm == "sv3/b") {
      if (!hasParams || nums.size() != 1 || !parseFloat(&block, (size_t)nums[0], &c)) {
        *err = "sv3/b 解析失败"; return false;
      }
      out->sv3Bias = std::move(block);
    }
    else if (nm == "vownership/w") {
      if (!hasParams || nums.size() != 6 || !parseFloat(&block, (size_t)nums[0]*nums[1]*nums[2]*nums[3], &c)) {
        *err = "vownership/w 解析失败"; return false;
      }
      out->vOwnershipConv = std::move(block);
    }
    else if (nm.size() > 0 && nm[0] != '@') {
      // 未识别的层：按参数个数跳过，保证继续往下走
      size_t cnt = 0;
      if (nums.size() == 6) cnt = (size_t)nums[0]*nums[1]*nums[2]*nums[3];
      else if (nums.size() == 2) cnt = (size_t)nums[0]*nums[1];
      else if (nums.size() == 1) cnt = (size_t)nums[0];
      std::vector<float> tmp;
      if (hasParams && !c.expectBin(cnt, &tmp)) {
        // 跳不过去就当结束，已解析的部分仍可用
        break;
      }
    }
    (void)nameStart;
  }

  out->valid = out->cP1 > 0 && out->cV1 > 0 && out->cV2 > 0 &&
               !out->p1Conv.empty() && !out->g1Conv.empty() &&
               !out->p2Conv.empty() && !out->gpoolToPass.empty() &&
               !out->v1Conv.empty() && !out->v2Mul.empty() &&
               !out->v3Mul.empty() && !out->sv3Mul.empty() &&
               !out->vOwnershipConv.empty();
  if (!out->valid) {
    *err = "头权重不完整（可能不是拆分式模型）";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// 计算
// ---------------------------------------------------------------------------

namespace {

// 头里的激活统一是 ReLU（对照实验已验证 relu/mish/silu/identity 四者，relu 最优，
// 且 eigenbackend.cpp 的 BatchNormLayer 也是 relu）。
inline float actFn(float x) {
  return x > 0.0f ? x : 0.0f;
}

// NHWC: trunk[(y*nnX + x)*C + c]
inline float tk(const float* t, int nnX, int C, int y, int x, int c) {
  return t[((size_t)y * nnX + x) * C + (size_t)c];
}

// 1x1 卷积。输入输出都是【通道优先】[c][y][x]，和 KataGo 的 TENSORMAP4 一致
// （Eigen 列主序，(C, X, Y, N) 里 C 的 stride 最小）。
// 这一点必须和 bnRelu / addNCBias / poolRows* 保持同一套轴序，否则 BN 会把
// 通道维当成空间维来索引，结果看起来"有结构但全错"。
// 权重是文件顺序 (ic, oc)，oc 最快 -> w[ic*outC + oc]。
// 头部并行线程数。
//
// 搜索线程数由 App 界面决定（BadukAI 的 gtp_dynamic.cfg 里 numSearchThreads=8，
// 用户可改），所以这里不写死，按「核数 - 当前在跑的线程数」自适应：
// 头占用的是 NN server 线程，搜索线程在等 NN 时是阻塞的，空出来的核正好给头用。
// 上限 4 —— 实测 SM8550/20b（invoke 已降到 1.5ms 后）：
//   1 线程 85 evals/s，2 线程 99，4 线程 159，6 线程 128，8 线程 108。
// 6/8 变慢是核间争抢 + 降频。KATAGO_HEAD_THREADS 可覆盖。
//
// 读 /proc/self/task/*/stat 的 state 字符（R = 正在跑或可运行）。这是估算，
// 读失败就退化成 hardware_concurrency()/2。
int headNumThreads() {
  static const int n = [] {
    if (const char* e = getenv("KATAGO_HEAD_THREADS")) {
      const int v = atoi(e);
      if (v > 0) return v;
    }
    // 核数的一半，夹在 [2,4]。SM8550（8 核）-> 4，实测最优档：
    // t=8 时 4 线程 159 evals/s（1 线程 85、2 线程 99、6 线程 128、8 线程 108）；
    // t=2 时 4 线程 276 evals/s。搜索线程数由 App 界面决定，这个策略对
    // 2/4/8 三种都落在最优点附近，不需要知道具体值。
    const unsigned hw = std::thread::hardware_concurrency();
    int v = (int)hw / 2;
    if (v < 2) v = 2;
    if (v > 4) v = 4;
    return v;
  }();
  return n;
}

// 1x1 卷积。循环顺序 (ic, oc, p)：内层 p 连续可向量化，输出（48x361=69KB）
// 常驻 L1，输入只流一遍。原来的 (oc, p, ic) 内层按 ic 取数、步长 plane（1444字节），
// 每步跨缓存行，实测比现在慢 8 倍。数值逐位一致：固定 (oc,p) 后仍按 ic 升序累加，
// 初值同为 0。
__attribute__((noinline)) void conv1x1(
  const float* __restrict in, int inC, int nnX, int nnY,
  const std::vector<float>& w, int outC,
  std::vector<float>* out
) {
  const size_t plane = (size_t)nnX * nnY;
  out->assign(plane * (size_t)outC, 0.0f);
  // 按输出通道并行：各 oc 的累加互不相干，并行不改变结果。
  // 固定 oc 后仍按 ic 升序累加、初值同为 0 —— 与串行版逐位一致。
  float* const dstBase = out->data();
  const int nt = headNumThreads();
#pragma omp parallel for schedule(static) num_threads(nt)
  for (int oc = 0; oc < outC; oc++) {
    float* const __restrict d = dstBase + (size_t)oc * plane;
    for (int ic = 0; ic < inC; ic++) {
      const float* const __restrict src = in + (size_t)ic * plane;
      const float wv = w[(size_t)ic * (size_t)outC + (size_t)oc];
      for (size_t p = 0; p < plane; p++) d[p] += src[p] * wv;
    }
  }
}

// BN + ReLU：out = mask ? max(in*scale + bias, 0) : 0
// 文件里的 std 槽位存的是方差；has_scale 为 0 时 scale 视作 1。
void bnRelu(
  std::vector<float>* v, int C, int nnX, int nnY,
  const std::vector<float>& mean,
  const std::vector<float>& var,
  const std::vector<float>& beta,
  const float* mask,
  float epsilon
) {
  std::vector<float> scale(C), bias(C);
  for (int c = 0; c < C; c++) {
    scale[c] = 1.0f / std::sqrt(var[c] + epsilon);
    bias[c] = beta[c] - scale[c] * mean[c];
  }
  const size_t plane = (size_t)nnX * nnY;
  for (int c = 0; c < C; c++) {
    float* p = v->data() + (size_t)c * plane;
    const float s = scale[c], b = bias[c];
    for (size_t i = 0; i < plane; i++) {
      float x = p[i] * s + b;
      p[i] = (mask[i] == 1.0f) ? actFn(x) : 0.0f;
    }
  }
}

// 全局池化，输出 3*C：mean / mean*(√div-14)*0.1 / max(x + mask - 1)
void poolRowsGPool(
  const std::vector<float>& in, int C, int nnX, int nnY,
  const float* mask, float maskSum,
  std::vector<float>* out
) {
  out->assign((size_t)C * 3, 0.0f);
  const float div = maskSum > 0.0f ? maskSum : 1.0f;
  const float sqrtdiv = std::sqrt(div);
  const size_t plane = (size_t)nnX * nnY;
  for (int c = 0; c < C; c++) {
    const float* p = in.data() + (size_t)c * plane;
    float s = 0.0f, m = -1.0f;
    for (size_t i = 0; i < plane; i++) {
      const float x = p[i];
      s += x;
      const float mv = x + (mask[i] - 1.0f);
      if (mv > m) m = mv;
    }
    const float mean = s / div;
    (*out)[c] = mean;
    (*out)[c + C] = mean * (sqrtdiv - 14.0f) * 0.1f;
    (*out)[c + 2 * C] = m;
  }
}

// 全局池化，输出 3*C：mean / mean*(√div-14)*0.1 / mean*((√div-14)²*0.01-0.1)
void poolRowsValueHead(
  const std::vector<float>& in, int C, int nnX, int nnY,
  float maskSum,
  std::vector<float>* out
) {
  out->assign((size_t)C * 3, 0.0f);
  const float div = maskSum > 0.0f ? maskSum : 1.0f;
  const float sqrtdiv = std::sqrt(div);
  const size_t plane = (size_t)nnX * nnY;
  for (int c = 0; c < C; c++) {
    const float* p = in.data() + (size_t)c * plane;
    float s = 0.0f;
    for (size_t i = 0; i < plane; i++) s += p[i];
    const float mean = s / div;
    const float d = sqrtdiv - 14.0f;
    (*out)[c] = mean;
    (*out)[c + C] = mean * d * 0.1f;
    (*out)[c + 2 * C] = mean * (d * d * 0.01f - 0.1f);
  }
}

// out[o] = Σ_i in[i] * w[i*outC + o]
void matmulVec(
  const std::vector<float>& in, int inC,
  const std::vector<float>& w, int outC,
  std::vector<float>* out
) {
  out->assign((size_t)outC, 0.0f);
  for (int o = 0; o < outC; o++) {
    float s = 0.0f;
    for (int i = 0; i < inC; i++) {
      const float wv = w[(size_t)i * outC + o];
      s += in[(size_t)i] * wv;
    }
    (*out)[o] = s;
  }
}

}  // namespace

void computeNNHead(
  const NNHeadWeights& w,
  int nnX, int nnY,
  const float* trunk,
  const float* mask, float maskSum,
  float* policy,
  float* value,
  float* score,
  float* ownership
) {
  const int area = nnX * nnY;
  const int C = w.cTrunk;
  // 缓冲常驻复用，避免每次 eval 重新分配 + 清零。
  static thread_local std::vector<float> p1, g1, gp, g1Bias, v1, vp, v2;

  // 主干末端 BN+激活。
  // .tflite 的输出是最后一个卷积的 bias-add，还没过 trunk/norm + trunk/actv；
  // 头必须吃归一化并激活之后的结果，否则 policy/value 会整体失真（着法会偏向角上）。
  // 主干转换缓冲同样常驻：原来每次 eval 新分配 370KB（超过 mmap 阈值），
  // t 指向全新页、缓存全冷 —— 实测 conv 单次从 0.43ms 掉到 1.8ms。
  static thread_local std::vector<float> trunkBuf;
  const float* t = trunk;
  // 图输出是 NHWC [y][x][C]；头内部统一用通道优先 [c][y][x]，先转一次。
  {
    static thread_local std::vector<float> chw;
    chw.resize((size_t)area * (size_t)C);
    for (int y = 0; y < nnY; y++) {
      for (int x = 0; x < nnX; x++) {
        const float* src = trunk + ((size_t)y * nnX + x) * (size_t)C;
        for (int c = 0; c < C; c++) chw[(size_t)c * area + (size_t)y * nnX + x] = src[c];
      }
    }
    trunkBuf.swap(chw);
    t = trunkBuf.data();
  }
  if (w.hasTrunkNorm && w.trunkMean.size() == (size_t)C) {
    bnRelu(&trunkBuf, C, nnX, nnY, w.trunkMean, w.trunkStd, w.trunkBeta, mask, w.epsilon);
    t = trunkBuf.data();
  }

  // ---- policy head ----
  conv1x1(t, C, nnX, nnY, w.p1Conv, w.cP1, &p1);
  conv1x1(t, C, nnX, nnY, w.g1Conv, w.cP1, &g1);
  bnRelu(&g1, w.cP1, nnX, nnY, w.g1Mean, w.g1Std, w.g1Beta, mask, w.epsilon);
  poolRowsGPool(g1, w.cP1, nnX, nnY, mask, maskSum, &gp);
  matmulVec(gp, w.cP1 * 3, w.gpoolToBias, w.cP1, &g1Bias);
  // p1 += g1Bias（在空间维上广播）
  {
    const size_t plane = (size_t)area;
    for (int c = 0; c < w.cP1; c++) {
      float* p = p1.data() + (size_t)c * plane;
      const float b = g1Bias[(size_t)c];
      for (size_t i = 0; i < plane; i++) p[i] += b;
    }
  }
  bnRelu(&p1, w.cP1, nnX, nnY, w.p1Mean, w.p1Std, w.p1Beta, mask, w.epsilon);
  {
    std::vector<float> pol;
    conv1x1(p1.data(), w.cP1, nnX, nnY, w.p2Conv, 1, &pol);
    for (int i = 0; i < area; i++) policy[i] = pol[(size_t)i];
    std::vector<float> passLogit;
    matmulVec(gp, w.cP1 * 3, w.gpoolToPass, 1, &passLogit);
    policy[area] = passLogit[0];
  }

  // ---- value head ----
  conv1x1(t, C, nnX, nnY, w.v1Conv, w.cV1, &v1);
  bnRelu(&v1, w.cV1, nnX, nnY, w.v1Mean, w.v1Std, w.v1Beta, mask, w.epsilon);
  poolRowsValueHead(v1, w.cV1, nnX, nnY, maskSum, &vp);
  matmulVec(vp, w.cV1 * 3, w.v2Mul, w.cV2, &v2);
  for (int i = 0; i < w.cV2; i++) v2[(size_t)i] += w.v2Bias[(size_t)i];
  for (int i = 0; i < w.cV2; i++) v2[(size_t)i] = actFn(v2[(size_t)i]);

  {
    std::vector<float> val;
    matmulVec(v2, w.cV2, w.v3Mul, w.numValue, &val);
    for (int i = 0; i < w.numValue && i < 3; i++) value[i] = val[(size_t)i] + w.v3Bias[(size_t)i];
  }
  {
    std::vector<float> sv;
    matmulVec(v2, w.cV2, w.sv3Mul, w.numScore, &sv);
    // ABI 里 SCORE 有 6 个 float；模型只有 4 个通道时后 2 个填 0
    for (int i = 0; i < 6; i++) {
      score[i] = (i < w.numScore) ? (sv[(size_t)i] + w.sv3Bias[(size_t)i]) : 0.0f;
    }
  }
  {
    std::vector<float> own;
    conv1x1(v1.data(), w.cV1, nnX, nnY, w.vOwnershipConv, 1, &own);
    for (int i = 0; i < area; i++) ownership[i] = own[(size_t)i];
  }

  // 调试：把中间量落盘，和 PC 上的 Python 复现逐段对比
  if (const char* dbg = getenv("KATAGO_HEAD_DBG")) {
    if (FILE* fp = fopen(dbg, "wb")) {
      auto put = [&](const char* tag, const std::vector<float>& v) {
        char hdr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        strncpy(hdr, tag, 7);
        fwrite(hdr, 1, 8, fp);
        int64_t n = (int64_t)v.size();
        fwrite(&n, sizeof(int64_t), 1, fp);
        if (n > 0) fwrite(v.data(), sizeof(float), (size_t)n, fp);
      };
      put("T", trunkBuf);
      put("P1", p1);
      put("G1", g1);
      put("GP", gp);
      put("V1", v1);
      put("VP", vp);
      std::vector<float> polv(policy, policy + area + 1);
      put("POL", polv);
      fclose(fp);
    }
  }
  (void)tk;
}

std::string describeNNHead(const NNHeadWeights& w) {
  char buf[512];
  snprintf(buf, sizeof(buf),
           "cTrunk=%d cP1=%d cV1=%d cV2=%d numValue=%d numScore=%d numPass=%d "
           "p1Conv=%zu g1Conv=%zu p2Conv=%zu v1Conv=%zu v2Mul=%zu v3Mul=%zu sv3Mul=%zu vOwn=%zu",
           w.cTrunk, w.cP1, w.cV1, w.cV2, w.numValue, w.numScore, w.numPass,
           w.p1Conv.size(), w.g1Conv.size(), w.p2Conv.size(), w.v1Conv.size(),
           w.v2Mul.size(), w.v3Mul.size(), w.sv3Mul.size(), w.vOwnershipConv.size());
  return std::string(buf);
}

// 全局特征通路：out[oc] = Σ_i global[i] * gInputW[i*cTrunk + oc]
// 对应 eigenbackend.cpp 的 initialMatMul.apply(inputGlobal, &inputMatMulOut) +
// addNCBiasInplace(&trunkScratch, &inputMatMulOut)。
bool computeGlobalEmbedding(
  const NNHeadWeights& w,
  const float* globalFeatures, int nGlobal,
  std::vector<float>* out,
  std::string* err
) {
  if (!w.hasGInputW || w.gInputW.empty()) {
    *err = "模型没有 ginputw，无法算全局嵌入";
    return false;
  }
  if (nGlobal != w.numGlobalFeatures) {
    *err = "全局特征数不匹配: 图给 " + std::to_string(nGlobal) +
           " 个, ginputw 要 " + std::to_string(w.numGlobalFeatures) + " 个";
    return false;
  }
  const int C = w.cTrunk;
  out->assign((size_t)C, 0.0f);
  for (int oc = 0; oc < C; oc++) {
    float s = 0.0f;
    for (int i = 0; i < nGlobal; i++) {
      s += globalFeatures[i] * w.gInputW[(size_t)i * C + (size_t)oc];
    }
    (*out)[(size_t)oc] = s;
  }
  return true;
}

}  // namespace kago
