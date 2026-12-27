#include <arm_neon.h>
#include "nnhead.h"

#include <atomic>
#include <cmath>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <dirent.h>
#include <fstream>
#include <thread>
#include <condition_variable>
#include <mutex>
#include <vector>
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
    if (p + 5 <= d->size() && d->compare(p, 5, "@BIN@") == 0) {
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
    // 老 .txt.gz 模型（b10/b15 等）的权重是文本浮点：一行或多行空格分隔的数字，
    // 没有 @BIN@ 标记。逐行收集，正好凑够 n 个才接受；遇到非数字行不消费。
    {
      std::vector<float> vals;
      size_t q = p;
      while (vals.size() < n) {
        size_t e = d->find('\n', q);
        if (e == std::string::npos) break;
        std::istringstream ss(d->substr(q, e - q));
        float v;
        const size_t before = vals.size();
        while (ss >> v) vals.push_back(v);
        if (vals.size() == before) break;
        q = e + 1;
      }
      if (vals.size() == n) {
        *out = std::move(vals);
        p = q;
        return true;
      }
    }
    char buf[128];
    snprintf(buf, sizeof(buf), "期望 @BIN@，实际 %s",
             p + 16 <= d->size() ? d->substr(p, 16).c_str() : "<EOF>");
    err = buf;
    return false;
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

// nbt（b18/b28，version 14）的层名与标准 KataGo 格式不同，但头部架构完全一致，
// 只是名字换了。这里做一次映射，下面的分派逻辑就能原样复用。
static std::string mapLayerName(const std::string& nm) {
  static const std::pair<const char*, const char*> kAlias[] = {
      {"model.norm_trunkfinal", "trunk/norm"},
      {"model.act_trunkfinal", "trunk/actv"},
      {"model.policy_head.conv1p", "p1/intermediate_conv/w"},
      {"model.policy_head.conv1g", "g1/w"},
      {"model.policy_head.biasg", "g1/norm"},
      {"model.policy_head.linear_g", "matmulg2w"},
      {"model.policy_head.bias2", "p1/norm"},
      {"model.policy_head.conv2p", "p2/w"},
      {"model.policy_head.linear_pass", "matmulpass"},
      {"model.policy_head.linear_pass_bias", "matmulpasb"},
      {"model.policy_head.linear_pass2", "matmulpass2"},
      {"model.value_head.conv1", "v1/w"},
      {"model.value_head.bias1", "v1/norm"},
      {"model.value_head.linear2", "v2/w"},
      {"model.value_head.bias2", "v2/b"},
      {"model.value_head.linear_valuehead", "v3/w"},
      {"model.value_head.bias_valuehead", "v3/b"},
      {"model.value_head.linear_miscvaluehead", "sv3/w"},
      {"model.value_head.bias_miscvaluehead", "sv3/b"},
      {"model.value_head.conv_ownership", "vownership/w"},
  };
  for (const auto& a : kAlias) {
    if (nm == a.first) return a.second;
  }
  return nm;
}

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
  // 找头部起点。标准格式在 dims 之后紧跟 ginputw；nbt（b18/b28）没有 ginputw，
  // 头部直接接在主干块之后、以 model.norm_trunkfinal 起头（可能离 dims 很远，
  // 因为主干块夹在中间），所以按**字节**扫、取先出现的那个，不再限制 32 行。
  bool haveGInputW = false;
  {
    // c.line() 已经越过了行尾的换行，所以这里搜**不带前导换行**的标记，找到后
    // 再回退到行首。带 \n 的写法会因为搜索起点已在标记上而永远找不到。
    auto findLine = [&](const char* tok) -> size_t {
      const size_t at = raw.find(tok, c.p);
      if (at == std::string::npos) return at;
      size_t ls = at;
      while (ls > 0 && raw[ls - 1] != '\n') ls--;
      return ls;
    };
    const size_t gAt = findLine("ginputw");
    const size_t nAt = findLine("trunk/norm");
    const size_t mAt = findLine("model.norm_trunkfinal");
    size_t normAt = std::string::npos;
    if (nAt != std::string::npos) normAt = nAt;
    if (mAt != std::string::npos && (normAt == std::string::npos || mAt < normAt))
      normAt = mAt;
    if (gAt != std::string::npos && (normAt == std::string::npos || gAt < normAt)) {
      c.p = gAt;                // 站在 "ginputw" 行首
      haveGInputW = true;
    } else if (normAt != std::string::npos) {
      c.p = normAt;             // 站在 trunk/norm（或其别名）行首
      haveGInputW = false;
    } else {
      *err = "找不到 ginputw / trunk/norm 标记";
      return false;
    }
  }
  (void)numBlocks;

  out->cTrunk = (int)dims[0];
  out->epsilon = 1e-20f;

  // 跳过到头部起点：ginputw 与 trunk/norm 属于主干，这里不解析，按语法越过后继续。
  auto skipLayer = [&]() -> bool { return false; };
  (void)skipLayer;

  // ginputw：name + ic, oc + 浮点块。nbt 格式没有这一块（主干内部自己做全局
  // 投影），跳过即可：拆分模式下 gEmbedInputIdx=-1，computeGlobalEmbedding
  // 根本不会被调用，gInputW 用不上。
  if (haveGInputW) {
    if (!c.line(&line) || line != "ginputw") { *err = "ginputw 缺失"; return false; }
    if (!c.line(&line)) { *err = "ginputw ic 缺失"; return false; }
    const long gIn = atol(line.c_str());
    if (!c.line(&line)) { *err = "ginputw oc 缺失"; return false; }
    const long gOut = atol(line.c_str());
    if (!parseFloat(&out->gInputW, (size_t)gIn * gOut, &c)) {
      *err = "ginputw 权重解析失败";
      return false;
    }
    out->hasGInputW = true;
    out->numGlobalFeatures = (int)gIn;
    if (gOut != out->cTrunk) {
      *err = "ginputw 输出通道与 cTrunk 不一致";
      return false;
    }
  }

  // trunk/norm：name, c_in, epsilon, has_scale, has_bias + 3~4 个浮点块
  if (!c.line(&line) ||
      (line != "trunk/norm" && line != "model.norm_trunkfinal")) {
    *err = "trunk/norm 缺失: " + line;
    return false;
  }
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
  if (!c.line(&line) ||
      (line != "trunk/actv" && line != "model.act_trunkfinal")) {
    *err = "trunk/actv 缺失: " + line;
    return false;
  }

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
    // nbt 层名 -> 标准层名（见 mapLayerName）
    nm = mapLayerName(nm);
    // 存根尾部的 SNPE_OUTPUT_LAYERS=... 声明只给 SNPE 后端用（split/tap 切分的
    // 输出层名），头部权重解析到这里就结束。
    if (nm.rfind("SNPE_OUTPUT_LAYERS", 0) == 0) break;
    // ACTIVATION_MISH 是标记行（无参数），下面的分派会把它当普通标记跳过；
    // 这里先记下来，bnRelu 据此用 MISH 而不是 ReLU。
    if (nm == "ACTIVATION_MISH") out->useMish = true;
    // TAP_POST_ACT: the tap tensors are already activated in-graph, so the tail
    // must not apply the activation again (see NNHeadWeights::tapPostAct).
    if (nm == "TAP_POST_ACT") out->tapPostAct = true;
    // TAP_POST_ACT=p,g,v -- per-tap variant (official b18 activates g and v
    // in-graph but leaves p pre-activation).
    if (nm.rfind("TAP_POST_ACT=", 0) == 0) {
      const std::string v = nm.substr(13);
      if (v.find('p') != std::string::npos) out->tapPPostAct = true;
      if (v.find('g') != std::string::npos) out->tapGPostAct = true;
      if (v.find('v') != std::string::npos) out->tapVPostAct = true;
      fprintf(stderr, "SNPE: TAP_POST_ACT parsed '%s' -> p=%d g=%d v=%d\n",
              v.c_str(), (int)out->tapPPostAct, (int)out->tapGPostAct,
              (int)out->tapVPostAct);
    }
    // TAP_POST_NORM=v -- tap 已经过了 BN、但还没过激活。CPU 尾只需 mish + mask，
    // 不能再做一次 BN（那会把 CLE 的增益当成真实偏移）。见 tapVPostNorm。
    if (nm.rfind("TAP_POST_NORM=", 0) == 0) {
      const std::string v = nm.substr(14);
      if (v.find('p') != std::string::npos) out->tapPPostNorm = true;
      if (v.find('g') != std::string::npos) out->tapGPostNorm = true;
      if (v.find('v') != std::string::npos) out->tapVPostNorm = true;
      fprintf(stderr, "SNPE: TAP_POST_NORM parsed '%s' -> p=%d g=%d v=%d\n",
              v.c_str(), (int)out->tapPPostNorm, (int)out->tapGPostNorm,
              (int)out->tapVPostNorm);
    }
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
      if (endp == nullptr || *endp != '\0') {
        // 不是整数参数行。浮点行（老 .txt.gz 权重，可能每行只有一个数）停在原地
        // 交给 parseFloat；不是浮点（下一层的名字）才回退，原逻辑不变。
        std::istringstream fs(t);
        float fv;
        int nf = 0;
        while (fs >> fv) nf++;
        if (nf == 0) c.p = afterName;
        break;
      }
      nums.push_back(v);
      c.p = e + 1;
    }
    if (!hasParams) {
      // 文本权重（老 .txt.gz 格式）没有 @BIN@ 标记：下一行如果是浮点数，
      // 就当参数块存在，具体个数交给下面的 parseFloat 校验。
      size_t e = raw.find('\n', c.p);
      std::istringstream ss(raw.substr(c.p, e == std::string::npos ? std::string::npos : e - c.p));
      float v;
      int nf = 0;
      while (ss >> v) nf++;
      if (nf > 0) hasParams = true;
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
      c.p = afterName;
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
    // modelVersion >= 15（b28）的 pass 支路是两层，b18 没有这两层。
    else if (nm == "matmulpasb") {
      if (!hasParams || nums.size() != 1 || !parseFloat(&block, (size_t)nums[0], &c)) {
        *err = "matmulpasb 解析失败"; return false;
      }
      out->gpoolToPassBias = std::move(block);
    }
    else if (nm == "matmulpass2") {
      if (!hasParams || nums.size() != 2 || !parseFloat(&block, (size_t)nums[0]*nums[1], &c)) {
        *err = "matmulpass2 解析失败"; return false;
      }
      out->gpoolToPass2 = std::move(block);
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
// OpenMP 调优：必须在第一个 parallel region 之前设置，之后设置无效。
//
// 实测（20b / SM8550 / 锁频 / t=8 / 3 次取中位数）：
//   默认                    192 evals/s
//   OMP_WAIT_POLICY=active  226 evals/s   (+18%)
// 默认 passive 时工作线程在栅栏处睡眠，每次 parallel region 都要 futex 唤醒；
// 头在 t=1 是 0.53ms、t=8 退化到 2.85ms（5.4 倍）就出在这里。
// active 让它们在栅栏处自旋，配合 omp_set_dynamic(0) 禁止运行时改线程数。
//
// 放代码里而不是靠环境变量：环境变量只在命令行测试里生效，App 里没机会设。
static const bool kOmpTuned = []{
#ifdef _OPENMP
  omp_set_dynamic(0);
#endif
  setenv("OMP_WAIT_POLICY", "active", 0);   // 0 = 不覆盖用户已有设置
  setenv("OMP_PROC_BIND", "spread", 0);
  return true;
}();

int headNumThreads() {
  static const int n = [] {
    if (const char* e = getenv("KATAGO_HEAD_THREADS")) {
      const int v = atoi(e);
      if (v > 0) return v;
    }
    // 默认 1，不是「核数/2」。
    //
    // runMutex 把 input→invoke→read→head 整段串行，同一时刻只有一个线程
    // 在算头，OpenMP 在这里没有可 exploiting 的并行度，多开的线程只在栅栏上
    // 自旋。19x19 的头本身太小，同步开销盖过并行收益。
    //
    // 实测（20b / SM8550 / 锁频 / 100 次迭代取中位）：
    //   单 NN 线程:  1 线程 721 evals/s (head 0.57ms)
    //                2 线程 640 (0.70ms)
    //                4 线程 600 (0.78ms)   ← 旧默认，最差
    //                6 线程 635 (0.68ms)
    //                8 线程 624 (0.71ms)
    //   多 NN 线程:  1 线程 741 evals/s
    //                2 线程 623
    //                4 线程 644            ← 旧默认
    // 1 线程在两种配置下都赢 15-20%。旧注释里「4 线程最优（t=8 时 159
    // evals/s）」是 invoke 还在 1.5ms 时代的数，已经不成立。
    //
    // 若将来把 runMutex 收窄、让多个头并行，这个值需要重新测。
    return 1;
  }();
  return n;
}

// 1x1 卷积。循环顺序 (ic, oc, p)：内层 p 连续可向量化，输出（48x361=69KB）
// 常驻 L1，输入只流一遍。原来的 (oc, p, ic) 内层按 ic 取数、步长 plane（1444字节），
// 每步跨缓存行，实测比现在慢 8 倍。数值逐位一致：固定 (oc,p) 后仍按 ic 升序累加，
// 初值同为 0。
namespace {

// 一次 1x1 卷积的参数。放成结构体是因为常驻线程池的 worker 只拿到 job 指针 +
// block 下标，不能用 std::function（每次调用都要分配，开销比算还贵）。
struct ConvJob {
  const float* in;
  int inC;
  const float* w;
  int outC;
  float* dst;
  size_t plane;
  int nblk;      // outC / 8
  int oc0Base;   // 输出通道起点（= blk*8）
  // 权重的存储步长 = 文件里每个输入通道占多少个输出通道。调用方只取 base 通道
  // （outC=1）时它仍可能是 2（b18 的 p2/w / matmulpass 存了 base+optimism 两路），
  // 用 outC 当步长会隔一个读一个，取到完全错误的权重。
  int wStride = 0;   // 0 = 用 outC
  int stride() const { return wStride > 0 ? wStride : outC; }
};

// 8 个输出通道 × 8 个 p，16 个累加器常驻寄存器 —— 结构照抄反汇编出来的原版
// 内核（libkatago_without_snpe.so 0x1248b4 起）：
//     movi v1.2d,#0 ... movi v16.2d,#0      ; 8 个累加器清零
// loop: ldp q18,q19,[x3]                    ; 8 个 p
//     fmla v1.4s,v18.4s,v17.s[0] ...        ; 8 条 fmla + 8 条（p[4..7]）
//     add x9,x9,#8; cmp x9,x28; b.ne loop
// 全库有 1079 条 fmla .4s。之前只做 4 oc（8 个累加器），输入要重读两遍、
// ILP 少一半，所以只有原版一半速度。
//
// 数值与标量版一致：固定 (oc,p) 后按 ic 升序累加、初值同为 0。
inline void conv1x1Block(const ConvJob& j, int blk) {
  const int oc0 = j.oc0Base + blk * 8;
  const size_t plane = j.plane;
  float* const __restrict d0 = j.dst + (size_t)(oc0 + 0) * plane;
  float* const __restrict d1 = j.dst + (size_t)(oc0 + 1) * plane;
  float* const __restrict d2 = j.dst + (size_t)(oc0 + 2) * plane;
  float* const __restrict d3 = j.dst + (size_t)(oc0 + 3) * plane;
  float* const __restrict d4 = j.dst + (size_t)(oc0 + 4) * plane;
  float* const __restrict d5 = j.dst + (size_t)(oc0 + 5) * plane;
  float* const __restrict d6 = j.dst + (size_t)(oc0 + 6) * plane;
  float* const __restrict d7 = j.dst + (size_t)(oc0 + 7) * plane;
  size_t p = 0;
  for (; p + 8 <= plane; p += 8) {
    float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f);
    float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f);
    float32x4_t a20 = vdupq_n_f32(0.0f), a21 = vdupq_n_f32(0.0f);
    float32x4_t a30 = vdupq_n_f32(0.0f), a31 = vdupq_n_f32(0.0f);
    float32x4_t a40 = vdupq_n_f32(0.0f), a41 = vdupq_n_f32(0.0f);
    float32x4_t a50 = vdupq_n_f32(0.0f), a51 = vdupq_n_f32(0.0f);
    float32x4_t a60 = vdupq_n_f32(0.0f), a61 = vdupq_n_f32(0.0f);
    float32x4_t a70 = vdupq_n_f32(0.0f), a71 = vdupq_n_f32(0.0f);
    for (int ic = 0; ic < j.inC; ic++) {
      const float* const __restrict sp = j.in + (size_t)ic * plane + p;
      const float* const __restrict wr = j.w + (size_t)ic * (size_t)j.stride() + oc0;
      __builtin_prefetch(sp + 64, 0, 1);
      const float32x4_t wu = vld1q_f32(wr + 0);
      const float32x4_t wv = vld1q_f32(wr + 4);
      const float32x4_t w0 = vdupq_laneq_f32(wu, 0);
      const float32x4_t w1 = vdupq_laneq_f32(wu, 1);
      const float32x4_t w2 = vdupq_laneq_f32(wu, 2);
      const float32x4_t w3 = vdupq_laneq_f32(wu, 3);
      const float32x4_t w4 = vdupq_laneq_f32(wv, 0);
      const float32x4_t w5 = vdupq_laneq_f32(wv, 1);
      const float32x4_t w6 = vdupq_laneq_f32(wv, 2);
      const float32x4_t w7 = vdupq_laneq_f32(wv, 3);
      const float32x4_t s0 = vld1q_f32(sp + 0);
      const float32x4_t s1 = vld1q_f32(sp + 4);
      a00 = vfmaq_f32(a00, w0, s0); a01 = vfmaq_f32(a01, w0, s1);
      a10 = vfmaq_f32(a10, w1, s0); a11 = vfmaq_f32(a11, w1, s1);
      a20 = vfmaq_f32(a20, w2, s0); a21 = vfmaq_f32(a21, w2, s1);
      a30 = vfmaq_f32(a30, w3, s0); a31 = vfmaq_f32(a31, w3, s1);
      a40 = vfmaq_f32(a40, w4, s0); a41 = vfmaq_f32(a41, w4, s1);
      a50 = vfmaq_f32(a50, w5, s0); a51 = vfmaq_f32(a51, w5, s1);
      a60 = vfmaq_f32(a60, w6, s0); a61 = vfmaq_f32(a61, w6, s1);
      a70 = vfmaq_f32(a70, w7, s0); a71 = vfmaq_f32(a71, w7, s1);
    }
    vst1q_f32(d0 + p, a00);     vst1q_f32(d0 + p + 4, a01);
    vst1q_f32(d1 + p, a10);     vst1q_f32(d1 + p + 4, a11);
    vst1q_f32(d2 + p, a20);     vst1q_f32(d2 + p + 4, a21);
    vst1q_f32(d3 + p, a30);     vst1q_f32(d3 + p + 4, a31);
    vst1q_f32(d4 + p, a40);     vst1q_f32(d4 + p + 4, a41);
    vst1q_f32(d5 + p, a50);     vst1q_f32(d5 + p + 4, a51);
    vst1q_f32(d6 + p, a60);     vst1q_f32(d6 + p + 4, a61);
    vst1q_f32(d7 + p, a70);     vst1q_f32(d7 + p + 4, a71);
  }
  for (; p < plane; p++) {
    for (int ic = 0; ic < j.inC; ic++) {
      const float* const __restrict sp = j.in + (size_t)ic * plane;
      const float* const __restrict wr = j.w + (size_t)ic * (size_t)j.stride() + oc0;
      const float s = sp[p];
      d0[p] += s * wr[0]; d1[p] += s * wr[1];
      d2[p] += s * wr[2]; d3[p] += s * wr[3];
      d4[p] += s * wr[4]; d5[p] += s * wr[5];
      d6[p] += s * wr[6]; d7[p] += s * wr[7];
    }
  }
}

// 头的常驻线程池。
//
// 为什么不用 OpenMP：#pragma omp parallel for 每次调用都要新建/拆掉一个线程小队，
// 每次 parallel region 都要 futex 唤醒 2-4 个线程。8 个搜索线程在旁边抢核时
// 这个开销被放大 —— 实测同一份内核 t=1 是 0.53ms、t=8 退化到 2.68~3.64ms（5-6 倍）。
// 换成 active 自旋等待只回收 7.5%，说明问题在反复建拆而不是等待策略。
// 原版引擎 27 个线程、t=8 不退化，就是这个池子的做法。
//
// 正确性：job 指针只在持锁时读写；worker 抢 job 前先记 seen=gen，
// 用 gen 变化而不是 bool 标志避免丢失唤醒；调用线程自己也干 id 0 那份活；
// 收尾用 remaining 计数，worker 减到 0 才 notify cvDone。
class HeadPool {
 public:
  HeadPool() = default;
  ~HeadPool() { stopWorkers(); }

  void run(const ConvJob& j, int n) {
    const int nblk = j.nblk;
    if (n <= 1 || nblk <= 1) {
      for (int b = 0; b < nblk; b++) conv1x1Block(j, b);
      return;
    }
    // 多线程路径用的是**单一 job 槽位**（job_/nth_/remaining_ 共享），两个调用
    // 线程并发进入会互相覆盖 job_ 指针和 remaining_ 计数，cvDone_ 就永远等不到
    // —— 这就是「把 runMutex 收窄后挂死 120s」的真正机制，不是 QNN 的问题。
    //
    // runMutex 收窄之后多个 NN 线程会同时算头，这里必须自己串行化。
    // n<=1 的内联路径不碰池子，不需要这把锁（也是当前默认）。
    std::lock_guard<std::mutex> concurrentLock(concurrentMtx_);
    ensure(n);
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &j;
      nth_ = n;
      remaining_ = n - 1;
      gen_++;
    }
    cvStart_.notify_all();
    // 调用线程当 id 0，也参与计算
    for (int b = 0; b < nblk; b += n) conv1x1Block(j, b);
    std::unique_lock<std::mutex> lk(mu_);
    cvDone_.wait(lk, [this]{ return remaining_ == 0; });
    job_ = nullptr;
  }

 private:
  void stopWorkers() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (workers_.empty()) return;
      stop_ = true;
    }
    cvStart_.notify_all();
    for (std::thread& t : workers_) if (t.joinable()) t.join();
    workers_.clear();
    stop_ = false;
  }

  void ensure(int n) {
    if ((int)workers_.size() == n - 1) return;
    stopWorkers();
    workers_.reserve((size_t)(n - 1));
    for (int i = 1; i < n; i++) {
      workers_.emplace_back([this, i]{ workerMain(i); });
    }
  }

  void workerMain(int id) {
    unsigned long long seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cvStart_.wait(lk, [this, &seen]{ return stop_ || gen_ != seen; });
      if (stop_) return;
      seen = gen_;
      const ConvJob* j = job_;
      const int nth = nth_;
      lk.unlock();
      if (j != nullptr) {
        for (int b = id; b < j->nblk; b += nth) conv1x1Block(*j, b);
      }
      lk.lock();
      if (--remaining_ == 0) cvDone_.notify_one();
    }
  }

  std::mutex mu_;
  // 串行化多线程 run()：池子只有单个 job 槽位，不允许两个调用同时用。
  std::mutex concurrentMtx_;
  std::condition_variable cvStart_;
  std::condition_variable cvDone_;
  const ConvJob* job_ = nullptr;
  unsigned long long gen_ = 0;
  int nth_ = 1;
  int remaining_ = 0;
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

HeadPool g_headPool;

}  // namespace

__attribute__((noinline)) void conv1x1(
  const float* __restrict in, int inC, int nnX, int nnY,
  const std::vector<float>& w, int outC,
  std::vector<float>* out
) {
  const size_t plane = (size_t)nnX * nnY;
  if (getenv("KATAGO_HEAD_DEBUG") != nullptr) {
    static int dbgCalls = 0;
    static double dbgMacs = 0.0;
    const double m = (double)inC * (double)outC * (double)plane;
    dbgCalls++;
    dbgMacs += m;
    fprintf(stderr, "HEADDBG call=%d inC=%d outC=%d plane=%d macs=%.0f totalMacs=%.0f\n",
            dbgCalls, inC, outC, (int)plane, m, dbgMacs);
  }
  out->assign(plane * (size_t)outC, 0.0f);
  float* const dstBase = out->data();

  ConvJob j;
  j.in = in; j.inC = inC; j.w = w.data(); j.outC = outC;
  j.dst = dstBase; j.plane = plane; j.nblk = outC / 8; j.oc0Base = 0;
  // 存储步长：w 是 [inC][storedOutC]，调用方只要 base 通道时 storedOutC 可能 > outC。
  // 只在权重的存储通道数与调用方要的 outC 不同时才覆盖（例如 b18 的 p2/w 存了
  // base+optimism 两路、调用方只要 base）。方阵情形 size==inC*outC，公式恒得 1，
  // 那会把正常的步长 outC 也破坏掉——所以默认必须留 0（即用 outC）。
  j.wStride = (inC > 0 && outC > 0 && w.size() != (size_t)(inC * outC) &&
               (w.size() % (size_t)(inC * outC)) == 0)
                  ? (int)(w.size() / (size_t)(inC * outC))
                  : 0;
  g_headPool.run(j, headNumThreads());

  // 尾部不足 8 个输出通道（outC=1 的 policy/ownership 走这里），单线程标量
  const int wStride = j.stride();
  for (int oc = (outC / 8) * 8; oc < outC; oc++) {
    float* const __restrict d = dstBase + (size_t)oc * plane;
    for (int ic = 0; ic < inC; ic++) {
      const float* const __restrict sp = in + (size_t)ic * plane;
      const float wv = w[(size_t)ic * (size_t)wStride + (size_t)oc];
      for (size_t p = 0; p < plane; p++) d[p] += sp[p] * wv;
    }
  }
}

// BN + ReLU：out = mask ? max(in*scale + bias, 0) : 0
// 文件里的 std 槽位存的是方差；has_scale 为 0 时 scale 视作 1。
// MISH(x) = x * tanh(softplus(x))，softplus 用稳定的写法。
// nbt 模型（b18/b28）的主干末端与各头的激活都是它，不是 ReLU。
//
// 性能：mishScalar 每次调用含 exp/log1p/tanh 三个超越函数；tap 模式每 eval
// 要跑 ~7 万次（actMask + 3×bnRelu + v2），是 pack 段（CPU 头部）的主要开销。
// 改为 LUT 线性插值（8192 段，[-28,28]），域外走原式；插值误差 ~1e-6，远低于
// int8 噪声，精度不受影响。实测省掉每个元素 ~40 周期的超越函数。
static inline float mishScalarExact(float x) {
  const float sp = (x > 0.0f ? x : 0.0f) + std::log1p(std::exp(-std::fabs(x)));
  return x * std::tanh(sp);
}

struct MishLut {
  static constexpr int N = 8192;
  static constexpr float LO = -28.0f;
  static constexpr float HI = 28.0f;
  float v[N + 1];
  MishLut() {
    const float step = (HI - LO) / (float)N;
    for (int i = 0; i <= N; i++)
      v[i] = mishScalarExact(LO + step * (float)i);
  }
};
static inline const MishLut& mishLut() {
  static thread_local MishLut lut;
  return lut;
}
static inline float mishScalar(float x) {
  if (x <= MishLut::LO || x >= MishLut::HI)
    return mishScalarExact(x);
  const MishLut& lut = mishLut();
  const float t = (x - MishLut::LO) * ((float)MishLut::N / (MishLut::HI - MishLut::LO));
  const int i = (int)t;
  const float f = t - (float)i;
  return lut.v[i] + f * (lut.v[i + 1] - lut.v[i]);
}

void bnRelu(
  std::vector<float>* v, int C, int nnX, int nnY,
  const std::vector<float>& mean,
  const std::vector<float>& var,
  const std::vector<float>& beta,
  const float* mask,
  float epsilon,
  bool mish = false,
  bool noAct = false
) {
  // 每 eval 调 3 次；原来每次都 new 两个 vector（malloc + 清零），实测占头部
  // 时间的可观测一截。改常驻缓冲，只重算系数，不分配。
  static thread_local std::vector<float> scale, bias;
  if (scale.size() != (size_t)C) { scale.resize((size_t)C); bias.resize((size_t)C); }
  for (int c = 0; c < C; c++) {
    scale[c] = 1.0f / std::sqrt(var[c] + epsilon);
    bias[c] = beta[c] - scale[c] * mean[c];
  }
  const size_t plane = (size_t)nnX * nnY;
  // mask 只有 0/1 两种值，先算全 1 的结果再按 mask 清零的标量分支换成 NEON 乘法。
  for (int c = 0; c < C; c++) {
    float* p = v->data() + (size_t)c * plane;
    const float s = scale[c], b = bias[c];
    size_t i = 0;
    const float32x4_t vs = vdupq_n_f32(s);
    const float32x4_t vb = vdupq_n_f32(b);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    if (noAct) {
      // Tap already activated in-graph: normalise + mask only.
      for (; i + 4 <= plane; i += 4) {
        float32x4_t x = vld1q_f32(p + i);
        x = vmlaq_f32(vb, x, vs);
        float32x4_t m = vld1q_f32(mask + i);
        x = vmulq_f32(x, m);
        vst1q_f32(p + i, x);
      }
      for (; i < plane; i++) {
        float x = p[i] * s + b;
        p[i] = (mask[i] == 1.0f) ? x : 0.0f;
      }
      continue;
    }
    if (mish) {
      // 先保证正确：MISH 逐元素走标量（NEON 版 exp/tanh 后面再做）。
      for (; i + 4 <= plane; i += 4) {
        float32x4_t x = vld1q_f32(p + i);
        x = vmlaq_f32(vb, x, vs);
        float t[4];
        vst1q_f32(t, x);
        for (int k = 0; k < 4; k++) t[k] = mishScalar(t[k]);
        x = vld1q_f32(t);
        float32x4_t m = vld1q_f32(mask + i);
        x = vmulq_f32(x, m);
        vst1q_f32(p + i, x);
      }
      for (; i < plane; i++) {
        float x = p[i] * s + b;
        p[i] = (mask[i] == 1.0f) ? mishScalar(x) : 0.0f;
      }
      continue;
    }
    for (; i + 4 <= plane; i += 4) {
      float32x4_t x = vld1q_f32(p + i);
      x = vmlaq_f32(vb, x, vs);
      x = vmaxq_f32(x, zero);
      float32x4_t m = vld1q_f32(mask + i);
      x = vmulq_f32(x, m);
      vst1q_f32(p + i, x);
    }
    for (; i < plane; i++) {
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

// out[o] = Σ_i in[i] * w[i*wStride + o]，wStride 默认 outC。
// matmulpass 在 b18 里存了 base+optimism 两路（stride=2），调用方只要 base。
void matmulVec(
  const std::vector<float>& in, int inC,
  const std::vector<float>& w, int outC,
  std::vector<float>* out,
  int wStride = 0
) {
  const int st = wStride > 0 ? wStride : outC;
  out->assign((size_t)outC, 0.0f);
  for (int o = 0; o < outC; o++) {
    float s = 0.0f;
    for (int i = 0; i < inC; i++) {
      const float wv = w[(size_t)i * st + o];
      s += in[(size_t)i] * wv;
    }
    (*out)[o] = s;
  }
}

// pass logit。两种结构：
//   version < 15（b18）：gpoolToPass 是 (2, 3*cP1)，直接取第 0 路（base）。
//   version >= 15（b28）：gpoolToPass (numPass, 3*cP1) -> +bias -> act ->
//                        gpoolToPass2 (2, numPass)，再取第 0 路。
// 以前只实现前者，b28 会把 numPass=64 的中间层输出当 logit 用，pass 概率
// 从 4e-6 变成 0.075（实测），引擎在终盘会误判该不该 pass。
void passLogitFrom(
  const NNHeadWeights& w,
  const std::vector<float>& gp,
  std::vector<float>* out
) {
  const int gIn = w.cP1 * 3;
  if (!w.gpoolToPass2.empty() && w.numPass > 0 &&
      w.gpoolToPass.size() == (size_t)w.numPass * (size_t)gIn) {
    static thread_local std::vector<float> h;
    matmulVec(gp, gIn, w.gpoolToPass, w.numPass, &h);
    for (int i = 0; i < w.numPass; i++) {
      if (i < (int)w.gpoolToPassBias.size()) h[(size_t)i] += w.gpoolToPassBias[(size_t)i];
      h[(size_t)i] = w.useMish ? mishScalar(h[(size_t)i]) : actFn(h[(size_t)i]);
    }
    matmulVec(h, w.numPass, w.gpoolToPass2, 2, out);
    return;
  }
  const size_t gsz = w.gpoolToPass.size();
  const int mpStride = (gIn > 0 && (gsz % (size_t)gIn) == 0) ? (int)(gsz / (size_t)gIn) : 1;
  matmulVec(gp, gIn, w.gpoolToPass, 1, out, mpStride);
}

}  // namespace

// nbt（b18/b28，version 14）的卷积权重按 [oc][ic] 存，标准格式是 [ic][oc]。
// 内核固定按 w[ic*outC + oc] 取数——在 oc=0 时两种布局恰好一致（w[ic] 就是
// 第一行），所以只有 ch0 对得上、其余全错。默认关闭，用 KATAGO_HEAD_OC_FIRST=1
// 或模型同目录的 oc_first.marker 打开。
static bool weightOrderIsOCFirst() {
  static const bool v = []() {
    if (const char* e = getenv("KATAGO_HEAD_OC_FIRST")) return atoi(e) != 0;
    return false;
  }();
  return v;
}

// [oc][ic] -> [ic][oc]，就地转到调用方给的 scratch（线程局部，形状不变时只是重排）
static const std::vector<float>& transposeWeights(const std::vector<float>& src,
                                                 int inC, int outC,
                                                 std::vector<float>* scratch) {
  if ((size_t)inC * (size_t)outC != src.size()) return src;
  scratch->resize(src.size());
  const size_t plane = (size_t)inC;
  for (int oc = 0; oc < outC; oc++)
    for (int ic = 0; ic < inC; ic++)
      (*scratch)[ic * outC + oc] = src[(size_t)oc * plane + ic];
  return *scratch;
}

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
  // nbt 权重是 [oc][ic]，内核按 [ic][oc] 索引；见 weightOrderIsOCFirst()
  static thread_local std::vector<float> wScratch;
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
    bnRelu(&trunkBuf, C, nnX, nnY, w.trunkMean, w.trunkStd, w.trunkBeta, mask, w.epsilon, w.useMish);
    t = trunkBuf.data();
  }

  const bool ocFirst = weightOrderIsOCFirst();

  // ---- policy head ----
  conv1x1(t, C, nnX, nnY, ocFirst ? transposeWeights(w.p1Conv, w.cTrunk, w.cP1, &wScratch)
                                  : w.p1Conv,
          w.cP1, &p1);
  conv1x1(t, C, nnX, nnY, ocFirst ? transposeWeights(w.g1Conv, w.cTrunk, w.cP1, &wScratch)
                                  : w.g1Conv,
          w.cP1, &g1);
  static thread_local std::vector<float> p1Raw, g1Raw;
  p1Raw = p1;
  g1Raw = g1;
  bnRelu(&g1, w.cP1, nnX, nnY, w.g1Mean, w.g1Std, w.g1Beta, mask, w.epsilon, w.useMish);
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
  bnRelu(&p1, w.cP1, nnX, nnY, w.p1Mean, w.p1Std, w.p1Beta, mask, w.epsilon, w.useMish);
  {
    // 每 eval 都 new vector 的开销不小（4 个 361 元素 + 小向量），改常驻 scratch。
    static thread_local std::vector<float> pol, passLogit;
    {
      const std::vector<float>& p2src =
          ocFirst ? transposeWeights(w.p2Conv, w.cP1, 2, &wScratch) : w.p2Conv;
      conv1x1(p1.data(), w.cP1, nnX, nnY, p2src, 1, &pol);
    }
    for (int i = 0; i < area; i++) policy[i] = pol[(size_t)i];
    passLogitFrom(w, gp, &passLogit);
    policy[area] = passLogit[0];
  }

  // ---- value head ----
  conv1x1(t, C, nnX, nnY, ocFirst ? transposeWeights(w.v1Conv, w.cTrunk, w.cV1, &wScratch)
                                  : w.v1Conv,
          w.cV1, &v1);
  bnRelu(&v1, w.cV1, nnX, nnY, w.v1Mean, w.v1Std, w.v1Beta, mask, w.epsilon, w.useMish);
  poolRowsValueHead(v1, w.cV1, nnX, nnY, maskSum, &vp);
  matmulVec(vp, w.cV1 * 3, w.v2Mul, w.cV2, &v2);
  for (int i = 0; i < w.cV2; i++) v2[(size_t)i] += w.v2Bias[(size_t)i];
  // v2 之后的激活：标准模型是 ReLU，nbt（b18/b28）是 MISH（value_head.act2）。
  for (int i = 0; i < w.cV2; i++)
    v2[(size_t)i] = w.useMish ? mishScalar(v2[(size_t)i]) : actFn(v2[(size_t)i]);

  {
    static thread_local std::vector<float> val;
    matmulVec(v2, w.cV2, w.v3Mul, w.numValue, &val);
    for (int i = 0; i < w.numValue && i < 3; i++) value[i] = val[(size_t)i] + w.v3Bias[(size_t)i];
    // 实验开关：完整模型的 value 从未被识别（raw 恒 0）却着法正常，而拆分的 value
    // 非零——若它错了会带偏搜索。kt_zero_value=1 时把 value 清零做对照。
    static const bool zeroValue = []() {
      FILE* f = fopen("/data/data/net.kir.baduk_ai/files/app/kt_zero_value", "r");
      if (f) { fclose(f); return true; }
      return getenv("KATAGO_ZERO_VALUE") != nullptr;
    }();
    if (zeroValue) {
      for (int i = 0; i < 3; i++) value[i] = 0.0f;
      for (int i = 0; i < 6; i++) score[i] = 0.0f;
    }
  }
  {
    static thread_local std::vector<float> sv;
    matmulVec(v2, w.cV2, w.sv3Mul, w.numScore, &sv);
    // ABI 里 SCORE 有 6 个 float；模型只有 4 个通道时后 2 个填 0
    for (int i = 0; i < 6; i++) {
      score[i] = (i < w.numScore) ? (sv[(size_t)i] + w.sv3Bias[(size_t)i]) : 0.0f;
    }
  }
  {
    static thread_local std::vector<float> own;
    conv1x1(v1.data(), w.cV1, nnX, nnY,
          ocFirst ? transposeWeights(w.vOwnershipConv, w.cV1, 1, &wScratch)
                  : w.vOwnershipConv,
          1, &own);
    for (int i = 0; i < area; i++) ownership[i] = own[(size_t)i];
  }

  // 调试：把中间量落盘，和 PC 上的 Python 复现逐段对比。
  // P1RAW/G1RAW 是 BN 之前的 conv 输出——只有它们对得上，才能说 conv 没问题。
  const char* dbg = getenv("KATAGO_HEAD_DBG");
    if (dbg == nullptr) {
      static char hdBuf[512] = {0};
      static bool probed = false;
      if (!probed) {
        probed = true;
        FILE* hf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_head_dbg_path", "r");
        if (hf != nullptr) {
          if (fgets(hdBuf, sizeof(hdBuf), hf) != nullptr) {
            char* nl = strchr(hdBuf, '\n');
            if (nl) *nl = 0;
          }
          fclose(hf);
        }
      }
      if (hdBuf[0]) dbg = hdBuf;
    }
    // 只写第一次 eval：raw dump 也是“只写第一次”，两边必须来自同一次前向
    // 才能逐点对比（否则不同局面/对称的 policy 会被误判成“布局错位”）。
    static std::atomic<int> hdDumped{0};
    if (dbg && hdDumped.fetch_add(1, std::memory_order_relaxed) == 0) {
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
      put("P1RAW", p1Raw);
      put("G1RAW", g1Raw);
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

// 只补激活 + mask：tap 张量在图内已经做过各自的 norm（biasg 的 scale/bias 等），
// 这里若再走一遍 bnRelu 就会重复归一化。
static void actMask(std::vector<float>* v, int C, int nnX, int nnY, const float* mask, bool useMish,
                    bool noAct = false) {
  const size_t plane = (size_t)nnX * nnY;
  for (int c = 0; c < C; c++) {
    float* p = v->data() + (size_t)c * plane;
    for (size_t i = 0; i < plane; i++) {
      const float x = p[i];
      // noAct: the tap is already activated in-graph (official b18 design), so
      // only the mask is applied here.
      p[i] = (mask[i] == 1.0f) ? (noAct ? x : (useMish ? mishScalar(x) : actFn(x))) : 0.0f;
    }
  }
}

void computeNNHeadTaps(
  const NNHeadWeights& w,
  int nnX, int nnY,
  const float* p1Tap,
  const float* g1Tap,
  const float* v1Tap,
  const float* mask, float maskSum,
  float* policy,
  float* value,
  float* score,
  float* ownership
) {
  const int area = nnX * nnY;
  static thread_local std::vector<float> p1, g1, gp, g1Bias, v1, vp, v2, wScratch;
  const bool ocFirst = weightOrderIsOCFirst();

  // 图输出是 NHWC [y][x][C]，头内部统一 CHW。
  auto toChw = [&](const float* src, int C, std::vector<float>* dst) {
    dst->resize((size_t)area * (size_t)C);
    for (int y = 0; y < nnY; y++) {
      for (int x = 0; x < nnX; x++) {
        const float* s = src + ((size_t)y * nnX + x) * (size_t)C;
        for (int c = 0; c < C; c++)
          (*dst)[(size_t)c * area + (size_t)y * nnX + x] = s[c];
      }
    }
  };

  toChw(p1Tap, w.cP1, &p1);
  toChw(g1Tap, w.cP1, &g1);
  toChw(v1Tap, w.cV1, &v1);

  // 调试开关注解：KATAGO_HEAD_DBG=<file> 时，本函数把 tap 原始值（TAPP/TAPGRAW/TAPV）
  // 与尾部中间量（G1M/GP/POL）依次追加到同一文件，块格式与 computeNNHead 的 dump 一致。
  const char* dbg = getenv("KATAGO_HEAD_DBG");
  if (dbg == nullptr) {
    static char hdBuf2[512] = {0};
    static bool probed = false;
    if (!probed) {
      probed = true;
      FILE* hf = fopen("/data/data/net.kir.baduk_ai/files/app/kt_head_dbg_path", "r");
      if (hf != nullptr) {
        if (fgets(hdBuf2, sizeof(hdBuf2), hf) != nullptr) {
          char* nl = strchr(hdBuf2, '\n');
          if (nl) *nl = 0;
        }
        fclose(hf);
      }
    }
    if (hdBuf2[0]) dbg = hdBuf2;
  }
  // 只写第一次 eval：与首页 in_00000.bin 同一次前向，便于逐点比对。
  static std::atomic<int> tapDumped{0};
  const bool tapDoDump = (dbg != nullptr) && tapDumped.fetch_add(1, std::memory_order_relaxed) == 0;
  auto tapPut = [&](const char* mode, const char* tag, const float* d, size_t n) {
    if (!tapDoDump) return;
    FILE* fp = fopen(dbg, mode);
    if (fp == nullptr) return;
    char hdr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    strncpy(hdr, tag, 7);
    fwrite(hdr, 1, 8, fp);
    int64_t nn = (int64_t)n;
    fwrite(&nn, sizeof(int64_t), 1, fp);
    if (n > 0) fwrite(d, sizeof(float), n, fp);
    fclose(fp);
  };
  tapPut("wb", "TAPP", p1.data(), p1.size());
  tapPut("ab", "TAPGRAW", g1.data(), g1.size());
  tapPut("ab", "TAPV", v1.data(), v1.size());

  // ---- policy head（g1 支路：图内已归一化，这里只补 MISH + mask）----
  actMask(&g1, w.cP1, nnX, nnY, mask, w.useMish, w.tapPostAct || w.tapGPostAct);
  poolRowsGPool(g1, w.cP1, nnX, nnY, mask, maskSum, &gp);
  matmulVec(gp, w.cP1 * 3, w.gpoolToBias, w.cP1, &g1Bias);
  {
    const size_t plane = (size_t)area;
    for (int c = 0; c < w.cP1; c++) {
      float* p = p1.data() + (size_t)c * plane;
      const float b = g1Bias[(size_t)c];
      for (size_t i = 0; i < plane; i++) p[i] += b;
    }
  }
  bnRelu(&p1, w.cP1, nnX, nnY, w.p1Mean, w.p1Std, w.p1Beta, mask, w.epsilon, w.useMish, w.tapPostAct || w.tapPPostAct);
  {
    static thread_local std::vector<float> pol, passLogit;
    {
      const std::vector<float>& p2src =
          ocFirst ? transposeWeights(w.p2Conv, w.cP1, 2, &wScratch) : w.p2Conv;
      conv1x1(p1.data(), w.cP1, nnX, nnY, p2src, 1, &pol);
    }
    for (int i = 0; i < area; i++) policy[i] = pol[(size_t)i];
    passLogitFrom(w, gp, &passLogit);
    policy[area] = passLogit[0];
  }

  // ---- value head ----
  if (w.tapVPostNorm) {
    // tap 已经过了 BN（CLE 的等价变换保证 BN 之后尺度不变），只剩激活 + mask。
    // 再走一次 bnRelu 会把 CLE 的增益当成真实偏移，value/ownership 全偏。
    actMask(&v1, w.cV1, nnX, nnY, mask, w.useMish, false);
  } else if (w.tapPostAct || w.tapVPostAct) {
    // Official b18 design: the value tap already carries norm+activation from
    // the graph, so only the mask is applied here.
    actMask(&v1, w.cV1, nnX, nnY, mask, w.useMish, true);
  } else {
    bnRelu(&v1, w.cV1, nnX, nnY, w.v1Mean, w.v1Std, w.v1Beta, mask, w.epsilon, w.useMish);
  }
  poolRowsValueHead(v1, w.cV1, nnX, nnY, maskSum, &vp);
  matmulVec(vp, w.cV1 * 3, w.v2Mul, w.cV2, &v2);
  for (int i = 0; i < w.cV2; i++) v2[(size_t)i] += w.v2Bias[(size_t)i];
  for (int i = 0; i < w.cV2; i++)
    v2[(size_t)i] = w.useMish ? mishScalar(v2[(size_t)i]) : actFn(v2[(size_t)i]);
  {
    static thread_local std::vector<float> val;
    matmulVec(v2, w.cV2, w.v3Mul, w.numValue, &val);
    for (int i = 0; i < w.numValue && i < 3; i++) value[i] = val[(size_t)i] + w.v3Bias[(size_t)i];
  }
  {
    static thread_local std::vector<float> sv;
    matmulVec(v2, w.cV2, w.sv3Mul, w.numScore, &sv);
    for (int i = 0; i < 6; i++)
      score[i] = (i < w.numScore) ? (sv[(size_t)i] + w.sv3Bias[(size_t)i]) : 0.0f;
  }
  {
    static thread_local std::vector<float> own;
    conv1x1(v1.data(), w.cV1, nnX, nnY,
            ocFirst ? transposeWeights(w.vOwnershipConv, w.cV1, 1, &wScratch)
                    : w.vOwnershipConv,
            1, &own);
    for (int i = 0; i < area; i++) ownership[i] = own[(size_t)i];
  }

  // 尾部中间量：g1 此刻已是图内 g1/mask 的对应物（actMask 就地完成），gp 是池化结果。
  tapPut("ab", "G1M", g1.data(), g1.size());
  tapPut("ab", "GP", gp.data(), gp.size());
  tapPut("ab", "POL", policy, (size_t)area + 1);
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
