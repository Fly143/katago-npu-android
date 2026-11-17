#include "../neuralnet/nninterface.h"
#include "../neuralnet/desc.h"

// Forward the four testEvaluate* hooks into namespace NeuralNet.
//
// nninterface.h declares them in namespace NeuralNet (lines 171+), and upstream
// eigenbackend.cpp defines them there. A HYBRID build compiles eigenbackend.cpp
// with -DNeuralNet=NeuralNetEigen so its symbols cannot collide with the hybrid
// dispatcher's, and that rename carries these four along with everything else.
// The test and benchmark paths still resolve them as NeuralNet::*, so forward
// to the renamed definitions instead of patching upstream.
//
// Only built for USE_BACKEND=HYBRID.

namespace NeuralNetEigen {

bool testEvaluateConv(const ConvLayerDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16,
                      bool useNHWC, const std::vector<float>& inputBuffer, std::vector<float>& outputBuffer);

bool testEvaluateBatchNorm(const BatchNormLayerDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16,
                           bool useNHWC, const std::vector<float>& inputBuffer,
                           const std::vector<float>& maskBuffer, std::vector<float>& outputBuffer);

bool testEvaluateResidualBlock(const ResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16,
                               bool useNHWC, const std::vector<float>& inputBuffer,
                               const std::vector<float>& maskBuffer, std::vector<float>& outputBuffer);

bool testEvaluateGlobalPoolingResidualBlock(const GlobalPoolingResidualBlockDesc* desc, int batchSize, int nnXLen,
                                            int nnYLen, bool useFP16, bool useNHWC,
                                            const std::vector<float>& inputBuffer,
                                            const std::vector<float>& maskBuffer,
                                            std::vector<float>& outputBuffer);

}  // namespace NeuralNetEigen

namespace NeuralNet {

bool testEvaluateConv(const ConvLayerDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16, bool useNHWC,
                      const std::vector<float>& inputBuffer, std::vector<float>& outputBuffer) {
  return NeuralNetEigen::testEvaluateConv(desc, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer,
                                          outputBuffer);
}

bool testEvaluateBatchNorm(const BatchNormLayerDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16,
                           bool useNHWC, const std::vector<float>& inputBuffer,
                           const std::vector<float>& maskBuffer, std::vector<float>& outputBuffer) {
  return NeuralNetEigen::testEvaluateBatchNorm(desc, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer,
                                               maskBuffer, outputBuffer);
}

bool testEvaluateResidualBlock(const ResidualBlockDesc* desc, int batchSize, int nnXLen, int nnYLen, bool useFP16,
                               bool useNHWC, const std::vector<float>& inputBuffer,
                               const std::vector<float>& maskBuffer, std::vector<float>& outputBuffer) {
  return NeuralNetEigen::testEvaluateResidualBlock(desc, batchSize, nnXLen, nnYLen, useFP16, useNHWC, inputBuffer,
                                                   maskBuffer, outputBuffer);
}

bool testEvaluateGlobalPoolingResidualBlock(const GlobalPoolingResidualBlockDesc* desc, int batchSize, int nnXLen,
                                            int nnYLen, bool useFP16, bool useNHWC,
                                            const std::vector<float>& inputBuffer,
                                            const std::vector<float>& maskBuffer,
                                            std::vector<float>& outputBuffer) {
  return NeuralNetEigen::testEvaluateGlobalPoolingResidualBlock(desc, batchSize, nnXLen, nnYLen, useFP16, useNHWC,
                                                                inputBuffer, maskBuffer, outputBuffer);
}

}  // namespace NeuralNet