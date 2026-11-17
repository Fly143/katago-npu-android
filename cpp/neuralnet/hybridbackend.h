#ifndef NEURALNET_HYBRIDBACKEND_H_
#define NEURALNET_HYBRIDBACKEND_H_

#include "../neuralnet/nninterface.h"

namespace NeuralNet {

// Which backend a loaded model actually runs on. Decided once in loadModelFile
// by looking at the model file and its sibling files, then carried through
// LoadedModel / ComputeContext / ComputeHandle.
enum class BackendKind : int {
  Eigen = 0,   // .bin.gz with real float32 weights
  LiteRT = 1,  // stub .bin.gz + sibling .tflite
  SNPE = 2,    // stub .bin.gz + sibling .dlc
};

// Same priority order as upstream v1.18.2: real weights win. Kept as a named
// constant so the dispatch code and the docs cannot drift apart.
constexpr int kBackendPriority[] = {
  (int)BackendKind::Eigen,
  (int)BackendKind::LiteRT,
  (int)BackendKind::SNPE,
};

const char* backendName(BackendKind kind);

}  // namespace NeuralNet

#endif  // NEURALNET_HYBRIDBACKEND_H_