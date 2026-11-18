#ifndef NEURALNET_SIDECARDESC_H_
#define NEURALNET_SIDECARDESC_H_

#include <string>

// Models built for NPUs ship as a pair: a small .bin.gz holding only the leading
// descriptor fields, and an accelerator graph (.tflite / .dlc) holding the network.
// The .bin.gz is truncated on purpose, and its version field belongs to a newer
// format than this engine implements, so the full ModelDesc parser rejects it. The
// NPU backends only need the leading fields, which this recovers without parsing
// the rest.

namespace SidecarDesc {

  struct Header {
    std::string name;
    int version;
    int numInputChannels;
    int numInputGlobalChannels;
    Header() : version(-1), numInputChannels(0), numInputGlobalChannels(0) {}
  };

  // Reads "name version numInputChannels numInputGlobalChannels" from the start of a
  // model file, decompressing if needed. Returns false and fills err on any problem;
  // never throws. A file that is a complete descriptor is still accepted here, but
  // callers should prefer the full parser for those.
  bool readHeader(const std::string& path, Header& out, std::string& err);

}

#endif  // NEURALNET_SIDECARDESC_H_