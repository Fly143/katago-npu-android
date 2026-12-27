#ifndef KATAGO_NEURALNET_RAWLAYOUT_H
#define KATAGO_NEURALNET_RAWLAYOUT_H

// Normalized output layout ("raw" buffer), in floats:
//
//   [policy]            area + 1     (board points + pass)
//   [optimistic policy] area + 1
//   [value]             3
//   [scoreValue]        6
//   [ownership]         area
//
// The offsets used to be compile-time constants valid only for a 19x19 board
// (kRawOutputs = 1094). A 50x50 model (M2-b28c512nbt) has area = 2500 and the
// writes ran far past the end of the 1094-float buffer: scudo reported
// "corrupted chunk header" and the process died with SIGABRT after already
// having printed plausible-looking results.
//
// For area == 361 this yields exactly the old numbers
// (0, 362, 724, 727, 733, 1094), so 19x19 behaviour is unchanged.
struct RawOffsets {
  int policy;
  int optimistic;
  int value;
  int score;
  int ownership;
  int total;
};

inline RawOffsets rawOffsetsFor(int area) {
  RawOffsets o;
  o.policy = 0;
  o.optimistic = o.policy + area + 1;
  o.value = o.optimistic + area + 1;
  o.score = o.value + 3;
  o.ownership = o.score + 6;
  o.total = o.ownership + area;
  return o;
}

#endif  // KATAGO_NEURALNET_RAWLAYOUT_H
