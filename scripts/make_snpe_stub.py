#!/usr/bin/env python3
"""
make_snpe_stub.py -- write the 8-field metadata stub the SNPE (.dlc) path
loads instead of a weight file.

The engine reads the stub, then looks for a sibling .dlc with the SAME stem
in the SAME directory (both are required; they must match). Unlike the
split-export stub used by the .tflite path (version 10008 + ginputw weights),
the SNPE stub carries only whitespace-separated metadata -- no header, no
@BIN@ block:

    name / modelVersion / numInputChannels / numInputGlobalChannels
    / numValueChannels / numScoreValueChannels / numPolicyChannels
    / numOwnershipChannels

Values are the KataGo descriptor for the network in the .dlc:
    input channels =22, spatial = 19 (19x19), value = 3, score = 4
    policy = 1 (+pass handled by the engine), ownership = 1
modelVersion is the token the engine accepts for this model family; the
BadukAI token40017 was verified accepted by our build.

Example (official g170 / b20c256 ->20b.dlc):
    python make_snpe_stub.py --name g170-b20c256x2-s5303129600-d1228401921 \
        --out 20b.bin.gz
"""

import argparse
import gzip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="model name line")
    ap.add_argument("--version", type=int, default=40017,
                    help="modelVersion token (default40017 = BadukAI)")
    ap.add_argument("--in-channels", type=int, default=22)
    ap.add_argument("--spatial", type=int, default=19)
    ap.add_argument("--value-channels", type=int, default=3)
    ap.add_argument("--score-channels", type=int, default=4)
    ap.add_argument("--policy-channels", type=int, default=1)
    ap.add_argument("--ownership-channels", type=int, default=1)
    ap.add_argument("--out", required=True, help="output .bin.gz")
    args = ap.parse_args()

    fields = [
        args.name,
        str(args.version),
        str(args.in_channels),
        str(args.spatial),
        str(args.value_channels),
        str(args.score_channels),
        str(args.policy_channels),
        str(args.ownership_channels),
    ]
    data = ("\n".join(fields) + "\n").encode("utf-8")
    with gzip.open(args.out, "wb", mtime=0) as f:
        f.write(data)
    print("wrote", args.out, "(%d bytes gzipped, %d raw)" % (len(gzip.open(args.out, "rb").read()), len(data)))
    print("stub fields:", " ".join(fields))


if __name__ == "__main__":
    main()
