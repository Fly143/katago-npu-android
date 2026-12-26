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

Optional tokens follow, positionally:
    9th  comma-separated output NODE names (required for all five heads)
    10th metaEncoderVersion (0 = none; 1 = 192-channel InputMeta, Human-SL nets)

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
import re


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="model name line")
    ap.add_argument("--version", type=int, default=40017,
                    help="modelVersion token (default40017 = BadukAI)")
    ap.add_argument("--in-channels", type=int, default=22)
    ap.add_argument("--spatial", type=int, default=19,
                    help="4th stub field = numInputGlobalChannels (19 for all KataGo V7 nets); NOT the board size")
    ap.add_argument("--value-channels", type=int, default=3)
    ap.add_argument("--score-channels", type=int, default=4)
    ap.add_argument("--policy-channels", type=int, default=1)
    ap.add_argument("--ownership-channels", type=int, default=1)
    ap.add_argument("--output-layers", default="",
                    help="optional 9th token: comma-separated output NODE names "
                         "(converter node names, not tensor names), e.g. "
                         "'p2/w,matmulpass,v3/w,sv3/w,vownership/w'. SNPE exposes "
                         "only a single output unless SetOutputLayers gets these.")
    ap.add_argument("--meta-encoder-version", type=int, default=0,
                    help="optional 10th token: SGF-metadata encoder version. "
                         "0 = the model has no InputMeta tensor (default, most nets); "
                         "1 = it does, 192 channels (Human-SL models such as "
                         "b18c384nbt-humanv0). Without this the engine sees "
                         "numInputMetaChannels=0, requiresSGFMetadata() is false, "
                         "and humanSLProfile is rejected with 'model(s) don't use it'.")
    ap.add_argument("--out", required=True, help="output .bin.gz")
    args = ap.parse_args()

    # The first stub field becomes the loaded model's name and KataGo validates
    # it: only alphanumerics, underscores and hyphens. Dots (e.g. a ".bin.gz"
    # filename passed by mistake) make the model fail to load with
    # "Model name must contain only alphanumeric characters, underscores, and hyphens".
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
        raise SystemExit(
            "model name may contain only alphanumerics, underscores and hyphens "
            "(got %r) -- pass the model stem, not its filename" % args.name)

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
    if args.output_layers:
        fields.append(args.output_layers)
    # 10th token: metaEncoderVersion. Only valid when the 9th (output layers) is
    # present -- the engine reads tokens positionally, so a bare number in slot 9
    # would be swallowed as the output-layer list. Require both.
    if args.meta_encoder_version:
        if not args.output_layers:
            raise SystemExit(
                "--meta-encoder-version requires --output-layers: the engine reads "
                "token 9 as the output-layer list and token 10 as metaEncoderVersion")
        fields.append(str(args.meta_encoder_version))
    data = ("\n".join(fields) + "\n").encode("utf-8")
    with open(args.out, "wb") as raw:
        # mtime=0 keeps the output byte-reproducible (gzip.open has no mtime
        # kwarg; GzipFile does).
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as f:
            f.write(data)
    print("wrote", args.out, "(%d bytes gzipped, %d raw)" % (len(gzip.open(args.out, "rb").read()), len(data)))
    print("stub fields:", " ".join(fields))


if __name__ == "__main__":
    main()
