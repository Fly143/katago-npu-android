#!/usr/bin/env python3
"""
make_calib_gtp.py -- turn SGF game records into a GTP replay script that drives
KataGo's NN over real positions.

The engine dumps the exact bytes it feeds the accelerator when
KATAGO_DUMP_INPUTS=<dir> is set (see snpebackend.cpp). Replaying real recorded
games and running kata-raw-nn on sampled positions therefore yields a
calibration set whose feature/value distribution matches real play -- which is
what int8 quantization needs (synthetic or opening-only calibration leaves the
value/score heads with tens of percent error).

Usage:
  python make_calib_gtp.py --sgf-dir ./sggs --out calib.gtp \
      [--games 60] [--every 12] [--max-positions 1500]
"""

import argparse
import os
import random
import re


def parse_sgf(path):
    raw = open(path, "rb").read().decode("latin-1")
    m = re.search(r"SZ\[(\d+)\]", raw)
    size = int(m.group(1)) if m else 19
    if size != 19:
        return None
    # main line only: stop at the first variation branch ("(;")
    cut = raw.find("(;")
    if cut > 0:
        raw = raw[:cut]
    # moves are properties preceded by ';' -- this skips PB[]/WR[] player-name props
    moves = [(c, co) for c, co in re.findall(r";\s*([BW])\[([a-s]{0,2})\]", raw)]
    return moves


COLS = "ABCDEFGHJKLMNOPQRST"


def to_gtp(co):
    if co == "" or co == "tt":
        return "pass"
    x = ord(co[0]) - ord("a")
    y = ord(co[1]) - ord("a")
    return "%s%d" % (COLS[x], 19 - y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--every", type=int, default=12)
    ap.add_argument("--max-positions", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--min-move", type=int, default=10)
    ap.add_argument("--max-move", type=int, default=120)
    args = ap.parse_args()

    files = []
    for root, _dirs, names in os.walk(args.sgf_dir):
        for n in names:
            if n.lower().endswith(".sgf"):
                files.append(os.path.join(root, n))
    files.sort()
    random.Random(args.seed).shuffle(files)

    lines = []
    positions = 0
    games_used = 0
    for path in files:
        if games_used >= args.games or positions >= args.max_positions:
            break
        try:
            moves = parse_sgf(path)
        except Exception:
            continue
        if not moves or len(moves) < 60:
            continue
        games_used += 1
        lines.append("boardsize 19")
        lines.append("clear_board")
        for idx, (color, co) in enumerate(moves):
            gtp_co = to_gtp(co)
            lines.append("play %s %s" % ("B" if color == "B" else "W", gtp_co))
            if args.min_move <= idx <= args.max_move and idx % args.every == 0:
                lines.append("kata-raw-nn 0")
                positions += 1
                if positions >= args.max_positions:
                    break
    lines.append("quit")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("games=%d positions=%d lines=%d -> %s" % (games_used, positions, len(lines), args.out))


if __name__ == "__main__":
    main()
