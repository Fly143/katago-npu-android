#!/usr/bin/env python3
"""Compare raw policy grids from probe_human_sl.sh output.

Each `kata-raw-*` reply is a block of 19 rows x 19 probs (row 0 = y=19? or y=1).
What matters here is not absolute orientation but whether the block for
rank_9d differs from rank_5k / rank_15k, and whether kata-raw-nn (the normal
net, no metadata) stays identical across profiles -- that is the control.

Usage: compare_policies.py <result.txt>
"""
import math
import sys

SIZE = 19


def parse_blocks(path):
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    blocks, i = [], 0
    while i < len(lines):
        if lines[i].strip() == "policy":
            i += 1
            grid, row = [], []
            while i < len(lines) and len(grid) < SIZE:
                toks = lines[i].split()
                if len(toks) == SIZE:
                    row = [float("nan") if t.upper() == "NAN" else float(t) for t in toks]
                    grid.append(row)
                elif row and len(toks) == 0:
                    pass
                i += 1
            if len(grid) == SIZE:
                blocks.append(grid)
            continue
        i += 1
    return blocks


def flat(grid):
    return [v for row in grid for v in row]


def topk(grid, k=5):
    vals = [(v, idx) for idx, v in enumerate(flat(grid))]
    vals = [(v, i) for v, i in vals if not math.isnan(v)]
    vals.sort(reverse=True)
    out = []
    for v, idx in vals[:k]:
        x, y = idx % SIZE, idx // SIZE
        out.append((v, "ABCDEFGHJKLMNOPQRST"[x] + str(SIZE - y)))
    return out


def entropy(grid):
    vals = [v for v in flat(grid) if not math.isnan(v) and v > 0]
    s = sum(vals)
    return -sum((v / s) * math.log(v / s) for v in vals)


def l1(a, b):
    fa, fb = flat(a), flat(b)
    return sum(abs(x - y) for x, y in zip(fa, fb) if not (math.isnan(x) or math.isnan(y)))


def main():
    blocks = parse_blocks(sys.argv[1])
    names = ["rank_9d/HUMAN", "rank_9d/normal", "rank_5k/HUMAN", "rank_15k/HUMAN", "rank_5k/normal"]
    print("blocks found:", len(blocks))
    for name, g in zip(names, blocks):
        t = topk(g)
        print("\n%-16s entropy=%.4f  top: %s" % (
            name, entropy(g), "  ".join("%s=%.4f" % (mv, p) for p, mv in t)))
    if len(blocks) >= 5:
        print("\n-- L1 distance between policy grids --")
        print("9d vs 5k   (human) : %.5f" % l1(blocks[0], blocks[2]))
        print("9d vs 15k  (human) : %.5f" % l1(blocks[0], blocks[3]))
        print("5k vs 15k  (human) : %.5f" % l1(blocks[2], blocks[3]))
        print("9d vs 5k   (normal): %.5f  <- control, must be 0" % l1(blocks[1], blocks[4]))


if __name__ == "__main__":
    main()
