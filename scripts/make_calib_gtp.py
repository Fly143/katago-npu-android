#!/usr/bin/env python3
"""make_calib_gtp.py -- 生成驱动 KataGo NN 的 GTP 回放脚本，用于采集校准数据。

引擎在 `KATAGO_DUMP_INPUTS=<dir>` 时会把**实际喂给加速器的字节**逐行落盘
（见 snpebackend.cpp），所以用真实局面回放 + `kata-raw-nn` 采到的校准集，
特征/价值分布才和真实对局一致 —— 这是 int8 量化必需的
（合成数据或只采开局，会让 value/score 头差出几十个百分点）。

两种模式
--------
**SGF 回放**（默认，需要 `--sgf-dir`）：从棋谱取主线，按 `--every` 抽样。
棋盘尺寸从 `SZ[...]` 读，也可用 `--board` 强制。

**随机局面**（`--random N`）：不需要棋谱，随机落子 N 个局面。
适合没有 50 路棋谱的场景（50 路 SGF 很少见）。

棋盘坐标系
----------
KataGo 的 GTP 坐标**跳过字母 I**：A..H → x=0..7，J..Z → x=8..24；
超过 25 列用双字母，`AA` = x 25，`AZ` = x 49，`BA` = x 50
（`Location::tryOfString`，cpp/game/board.cpp）。

用法
----
    # 19 路棋谱
    python scripts/make_calib_gtp.py --sgf-dir ./sgfs --out calib.gtp

    # 50 路（有 50 路棋谱时）
    python scripts/make_calib_gtp.py --sgf-dir ./sgfs50 --board 50 --out calib50.gtp

    # 50 路，无棋谱：随机 60 个局面
    python scripts/make_calib_gtp.py --random 60 --board 50 --out calib50.gtp

产出脚本配合 scripts/collect_calib.sh 在真机上跑。
"""
import argparse
import os
import random
import re

# 单字母列：A..Z 去掉 I，共 25 个
COLS = "ABCDEFGHJKLMNOPQRSTUVWXYZ"


def col_name(x):
    """x（0-based 列号）-> GTP 列名。A..Z 跳过 I，超过 25 用双字母。"""
    if x < 25:
        return COLS[x]
    q, r = (x // 25) - 1, x % 25
    if q < 0 or q >= 25:
        raise ValueError("列号 %d 超出 GTP 表示范围（最多 650 列）" % x)
    return COLS[q] + COLS[r]


def to_gtp(co, size):
    """SGF 坐标（两个小写字母）-> GTP 顶点名；越界返回 None。"""
    if co == "" or co == "tt":
        return "pass"
    x = ord(co[0]) - ord("a")
    y = ord(co[1]) - ord("a")
    if x >= size or y >= size:
        return None
    return "%s%d" % (col_name(x), size - y)


def parse_sgf(path, board=None):
    """解析 SGF 主线，返回 (棋盘尺寸, [(color, 坐标), ...])。"""
    raw = open(path, "rb").read().decode("latin-1")
    m = re.search(r"SZ\[(\d+)", raw)
    size = int(m.group(1)) if m else 19
    if board:
        size = board
    # 只要主线：在第一个变化分支处截断
    cut = raw.find("(;")
    if cut > 0:
        raw = raw[:cut]
    # 以 ; 开头的属性，避开 PB[]/WR[] 这类棋手名
    letters = "abcdefghijklmnopqrstuvwxyz"[: min(size, 26)]
    pat = r";\s*([BW])\[([%s]{0,2})\]" % letters
    moves = re.findall(pat, raw)
    return size, moves


def emit_sgf(args):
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
            size, moves = parse_sgf(path, args.board)
        except Exception:
            continue
        if not moves or len(moves) < args.min_len:
            continue
        games_used += 1
        lines.append("boardsize %d" % size)
        lines.append("kata-set-rules chinese")
        lines.append("clear_board")
        for idx, (color, co) in enumerate(moves):
            gtp_co = to_gtp(co, size)
            if gtp_co is None:
                continue
            lines.append("play %s %s" % (color, gtp_co))
            if args.min_move <= idx <= args.max_move and idx % args.every == 0:
                lines.append("kata-raw-nn 0")
                positions += 1
                if positions >= args.max_positions:
                    break
    return lines, games_used, positions


def emit_random(args):
    """随机落子：每 `--every` 手采一个局面（首个局面必采）。"""
    rng = random.Random(args.seed)
    size = args.board
    pts = [(x, y) for y in range(size) for x in range(size)]
    rng.shuffle(pts)
    lines = ["boardsize %d" % size, "kata-set-rules chinese", "clear_board"]
    positions = 0
    i = 0
    while positions < args.random and i + 1 < len(pts):
        lines.append("play b %s%d" % (col_name(pts[i][0]), pts[i][1] + 1))
        lines.append("play w %s%d" % (col_name(pts[i + 1][0]), pts[i + 1][1] + 1))
        i += 2
        if positions == 0 or (i // 2) % args.every == 0:
            lines.append("kata-raw-nn 0")
            positions += 1
    return lines, 0, positions


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--sgf-dir", help="SGF 目录（默认模式必填）")
    ap.add_argument("--out", required=True, help="输出 GTP 脚本路径")
    ap.add_argument("--board", type=int, default=None,
                    help="强制棋盘尺寸（默认从 SGF 的 SZ[...] 读；--random 模式必填）")
    ap.add_argument("--random", type=int, default=0,
                    help="随机局面模式：生成 N 个 kata-raw-nn")
    ap.add_argument("--games", type=int, default=60)
    ap.add_argument("--every", type=int, default=12, help="每 N 手采一个局面")
    ap.add_argument("--max-positions", type=int, default=1500)
    ap.add_argument("--min-move", type=int, default=10)
    ap.add_argument("--max-move", type=int, default=120)
    ap.add_argument("--min-len", type=int, default=60, help="少于这么多手的棋谱跳过")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    if args.random > 0:
        if not args.board:
            raise SystemExit("--random 模式需要 --board")
        lines, games, positions = emit_random(args)
    else:
        if not args.sgf_dir:
            raise SystemExit("需要 --sgf-dir，或用 --random N --board M")
        lines, games, positions = emit_sgf(args)

    lines.append("quit")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("games=%d positions=%d lines=%d -> %s" % (games, positions, len(lines), args.out))
    if games == 0 and args.random == 0:
        print("警告：没有可用棋谱。确认 SGF 尺寸与 --board 一致，或改用 --random。")


if __name__ == "__main__":
    main()
