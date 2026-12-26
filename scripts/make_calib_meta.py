#!/usr/bin/env python3
"""make_calib_meta.py -- 给校准集补一列 InputMeta（人谱模型的 SGF 元数据特征）。

为什么需要
----------
version 15 + `metaEncoderVersion = 1` 的模型（`b18c384nbt-humanv0`）多一个
`InputMeta [1,192,1,1]`。量化器的 `--input_list` 必须**每个输入一列**，少一列
就报：

    Netrun failure while generating activations!

为什么不能用全 0
----------------
`InputMeta` 不是"可有可无的附加项"，而是人谱先验的**唯一入口**。引擎按
`humanSLProfile` 把段位/时间控制/日期/来源编码进这 192 维，再经
`model.sgf_metadata_encoder`（三层 Conv+Softplus+Tanh）加到
`trunk/initmetabias`。全 0 校准会让量化器看到一条恒为零的激活曲线：

    scale = (max - min) / 255 = 0 -> 3.9e-7

推理时真实值是 {0,1} 与 ±1 的 cos/sin，全部顶到编码上限被截断，meta 分支
输出饱和成常数，人谱先验静默丢失 —— 现象是 policy 分布被压平（实测 SNPE
int8 版最高 0.71%，同网 Eigen 19%）。

所以这一列必须是**真实分布**。本脚本按 `SGFMetadata::fillMetadataRow`
（`cpp/neuralnet/sgfmetadata.cpp:135`）逐字段复刻，用多个 `humanSLProfile`
档位铺满取值范围。

字段布局（192 维，与引擎逐位对齐）
----------------------------------
    0      行棋方是人类            1      对手是人类
    2      行棋方无段位            3      对手无段位
    4      行棋方段位未知          5      对手段位未知
    6..39  行棋方段位前缀 one-hot  40..73 对手段位前缀 one-hot
    74     对局是否无段位（0.5=未知）
    75..81 时间控制 one-hot（unknown/none/absolute/simple/byoyomi/canadian/fischer）
    82     0.4*(log(mainTime+60)-6.5)
    83     0.3*(log(periodTime+1)-3.0)
    84     0.5*(log(byoYomiPeriods+2)-1.5)
    85     0.25*(log(canadianMoves+2)-1.5)
    86     0.5*log(boardArea/361)
    87..150 日期的 cos/sin（32 个频率）
    151..166 来源 one-hot（16 类）
    167..191 恒为 0

用法
----
    # 默认：多档位真实分布（推荐）
    python scripts/make_calib_meta.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta

    # 指定档位（逗号分隔，与 humanSLProfile 同名）
    python scripts/make_calib_meta.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta \
        --profiles rank_9d,rank_3k,rank_15k

    # 旧行为：全 0（仅在需要复现历史产物时用）
    python scripts/make_calib_meta.py \
        --cal-dir calib/conv-19x19-60 --out calib/conv-19x19-60-meta-zero --zero

产物
----
    <out>/meta_NNNN.raw     [192] float32
    <out>/input_list.txt    四列：mask spatial global meta（绝对路径）

`--channels` 从 ONNX 的 `InputMeta` 维度读，humanv0 是 192。
"""
import argparse
import datetime
import math
import os

import numpy as np

NUM_CHANNELS = 192
RANK_START_IDX = 6
RANK_LEN_PER_PLA = 34
DATE_START_IDX = 87
DATE_LEN = 32

# SGFMetadata 的 source 常量（sgfmetadata.h）
SOURCE_OGS = 1
SOURCE_KGS = 2
SOURCE_FOX = 3
SOURCE_TYGEM = 4
SOURCE_GOGOD = 5
SOURCE_GO4GO = 6

# 默认档位：铺满 9d..20k 全段 + 历史/现代职业 + 黑白异档
DEFAULT_PROFILES = [
    "rank_9d", "rank_7d", "rank_5d", "rank_3d", "rank_1d",
    "rank_1k", "rank_3k", "rank_5k", "rank_8k", "rank_12k",
    "rank_15k", "rank_18k", "rank_20k",
    "rank_5d_3k", "rank_3d_15k",
    "preaz_9d", "preaz_3d", "preaz_15k",
    "proyear_1900", "proyear_1950", "proyear_1980", "proyear_2000",
    "proyear_2022",
]


def inverse_rank(rank_str):
    """humanSLProfile 的段位串 -> inverse rank（sgfmetadata.cpp:292）。"""
    if rank_str.endswith("d"):
        n = int(rank_str[:-1])
        return 10 - n            # 9d -> 1, 1d -> 9
    if rank_str.endswith("k"):
        return 9 + int(rank_str[:-1])   # 1k -> 10, 20k -> 29
    raise SystemExit("无法解析段位：%s（humanSLProfile 支持 Xd / Xk）" % rank_str)


def num_days_after(y, m, d, ref=(1970, 1, 1)):
    """SimpleDate::numDaysAfter —— 公历天数差（datetime.cpp:203）。"""
    return (datetime.date(y, m, d) - datetime.date(*ref)).days


def make_basic_rank_profile(inv_rank_black, inv_rank_white, pre_az):
    """SGFMetadata::makeBasicRankProfile（sgfmetadata.cpp:218）。"""
    return {
        "inverseBRank": inv_rank_black,
        "inverseWRank": inv_rank_white,
        "bIsHuman": True,
        "wIsHuman": True,
        "gameRatednessIsUnknown": True,
        "tcIsByoYomi": True,
        "mainTimeSeconds": 1200.0,
        "periodTimeSeconds": 30.0,
        "byoYomiPeriods": 5,
        "canadianMoves": 0,
        "gameDate": (2016, 9, 1) if pre_az else (2020, 3, 1),
        "source": SOURCE_KGS,
    }


def make_historical_pro_profile(date):
    """SGFMetadata::makeHistoricalProProfile（sgfmetadata.cpp:239）。"""
    return {
        "inverseBRank": 1, "inverseWRank": 1,
        "bIsHuman": True, "wIsHuman": True,
        "tcIsUnknown": True, "gameDate": date, "source": SOURCE_GOGOD,
    }


def make_modern_pro_profile(date):
    """SGFMetadata::makeModernProProfile（sgfmetadata.cpp:252）。"""
    return {
        "inverseBRank": 1, "inverseWRank": 1,
        "bIsHuman": True, "wIsHuman": True,
        "tcIsUnknown": True, "gameDate": date, "source": SOURCE_GO4GO,
    }


def parse_profile(name):
    """SGFMetadata::getProfile（sgfmetadata.cpp:265）的 Python 复刻。"""
    if name.startswith("proyear_"):
        year = int(name[len("proyear_"):])
        if 1800 <= year <= 2020:
            return make_historical_pro_profile((year, 6, 1))
        if 2021 <= year <= 2023:
            return make_modern_pro_profile((year, 6, 1))
        raise SystemExit("proyear_ 支持 1800-2023：%s" % name)

    if name.startswith("rank_") or name.startswith("preaz_"):
        pre_az = name.startswith("preaz_")
        ranks = name[len("preaz_") if pre_az else len("rank_"):]
        pieces = ranks.split("_")
        if len(pieces) == 1:
            r = inverse_rank(pieces[0])
            return make_basic_rank_profile(r, r, pre_az)
        if len(pieces) == 2:
            return make_basic_rank_profile(
                inverse_rank(pieces[0]), inverse_rank(pieces[1]), pre_az)

    raise SystemExit("未知 humanSLProfile：%s" % name)


def fill_metadata_row(meta, next_player_is_black, board_area=361):
    """SGFMetadata::fillMetadataRow（sgfmetadata.cpp:135）的逐字段复刻。

    next_player_is_black 决定哪一方是"行棋方"；引擎的 nextPlayer 来自局面，
    校准集里黑白各半即可覆盖两种编码。
    """
    row = np.zeros(NUM_CHANNELS, np.float32)

    pla_is_human = meta["wIsHuman"] if not next_player_is_black else meta["bIsHuman"]
    opp_is_human = meta["bIsHuman"] if not next_player_is_black else meta["wIsHuman"]
    row[0] = 1.0 if pla_is_human else 0.0
    row[1] = 1.0 if opp_is_human else 0.0

    pla_unranked = meta.get("wIsUnranked", False) if not next_player_is_black else meta.get("bIsUnranked", False)
    opp_unranked = meta.get("bIsUnranked", False) if not next_player_is_black else meta.get("wIsUnranked", False)
    row[2] = 1.0 if pla_unranked else 0.0
    row[3] = 1.0 if opp_unranked else 0.0

    pla_unknown = meta.get("wRankIsUnknown", False) if not next_player_is_black else meta.get("bRankIsUnknown", False)
    opp_unknown = meta.get("bRankIsUnknown", False) if not next_player_is_black else meta.get("wRankIsUnknown", False)
    row[4] = 1.0 if pla_unknown else 0.0
    row[5] = 1.0 if opp_unknown else 0.0

    inv_pla = meta["inverseWRank"] if not next_player_is_black else meta["inverseBRank"]
    inv_opp = meta["inverseBRank"] if not next_player_is_black else meta["inverseWRank"]
    if not pla_unranked:
        for i in range(min(inv_pla, RANK_LEN_PER_PLA)):
            row[RANK_START_IDX + i] = 1.0
    if not opp_unranked:
        for i in range(min(inv_opp, RANK_LEN_PER_PLA)):
            row[RANK_START_IDX + RANK_LEN_PER_PLA + i] = 1.0

    if meta.get("gameRatednessIsUnknown", False):
        row[74] = 0.5
    elif meta.get("gameIsUnrated", False):
        row[74] = 1.0
    else:
        row[74] = 0.0

    flags = [meta.get("tcIsUnknown", False), meta.get("tcIsNone", False),
             meta.get("tcIsAbsolute", False), meta.get("tcIsSimple", False),
             meta.get("tcIsByoYomi", False), meta.get("tcIsCanadian", False),
             meta.get("tcIsFischer", False)]
    if sum(1 for f in flags if f) != 1:
        raise SystemExit("时间控制标志必须恰好一个为真")
    for i, f in enumerate(flags):
        row[75 + i] = 1.0 if f else 0.0

    main_time = min(max(meta.get("mainTimeSeconds", 0.0), 0.0), 3.0 * 86400)
    period_time = min(max(meta.get("periodTimeSeconds", 0.0), 0.0), 1.0 * 86400)
    row[82] = 0.4 * (math.log(main_time + 60.0) - 6.5)
    row[83] = 0.3 * (math.log(period_time + 1.0) - 3.0)
    byo = min(max(meta.get("byoYomiPeriods", 0), 0), 50)
    can = min(max(meta.get("canadianMoves", 0), 0), 50)
    row[84] = 0.5 * (math.log(byo + 2.0) - 1.5)
    row[85] = 0.25 * (math.log(can + 2.0) - 1.5)
    row[86] = 0.5 * math.log(board_area / 361.0)

    days = num_days_after(*meta["gameDate"])
    period = 7.0
    factor = pow(80000.0, 1.0 / (DATE_LEN - 1))
    twopi = 6.283185307179586476925
    for i in range(DATE_LEN):
        rev = days / period
        row[DATE_START_IDX + i * 2 + 0] = math.cos(rev * twopi)
        row[DATE_START_IDX + i * 2 + 1] = math.sin(rev * twopi)
        period *= factor

    src = meta["source"]
    if not 0 <= src < 16:
        raise SystemExit("source 超出 0..15：%d" % src)
    row[151 + src] = 1.0
    return row


def onnx_input_dim(onnx_path, name):
    """读 ONNX 里某个输入的通道数；读不到返回 0。"""
    if not onnx_path or not os.path.exists(onnx_path):
        return 0
    try:
        import onnx
    except ImportError:
        return 0
    try:
        m = onnx.load(onnx_path, load_external_data=False)
    except Exception:
        return 0
    for i in m.graph.input:
        if i.name == name:
            dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
            return dims[1] if len(dims) >= 2 else 0
    return 0


def main():
    ap = argparse.ArgumentParser(
        description="给校准集补一列 InputMeta（真实分布）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--cal-dir", required=True,
                    help="源校准目录（含 spatial_*.raw / mask_*.raw / global_*.raw）")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--channels", type=int, default=NUM_CHANNELS,
                    help="InputMeta 通道数（humanv0 = 192）")
    ap.add_argument("--onnx", default=None,
                    help="可选：从 ONNX 自动读 InputMeta 通道数")
    ap.add_argument("--profiles", default=",".join(DEFAULT_PROFILES),
                    help="humanSLProfile 档位，逗号分隔（默认铺满全段）")
    ap.add_argument("--zero", action="store_true",
                    help="旧行为：全 0（仅用于复现历史产物）")
    args = ap.parse_args()

    channels = args.channels
    dim = onnx_input_dim(args.onnx, "InputMeta")
    if dim:
        channels = dim
        print("从 ONNX 读到 InputMeta 通道数：%d" % channels)
    if channels != NUM_CHANNELS:
        raise SystemExit(
            "InputMeta 通道数 %d 与 SGFMetadata::METADATA_INPUT_NUM_CHANNELS(%d) "
            "不一致，字段布局会错位" % (channels, NUM_CHANNELS))

    masks = sorted(f for f in os.listdir(args.cal_dir)
                   if f.startswith("mask_") and f.endswith(".raw"))
    if not masks:
        raise SystemExit("找不到 mask_*.raw：%s" % args.cal_dir)

    profiles = [] if args.zero else [p.strip() for p in args.profiles.split(",") if p.strip()]
    parsed = [(p, parse_profile(p)) for p in profiles]
    print("档位 %d 个：%s" % (len(parsed), ",".join(profiles) if profiles else "(全 0)"))

    os.makedirs(args.out, exist_ok=True)
    lines = []
    for i, name in enumerate(masks):
        stem = name[len("mask_"):-len(".raw")]
        if args.zero:
            row = np.zeros(channels, np.float32)
        else:
            pname, meta = parsed[i % len(parsed)]
            # 黑白各半，覆盖"行棋方/对手"两种编码
            row = fill_metadata_row(meta, next_player_is_black=(i % 2 == 0))
        p_meta = os.path.join(args.out, "meta_" + stem + ".raw")
        row.tofile(p_meta)

        p_mk = os.path.abspath(os.path.join(args.cal_dir, name))
        p_sp = os.path.abspath(os.path.join(args.cal_dir, "spatial_" + stem + ".raw"))
        p_gl = os.path.abspath(os.path.join(args.cal_dir, "global_" + stem + ".raw"))
        for p in (p_mk, p_sp, p_gl):
            if not os.path.exists(p):
                raise SystemExit("缺文件：%s" % p)
        lines.append("%s %s %s %s" % (p_mk, p_sp, p_gl, os.path.abspath(p_meta)))

    dst = os.path.join(args.out, "input_list.txt")
    with open(dst, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("写出 %s（%d 组，meta %d 通道）" % (dst, len(lines), channels))
    print("  meta: %d B (expect %d)" % (os.path.getsize(lines[0].split()[3]), channels * 4))
    if not args.zero:
        stack = np.stack([np.fromfile(l.split()[3], np.float32) for l in lines])
        nz = (stack != 0).sum(axis=0)
        print("  非零通道 %d / %d；逐通道取值：min %.3f max %.3f"
              % (int((nz > 0).sum()), channels, stack.min(), stack.max()))
        print("  列和范围（段位 one-hot 长度随档位变）：%.0f .. %.0f"
              % (stack[:, 6:74].sum(axis=1).min(), stack[:, 6:74].sum(axis=1).max()))


if __name__ == "__main__":
    main()
