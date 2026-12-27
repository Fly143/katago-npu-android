# conv-50x50-62 —— 19×19 数据 padding 到 50×50

**生成方式**：`scripts/make_calib_board.py --cal-dir calib/conv-19x19-60 --board 50`，
把 19×19 的 spatial/mask 居中放进 50×50（offset `(50-19)//2 = 15`）。

## 适用范围（重要）

它只等价于「**小棋盘**喂进 50 路 DLC」的情况：`InputMask` 只有 361 个 1，
其余 2122 格全 0。

**真实 50 路对局不是这样**：`InputMask` 是 2500 个 1，每个位置都可能有子，
激活分布与这里差一个量级。用它量化 50 路模型，tap 三个输出与浮点的相关性只有
0.44 / 0.66 / 0.91（正常应 ≥0.95），`whiteWin` 偏 0.4、`whiteLead` 偏 +18 目。

| 用途 | 用哪个校准集 |
| --- | --- |
| 在 50 路 DLC 上下 ≤19 路棋 | 本目录（`conv-50x50-62`） |
| 在 50 路 DLC 上下真实 50 路棋 | **`calib/tap-50x50-m2/`**（61 组真实局面） |

后者由 `scripts/make_calib_gtp.py --random 60 --board 50` +
`scripts/collect_calib.sh`（`NN_MAX=1`）在真机上采集，步骤见
`docs/Quantization.md` §11.5。

量化 50 路 DLC 时还要注意：`gtpForceMaxNNSize = true` 必须打开，且 GTP 脚本要
显式写 `boardsize`（见 `docs/Pitfalls.md` §3.34）。
