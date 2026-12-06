# --- data files these scripts consume (produced on-device by the engine) ---
#   KATAGO_HEAD_DBG=<f>       -> T/P1/G1/GP/V1/VP/POL (+P1RAW/G1RAW) head intermediates
#   KATAGO_INPUT_DUMP=<f>     -> SP/GL/MK input bytes the engine actually fed
#   KATAGO_RAW_DUMP=<f>       -> raw outputs + post-blend policyProbs
#   KATAGO_SNPE_CODE_DUMP=<f> -> header {n,stepFor0,signed} + raw int8 codes
# Pull them with adb, then run e.g.:
#   python scripts/iso_head.py   <head.dbg> <sidecar.bin.gz> <raw.bin>
#   python scripts/iso_trunk.py  # device trunk vs PC snpe-net-run, same input
#   python scripts/diff_head.py  # layer-by-layer C++ vs Python head
import struct
import numpy as np

L = "ABCDEFGHJKLMNOPQRST"


def load(path):
    raw = open(path, "rb").read()
    area, polOff, valOff = struct.unpack_from("<3i", raw, 0)
    a = np.frombuffer(raw, np.float32, count=raw[12:].size // 4, offset=12)
    # raw block is exactly kRawOutputs floats; find where it ends, then scan
    # zero-length npol markers until the real post-blend policy block
    pos = 12 + a.nbytes
    pol = None
    while pos + 8 <= len(raw):
        (n,) = struct.unpack_from("<q", raw, pos)
        pos += 8
        if n <= 0 or pos + n * 4 > len(raw):
            break
        pol = np.frombuffer(raw, np.float32, count=n, offset=pos).copy()
        pos += n * 4
    return area, polOff, a, pol


res = {}
for tag, p in (("full", r"D:\DS\_tmp\blend_full.bin"),
               ("split", r"D:\DS\_tmp\blend_split.bin")):
    area, polOff, a, pol = load(p)
    if pol is None or pol.size < area:
        print(tag, "no post-blend policy (size=%s)" % (None if pol is None else pol.size))
        continue
    board = pol[:area]
    i = int(np.argmax(board))
    e = np.exp(board - board.max())
    ps = e / e.sum()
    res[tag] = board
    print("%s POST-BLEND argmax=%s%d (%.4f) entropy=%.3f top5=%s" %
          (tag, L[i % 19], i // 19 + 1, ps.max(),
           float(-(ps * np.log(ps + 1e-12)).sum()),
           [(L[j % 19] + str(j // 19 + 1), round(float(ps[j]), 4))
            for j in np.argsort(-board)[:5]]))
    rb = a[polOff:polOff + area]
    print("        corr(raw, post)=%.6f  raw argmax=%s%d" %
          (np.corrcoef(rb, board)[0, 1], L[int(np.argmax(rb)) % 19], int(np.argmax(rb)) // 19 + 1))

if len(res) == 2:
    print()
    print("corr(full_post, split_post) = %.6f" % np.corrcoef(res["full"], res["split"])[0, 1])
