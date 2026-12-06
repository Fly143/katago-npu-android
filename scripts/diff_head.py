# --- data files these scripts consume (produced on-device by the engine) ---
#   KATAGO_HEAD_DBG=<f>       -> T/P1/G1/GP/V1/VP/POL (+P1RAW/G1RAW) head intermediates
#   KATAGO_INPUT_DUMP=<f>     -> SP/GL/MK input bytes the engine actually fed
#   KATAGO_RAW_DUMP=<f>       -> raw outputs + post-blend policyProbs
#   KATAGO_SNPE_CODE_DUMP=<f> -> header {n,stepFor0,signed} + raw int8 codes
# Pull them with adb, then run e.g.:
#   python scripts/iso_head.py   <head.dbg> <sidecar.bin.gz> <raw.bin>
#   python scripts/iso_trunk.py  # device trunk vs PC snpe-net-run, same input
#   python scripts/diff_head.py  # layer-by-layer C++ vs Python head
"""Layer-by-layer diff: C++ head intermediates (from KATAGO_HEAD_DBG) vs the
Python re-implementation fed the same trunk T."""
import struct
import sys

import numpy as np

sys.path.insert(0, r'D:\DS\_tmp')
from iso_head import read_layers, mish, bn_act, conv1x1, gpool, vpool  # noqa

LETTERS = 'ABCDEFGHJKLMNOPQRST'


def load_dbg(path):
    raw = open(path, 'rb').read()
    pos = 0
    blocks = {}
    while pos + 16 <= len(raw):
        tag = raw[pos:pos + 8].rstrip(b'\x00').decode('ascii', 'replace')
        (n,) = struct.unpack_from('<q', raw, pos + 8)
        pos += 16
        if n < 0 or pos + n * 4 > len(raw):
            break
        blocks[tag] = np.frombuffer(raw, np.float32, count=n, offset=pos).copy()
        pos += n * 4
    return blocks


def cmp(name, a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size != b.size:
        print('  %-5s SIZE MISMATCH py=%d cpp=%d' % (name, a.size, b.size))
        return
    d = np.abs(a - b)
    c = np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 and b.std() > 1e-9 else float('nan')
    flag = 'OK ' if d.max() < 1e-3 else ('~' if c > 0.999 else 'XX')
    print('  %-5s %-3s corr=%.6f  |diff| mean=%.5f max=%.5f   py[0:3]=%s cpp[0:3]=%s' %
          (name, flag, c, d.mean(), d.max(),
           np.round(a[:3], 4), np.round(b[:3], 4)))


def main():
    dbg = sys.argv[1] if len(sys.argv) > 1 else r'D:\DS\_tmp\dbg_head.bin'
    side = sys.argv[2] if len(sys.argv) > 2 else r'D:\DS\_tmp\b18_sidecar.bin.gz'
    blocks = load_dbg(dbg)
    print('C++ dump:', {k: v.size for k, v in blocks.items()})

    nnX = nnY = 19
    area = nnX * nnY
    T = blocks['T']
    C = T.size // area
    t = T.reshape(C, area)          # trunkBuf is CHW
    mask = np.ones(area, np.float32)
    mask_sum = float(area)
    eps, use_mish = 1e-20, True
    cP1, cV1, cV2 = 48, 48, 128

    w = read_layers(side)
    # ---- python head, capturing intermediates ----
    p1 = conv1x1(t, w['p1/intermediate_conv/w'][1], cP1)
    g1 = conv1x1(t, w['g1/w'][1], cP1)
    g1b = bn_act(g1, w['g1/norm'][1], eps, use_mish)
    gp = gpool(g1b, mask, mask_sum)
    p1b = p1 + (w['matmulg2w'][1].reshape(-1, cP1).T @ gp)[:, None]
    p1c = bn_act(p1b, w['p1/norm'][1], eps, use_mish)
    p2w = w['p2/w'][1]
    p2so = 2 if p2w.size == 2 * cP1 else 1
    pol = conv1x1(p1c, p2w, 1, p2so).reshape(-1)
    mpw = w['matmulpass'][1]
    mpso = 2 if mpw.size == 2 * (cP1 * 3) else 1
    passlog = float((mpw.reshape(-1, mpso)[:, :1].T @ gp)[0])

    v1 = conv1x1(t, w['v1/w'][1], cV1)
    v1b = bn_act(v1, w['v1/norm'][1], eps, use_mish)
    vp = vpool(v1b, mask_sum)

    print('layer diffs (python vs C++):')
    # per-channel layout test: channel 0 alone is unambiguous
    W = w['p1/intermediate_conv/w'][1]
    vA = (W.reshape(-1, 48).T @ t).reshape(48, -1)    # [ic][oc]
    vB = (W.reshape(48, -1) @ t).reshape(48, -1)      # [oc][ic]
    ref = blocks['P1RAW'].reshape(48, -1)
    for nm, v in (('ic,oc', vA), ('oc,ic', vB)):
        c0 = float(np.corrcoef(v[0], ref[0])[0, 1])
        d0 = float(np.abs(v[0] - ref[0]).mean())
        # channel 1 as a second check
        c1 = float(np.corrcoef(v[1], ref[1])[0, 1])
        print('  layout %-6s ch0 corr=%.6f |diff|=%.4f   ch1 corr=%.6f' % (nm, c0, d0, c1))
    cmp('P1RAW[ic,oc]', vA, blocks['P1RAW'])
    cmp('P1RAW[oc,ic]', vB, blocks['P1RAW'])
    p1 = vA   # keep downstream consistent
    cmp('G1RAW', g1, blocks.get('G1RAW', g1 * np.nan))
    cmp('P1(postBN)', p1c, blocks['P1'])   # C++ dumps the final p1, after BN+MISH
    cmp('G1', g1b, blocks['G1'])
    cmp('GP', gp, blocks['GP'])
    cmp('V1', v1b, blocks['V1'])
    cmp('VP', vp, blocks['VP'])
    cmp('POL', pol, blocks['POL'][:area])

    print()
    for nm, arr in (('py POL', pol), ('cpp POL', blocks['POL'][:area])):
        i = int(np.argmax(arr))
        e = np.exp(arr - arr.max())
        print('  %-8s argmax=%s%d (%.4f)' % (nm, LETTERS[i % 19], i // 19 + 1, e[i] / e.sum()))


if __name__ == '__main__':
    main()
