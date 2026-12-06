# --- data files these scripts consume (produced on-device by the engine) ---
#   KATAGO_HEAD_DBG=<f>       -> T/P1/G1/GP/V1/VP/POL (+P1RAW/G1RAW) head intermediates
#   KATAGO_INPUT_DUMP=<f>     -> SP/GL/MK input bytes the engine actually fed
#   KATAGO_RAW_DUMP=<f>       -> raw outputs + post-blend policyProbs
#   KATAGO_SNPE_CODE_DUMP=<f> -> header {n,stepFor0,signed} + raw int8 codes
# Pull them with adb, then run e.g.:
#   python scripts/iso_head.py   <head.dbg> <sidecar.bin.gz> <raw.bin>
#   python scripts/iso_trunk.py  # device trunk vs PC snpe-net-run, same input
#   python scripts/diff_head.py  # layer-by-layer C++ vs Python head
"""Isolation test: device trunk T -> Python computeNNHead -> policy,
compared with the full model's policy for the same position.

  python head(T) ~ full policy  ->  trunk fine, C++ head wrong
  python head(T) !~ full policy ->  trunk itself wrong (dlc export)
"""
import gzip
import struct
import sys

import numpy as np

AREA = 361
LETTERS = 'ABCDEFGHJKLMNOPQRST'

# nbt (b18/b28) layer names -> standard names (mirrors mapLayerName() in nnhead.cpp)
ALIAS = {
    'model.norm_trunkfinal': 'trunk/norm',
    'model.act_trunkfinal': 'trunk/actv',
    'model.policy_head.conv1p': 'p1/intermediate_conv/w',
    'model.policy_head.conv1g': 'g1/w',
    'model.policy_head.biasg': 'g1/norm',
    'model.policy_head.linear_g': 'matmulg2w',
    'model.policy_head.bias2': 'p1/norm',
    'model.policy_head.conv2p': 'p2/w',
    'model.policy_head.linear_pass': 'matmulpass',
    'model.value_head.conv1': 'v1/w',
    'model.value_head.bias1': 'v1/norm',
    'model.value_head.linear2': 'v2/w',
    'model.value_head.bias2': 'v2/b',
    'model.value_head.linear_valuehead': 'v3/w',
    'model.value_head.bias_valuehead': 'v3/b',
    'model.value_head.linear_miscvaluehead': 'sv3/w',
    'model.value_head.bias_miscvaluehead': 'sv3/b',
    'model.value_head.conv_ownership': 'vownership/w',
}
BN_NAMES = {'g1/norm', 'p1/norm', 'v1/norm', 'trunk/norm'}


def block_count(nums):
    if len(nums) == 6:
        return nums[0] * nums[1] * nums[2] * nums[3]
    if len(nums) == 2:
        return nums[0] * nums[1]
    if len(nums) == 1:
        return nums[0]
    return 0


def read_layers(path):
    raw = gzip.open(path, 'rb').read()
    pos = 0

    def nl():
        nonlocal pos
        i = raw.find(b'\n', pos)
        if i < 0:
            return None
        s = raw[pos:i].decode('ascii', 'replace').strip()
        pos = i + 1
        return s

    for _ in range(4):
        nl()
    if nl() != 'trunk':
        raise RuntimeError('not a trunk sidecar')
    nl()
    for _ in range(5):
        nl()

    out = {}
    while pos < len(raw):
        name = nl()
        if name is None:
            break
        if not name or not name[0].isalpha():
            continue
        name = ALIAS.get(name, name)
        # collect tokens until @BIN@ (ints and floats both appear)
        toks = []
        while pos < len(raw) and raw[pos:pos + 5] != b'@BIN@':
            i = raw.find(b'\n', pos)
            if i < 0:
                break
            t = raw[pos:i].decode('ascii', 'replace').strip()
            pos = i + 1
            try:
                toks.append(int(t))
            except ValueError:
                try:
                    toks.append(float(t))
                except ValueError:
                    # not a param line: this was the next layer's name; rewind
                    pos -= len(t.encode()) + 1
                    break
        if name in BN_NAMES and len(toks) >= 4:
            # name, c_in, epsilon, has_scale, has_bias + blocks
            c_in = int(toks[0])
            has_scale = int(toks[2])
            blocks = []
            need = ['mean', 'var', 'gamma', 'beta'] if has_scale else ['mean', 'var', 'beta']
            for bname in need:
                if raw[pos:pos + 5] != b'@BIN@':
                    break
                pos += 5
                blocks.append(np.frombuffer(raw, np.float32, count=c_in, offset=pos).copy())
                pos += c_in * 4
                if pos < len(raw) and raw[pos:pos + 1] == b'\n':
                    pos += 1
            # gamma is discarded by the C++ parser too
            arr = blocks[0] if len(blocks) < 3 else np.concatenate([blocks[0], blocks[1], blocks[-1]])
            out[name] = (toks, arr)
            continue
        nums = [t for t in toks if isinstance(t, int)]
        n = block_count(nums)
        arr = None
        if n > 0 and raw[pos:pos + 5] == b'@BIN@':
            pos += 5
            arr = np.frombuffer(raw, np.float32, count=n, offset=pos).copy()
            pos += n * 4
            if pos < len(raw) and raw[pos:pos + 1] == b'\n':
                pos += 1
        out[name] = (nums, arr)
    return out


def mish(x):
    sp = np.where(x > 0, x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    return x * np.tanh(sp)


def bn_act(x, norm_arr, eps, use_mish):
    C = norm_arr.size // 3
    mean, var, beta = norm_arr[:C], norm_arr[C:2 * C], norm_arr[2 * C:3 * C]
    k = 1.0 / np.sqrt(var + eps)
    y = x * k[:, None] + (beta - k * mean)[:, None]
    return mish(y) if use_mish else np.maximum(y, 0.0)


def conv1x1(x, w, outC, storedOutC=None):
    """w is stored [inC, storedOutC] with oc fastest; use channel 0 when the
    caller only wants 1 output (matches C++ outC=1 -- which, for a 2-channel
    weight, must still stride by storedOutC or it reads the wrong floats)."""
    so = storedOutC if storedOutC else outC
    W = w.reshape(-1, so)[:, :outC]
    return W.T @ x


def gpool(g1, mask, mask_sum):
    C = g1.shape[0]
    div, sq = mask_sum, np.sqrt(mask_sum)
    out = np.zeros(C * 3, np.float32)
    for c in range(C):
        p = g1[c]
        mean = p.sum() / div
        out[c] = mean
        out[c + C] = mean * (sq - 14.0) * 0.1
        out[c + 2 * C] = (p + (mask - 1.0)).max()
    return out


def vpool(v1, mask_sum):
    C = v1.shape[0]
    div, sq = mask_sum, np.sqrt(mask_sum)
    d = sq - 14.0
    out = np.zeros(C * 3, np.float32)
    for c in range(C):
        mean = v1[c].sum() / div
        out[c] = mean
        out[c + C] = mean * d * 0.1
        out[c + 2 * C] = mean * (d * d * 0.01 - 0.1)
    return out


def head(w, t, mask, mask_sum, eps, use_mish, cP1, cV1, cV2):
    p1 = conv1x1(t, w['p1/intermediate_conv/w'][1], cP1)
    g1 = conv1x1(t, w['g1/w'][1], cP1)
    g1 = bn_act(g1, w['g1/norm'][1], eps, use_mish)
    gp = gpool(g1, mask, mask_sum)
    p1 = p1 + (w['matmulg2w'][1].reshape(-1, cP1).T @ gp)[:, None]
    p1 = bn_act(p1, w['p1/norm'][1], eps, use_mish)
    # b18 stores p2/w and matmulpass with 2 outputs (base + optimism); take base.
    p2w = w['p2/w'][1]
    p2so = 2 if p2w.size == 2 * 48 else 1
    pol = conv1x1(p1, p2w, 1, p2so).reshape(-1)
    mpw = w['matmulpass'][1]
    mpso = 2 if mpw.size == 2 * 144 else 1
    passlog = float((mpw.reshape(-1, mpso)[:, :1].T @ gp)[0])

    v1 = conv1x1(t, w['v1/w'][1], cV1)
    v1 = bn_act(v1, w['v1/norm'][1], eps, use_mish)
    vp = vpool(v1, mask_sum)
    v2 = w['v2/w'][1].reshape(-1, cV2).T @ vp + w['v2/b'][1]
    v2 = mish(v2) if use_mish else np.maximum(v2, 0.0)
    val = w['v3/w'][1].reshape(-1, 3).T @ v2 + w['v3/b'][1]
    return pol, passlog, val


def show(name, p, passlog):
    p = np.asarray(p, np.float64)
    e = np.exp(p - p.max())
    ps = e / e.sum()
    i = int(np.argmax(p))
    print('%-10s argmax=%s%d (%.4f) pass=%.5f top5=%s' %
          (name, LETTERS[i % 19], i // 19 + 1, ps[i], passlog,
           [(LETTERS[j % 19] + str(j // 19 + 1), round(float(ps[j]), 4))
            for j in np.argsort(-p)[:5]]))
    return ps


def main():
    dbg = sys.argv[1] if len(sys.argv) > 1 else r'D:\DS\_tmp\dbg_head.bin'
    side = sys.argv[2] if len(sys.argv) > 2 else r'D:\DS\_tmp\b18_sidecar.bin.gz'
    fullp = sys.argv[3] if len(sys.argv) > 3 else r'D:\DS\_tmp\dbg_full.bin'

    raw = open(dbg, 'rb').read()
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
    print('blocks:', {k: v.size for k, v in blocks.items()})

    T, POL = blocks['T'], blocks['POL']
    nnX = nnY = 19
    C = T.size // (nnX * nnY)
    t = T.reshape(C, nnY * nnX)   # trunkBuf is already CHW (post NHWC->CHW)
    print('T: C=%d min=%.3f max=%.3f mean=%.3f' % (C, t.min(), t.max(), t.mean()))

    w = read_layers(side)
    missing = [k for k in ('p1/intermediate_conv/w', 'g1/w', 'g1/norm', 'matmulg2w',
                           'p1/norm', 'p2/w', 'matmulpass', 'v1/w', 'v1/norm',
                           'v2/w', 'v2/b', 'v3/w', 'v3/b') if k not in w or w[k][1] is None]
    print('missing/empty:', missing)
    if missing:
        print('layers found:', sorted(w.keys()))
        return

    mask = np.ones(AREA, np.float32)
    pol, passlog, val = head(w, t, mask, float(AREA), 1e-20, True, 48, 48, 128)
    ps_py = show('python', pol, passlog)
    ps_cpp = show('C++', POL[:AREA], float(POL[AREA]))

    fraw = open(fullp, 'rb').read()
    area2, polOff, valOff = struct.unpack_from('<3i', fraw, 0)
    f = np.frombuffer(fraw, np.float32, offset=12)
    fp = f[polOff:polOff + area2]
    print('full: min=%.4f max=%.4f sum=%.4f' % (fp[:area2].min(), fp[:area2].max(), fp[:area2].sum()))
    i = int(np.argmax(fp[:area2]))
    print('  argmax=%s%d (%.4f)' % (LETTERS[i % 19], i // 19 + 1, fp[i]))
    if fp[:area2].max() <= 1.5 and fp[:area2].min() >= -0.01:
        print('  corr(python, full)=%.6f  corr(C++, full)=%.6f' %
              (np.corrcoef(ps_py, fp[:area2])[0, 1], np.corrcoef(ps_cpp, fp[:area2])[0, 1]))
    else:
        print('  full looks like logits; corr(python, full)=%.6f' %
              np.corrcoef(pol, fp[:area2])[0, 1])
    print('  corr(python, C++)=%.6f' % np.corrcoef(pol, POL[:AREA])[0, 1])
    print('  value python=%s' % np.round(val, 4))


if __name__ == '__main__':
    main()
