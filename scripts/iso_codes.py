# --- data files these scripts consume (produced on-device by the engine) ---
#   KATAGO_HEAD_DBG=<f>       -> T/P1/G1/GP/V1/VP/POL (+P1RAW/G1RAW) head intermediates
#   KATAGO_INPUT_DUMP=<f>     -> SP/GL/MK input bytes the engine actually fed
#   KATAGO_RAW_DUMP=<f>       -> raw outputs + post-blend policyProbs
#   KATAGO_SNPE_CODE_DUMP=<f> -> header {n,stepFor0,signed} + raw int8 codes
# Pull them with adb, then run e.g.:
#   python scripts/iso_head.py   <head.dbg> <sidecar.bin.gz> <raw.bin>
#   python scripts/iso_trunk.py  # device trunk vs PC snpe-net-run, same input
#   python scripts/diff_head.py  # layer-by-layer C++ vs Python head
"""Is the HTP int8 output wrong because we dequantize wrong, or because HTP computes
something different from the CPU runtime?

  - device codes -> dequantize with the engine's own params -> values
  - PC snpe-net-run on the same input -> floats -> codes (using the same params)
  - if the code HISTOGRAMS match, execution agrees and only the reading is wrong;
    if they do not, HTP itself differs.
"""
import os
import struct
import subprocess

import numpy as np

SDK = r'D:\DS\tools\qairt\qairt\2.51.0.260929'
NETRUN = os.path.join(SDK, 'bin', 'x86_64-windows-msvc', 'snpe-net-run.exe')
I8 = r'D:\DS\_tmp\b18_trunk_i8.dlc'
CODES = r'D:\DS\_tmp\dbg_codes.bin'
INP = r'D:\DS\_tmp\dbg_input.bin'
WORK = r'D:\DS\_tmp\iso_codes'


def read_input(path):
    raw = open(path, 'rb').read()
    pos = 12  # nnX, nnY, symmetry (symmetry was added later; tolerate either)
    blocks = {}
    # try with symmetry first
    for start in (16, 12):
        pos = start
        blocks = {}
        try:
            while pos + 16 <= len(raw):
                tag = raw[pos:pos + 8].rstrip(b'\x00').decode('ascii', 'replace')
                (n,) = struct.unpack_from('<q', raw, pos + 8)
                pos += 16
                if n <= 0 or n > 10 ** 6:
                    blocks = {}
                    break
                blocks[tag] = np.frombuffer(raw, np.float32, count=n, offset=pos).copy()
                pos += n * 4
        except Exception:
            blocks = {}
        if 'SP' in blocks:
            return blocks
    raise RuntimeError('cannot parse input dump')


def main():
    raw = open(CODES, 'rb').read()
    n, stepFor0, signed = struct.unpack_from('<3i', raw, 0)
    codes_u = np.frombuffer(raw, np.uint8, count=n, offset=12).astype(np.int32)
    print('device codes: n=%d stepFor0=%d signed=%d' % (n, stepFor0, signed))
    print('  raw byte  min=%d max=%d mean=%.2f' % (codes_u.min(), codes_u.max(), codes_u.mean()))
    hist = np.bincount(codes_u, minlength=256)
    nz = np.nonzero(hist)[0]
    print('  distinct codes=%d  range=[%d..%d]' % (nz.size, nz.min(), nz.max()))
    print('  top10 codes:', [(int(c), int(hist[c])) for c in np.argsort(-hist)[:10]])

    # signed view (what the engine used before KATAGO_SNPE_TF_UNSIGNED)
    codes_s = np.where(codes_u >= 128, codes_u - 256, codes_u)
    print('  signed view: min=%d max=%d mean=%.2f' % (codes_s.min(), codes_s.max(), codes_s.mean()))

    # ---- PC reference ----
    inp = read_input(INP)
    os.makedirs(WORK, exist_ok=True)
    paths = {}
    for tag, shape in (('MK', (1, 19, 19, 1)), ('SP', (1, 19, 19, 22)), ('GL', (1, 1, 1, 19))):
        p = os.path.join(WORK, tag + '.raw')
        inp[tag].reshape(shape).astype(np.float32).tofile(p)
        paths[tag] = p
    lst = os.path.join(WORK, 'list.txt')
    with open(lst, 'w') as f:
        f.write('%s %s %s\n' % (paths['MK'], paths['SP'], paths['GL']))
    env = dict(os.environ)
    env['PATH'] = os.path.join(SDK, 'lib', 'x86_64-windows-msvc') + os.pathsep + env.get('PATH', '')
    subprocess.run([NETRUN, '--container', I8, '--input_list', lst,
                    '--output_dir', os.path.join(WORK, 'out')], capture_output=True, env=env)
    outs = []
    for root, _, files in os.walk(os.path.join(WORK, 'out')):
        for fn in files:
            if fn.endswith('.raw'):
                outs.append(os.path.join(root, fn))
    if not outs:
        print('PC run produced no output')
        return
    pc = np.fromfile(outs[0], np.float32)
    print('PC int8 out: n=%d min=%.4f max=%.4f mean=%.4f std=%.4f' %
          (pc.size, pc.min(), pc.max(), pc.mean(), pc.std()))

    # dequantize device codes the way the engine does
    vals = (codes_u.astype(np.float64) - stepFor0)  # placeholder; step comes from params
    # step is not in the dump header; recover it from the engine's reported min/step pair
    # by matching ranges: use the ratio of the two spreads instead.
    dev = codes_s.astype(np.float64)
    print()
    print('correlation device-codes vs PC-floats (monotone in value):')
    if dev.size == pc.size:
        # rank correlation is invariant to any affine dequant
        # rank correlation without scipy
        rd = dev.argsort().argsort().astype(np.float64)
        rp = pc.argsort().argsort().astype(np.float64)
        rho = float(np.corrcoef(rd, rp)[0, 1])
        print('  spearman rho = %.6f' % rho)
        print('  pearson      = %.6f' % np.corrcoef(dev, pc)[0, 1])
    print()
    print('=> rho ~1 : HTP executed the same thing, only our dequant params are wrong')
    print('=> rho ~0 : HTP executed differently')


if __name__ == '__main__':
    main()
