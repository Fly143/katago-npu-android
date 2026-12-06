# --- data files these scripts consume (produced on-device by the engine) ---
#   KATAGO_HEAD_DBG=<f>       -> T/P1/G1/GP/V1/VP/POL (+P1RAW/G1RAW) head intermediates
#   KATAGO_INPUT_DUMP=<f>     -> SP/GL/MK input bytes the engine actually fed
#   KATAGO_RAW_DUMP=<f>       -> raw outputs + post-blend policyProbs
#   KATAGO_SNPE_CODE_DUMP=<f> -> header {n,stepFor0,signed} + raw int8 codes
# Pull them with adb, then run e.g.:
#   python scripts/iso_head.py   <head.dbg> <sidecar.bin.gz> <raw.bin>
#   python scripts/iso_trunk.py  # device trunk vs PC snpe-net-run, same input
#   python scripts/diff_head.py  # layer-by-layer C++ vs Python head
"""Device T vs PC trunk, same input: isolates whether the trunk (dlc export) is wrong."""
import os
import struct
import subprocess
import sys

import numpy as np

SDK = r'D:\DS\tools\qairt\qairt\2.51.0.260929'
NETRUN = os.path.join(SDK, 'bin', 'x86_64-windows-msvc', 'snpe-net-run.exe')
DLC = r'D:\DS\_tmp\b18_trunk_i8.dlc'
INP = r'D:\DS\_tmp\dbg_input.bin'
HEAD = r'D:\DS\_tmp\dbg_head.bin'
WORK = r'D:\DS\_tmp\iso_trunk'


def read_input_dump(path):
    raw = open(path, 'rb').read()
    nnX, nnY, sym = struct.unpack_from('<3i', raw, 0)
    pos = 12
    blocks = {}
    while pos + 16 <= len(raw):
        tag = raw[pos:pos + 8].rstrip(b'\x00').decode('ascii', 'replace')
        (n,) = struct.unpack_from('<q', raw, pos + 8)
        pos += 16
        blocks[tag] = np.frombuffer(raw, np.float32, count=n, offset=pos).copy()
        pos += n * 4
    return nnX, nnY, sym, blocks


def read_head_dump(path):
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


def main():
    nnX, nnY, sym, inp = read_input_dump(INP)
    print('input: %dx%d sym=%d  SP=%d GL=%d MK=%d' %
          (nnX, nnY, sym, inp['SP'].size, inp['GL'].size, inp['MK'].size))

    os.makedirs(WORK, exist_ok=True)
    # snpe-net-run input_list order = SNPE input order: Mask, Spatial, Global
    paths = {}
    for tag, shape in (('MK', (1, 19, 19, 1)), ('SP', (1, 19, 19, 22)), ('GL', (1, 1, 1, 19))):
        p = os.path.join(WORK, tag + '.raw')
        arr = inp[tag].reshape(shape)
        arr.astype(np.float32).tofile(p)
        paths[tag] = p
    lst = os.path.join(WORK, 'list.txt')
    with open(lst, 'w') as f:
        f.write('%s %s %s\n' % (paths['MK'], paths['SP'], paths['GL']))

    env = dict(os.environ)
    env['PATH'] = os.path.join(SDK, 'lib', 'x86_64-windows-msvc') + os.pathsep + env.get('PATH', '')
    r = subprocess.run([NETRUN, '--container', DLC, '--input_list', lst,
                        '--output_dir', os.path.join(WORK, 'out')],
                       capture_output=True, text=True, env=env)
    print('snpe-net-run rc=%d' % r.returncode)

    outp = os.path.join(WORK, 'out', 'Result_0', 'model.blocks.17', '911.raw')
    if not os.path.exists(outp):
        # find any raw
        cands = []
        for root, _, files in os.walk(os.path.join(WORK, 'out')):
            for fn in files:
                if fn.endswith('.raw'):
                    cands.append(os.path.join(root, fn))
        if not cands:
            print('no output; log tail:', (r.stdout or '')[-500:], (r.stderr or '')[-500:])
            return
        outp = cands[0]
    t_pc = np.fromfile(outp, np.float32)
    print('PC trunk: n=%d min=%.4f max=%.4f mean=%.4f' %
          (t_pc.size, t_pc.min(), t_pc.max(), t_pc.mean()))

    # apply trunk/norm + MISH to the PC output so it matches the dumped stage
    sys.path.insert(0, r'D:\DS\_tmp')
    from iso_head import read_layers, mish
    w = read_layers(r'D:\DS\_tmp\b18_sidecar.bin.gz')
    tn = w['trunk/norm'][1]
    C = tn.size // 3
    mean, var, beta = tn[:C], tn[C:2 * C], tn[2 * C:3 * C]
    k = 1.0 / np.sqrt(var + 1e-20)
    t2 = t_pc.reshape(19, 19, C).transpose(2, 0, 1).reshape(C, -1)
    t2 = t2 * k[:, None] + (beta - k * mean)[:, None]
    t2 = mish(t2)
    t_pc_bn = t2.reshape(C, 19, 19).transpose(1, 2, 0).reshape(-1)
    print('PC trunk after BN+MISH: min=%.4f max=%.4f mean=%.4f' %
          (t_pc_bn.min(), t_pc_bn.max(), t_pc_bn.mean()))

    dev = read_head_dump(HEAD)['T']
    print('device T: n=%d min=%.4f max=%.4f mean=%.4f' %
          (dev.size, dev.min(), dev.max(), dev.mean()))
    # device T is CHW (trunkBuf); convert the PC NHWC result to CHW
    # try every plausible layout pairing -- a transpose mistake gives corr~0 while
    # leaving min/max/mean untouched, so it must be ruled out explicitly.
    dev2 = dev.reshape(C, 19, 19)
    pc2 = t_pc_bn.reshape(19, 19, C).transpose(2, 0, 1)   # CHW
    variants = {
        'CHW vs CHW': (dev2.reshape(-1), pc2.reshape(-1)),
        'CHW vs HWC': (dev2.reshape(-1), t_pc_bn.reshape(-1)),
        'HWC vs CHW': (dev2.transpose(1, 2, 0).reshape(-1), pc2.reshape(-1)),
        'HWC vs HWC': (dev2.transpose(1, 2, 0).reshape(-1), t_pc_bn.reshape(-1)),
    }
    best = None
    for name, (a, b) in variants.items():
        if a.size != b.size:
            continue
        c = float(np.corrcoef(a, b)[0, 1])
        d = float(np.abs(a - b).mean())
        print('  %-24s corr=%.6f  |diff|=%.4f' % (name, c, d))
        if best is None or c > best[1]:
            best = (name, c)
    print('=> best: %s corr=%.6f' % best)

    # decisive: run the Python head on the PC trunk; Q4 means PC trunk is right
    sys.path.insert(0, r'D:\DS\_tmp')
    from iso_head import read_layers, head, show
    w = read_layers(r'D:\DS\_tmp\b18_sidecar.bin.gz')
    import numpy as _np
    mask = _np.ones(361, _np.float32)
    t_chw = t_pc_bn.reshape(19, 19, C).transpose(2, 0, 1).reshape(C, -1)
    pol, passlog, val = head(w, t_chw, mask, 361.0, 1e-20, True, 48, 48, 128)
    show('py(PC trunk)', pol, passlog)
    t_dev = dev.reshape(C, 361)
    pol2, pass2, val2 = head(w, t_dev, mask, 361.0, 1e-20, True, 48, 48, 128)
    show('py(dev trunk)', pol2, pass2)


if __name__ == '__main__':
    main()
