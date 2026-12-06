"""Clean D:\\DS\\_tmp: keep disassemblies + scripts + small text, drop weights/logs.

Keep:
  *disasm*, katago.dis, *.py, *.md, *.json, *.sh, *.asm, *.cfg,
  and any *.txt under 500 KB (info/nm/notes; error logs are bigger or matched below)

Delete:
  model/weight payloads (.dlc .onnx .tflite .pb .pt .pth .ckpt .tar .tar.gz
  .stage .astc .npy .bin .raw .gz), saved_model / export dirs,
  and anything named *log* / *dump* / *trace* regardless of extension.
"""
import os
import shutil
import sys

ROOT = r'D:\DS\_tmp'

KEEP_EXT = {'.py', '.md', '.json', '.sh', '.asm', '.cfg', '.txt', '.csv', '.sgf'}
DROP_EXT = {'.dlc', '.onnx', '.tflite', '.pb', '.pt', '.pth', '.ckpt', '.tar',
            '.stage', '.astc', '.bin', '.gz', '.npz', '.tflite.cache'}
# calibration payloads stay: int8 re-quantisation needs them (and regenerating
# them means replaying SGFs through the engine again).
KEEP_NAME_SUB = ('cal', 'spatial', 'global', 'mask', 'npz', 'npy')
DROP_NAME_SUB = ('log', 'dump', 'trace', 'saved_model', 'assets', 'variables')
MAX_KEEP_TXT = 500 * 1024


def keep(path, size):
    name = os.path.basename(path).lower()
    ext = os.path.splitext(name)[1]
    # disassemblies are sacred
    if 'disasm' in name or name in ('katago.dis',):
        return True
    if ext in ('.py', '.md', '.json', '.sh', '.asm', '.cfg'):
        return True
    if ext in ('.npy', '.raw') or any(k in name for k in ('cal', 'spatial_', 'global_', 'mask_')):
        return True
    if ext == '.txt' and size <= MAX_KEEP_TXT and not any(k in name for k in ('log', 'dump')):
        return True
    if ext in DROP_EXT:
        return False
    if any(k in name for k in DROP_NAME_SUB):
        return False
    # unknown extension: keep small, drop large
    return size <= 64 * 1024


def main():
    dry = '--go' not in sys.argv
    kept = dropped = 0
    kept_b = dropped_b = 0
    drop_dirs = []
    for dirpath, dirnames, filenames in os.walk(ROOT, topdown=True):
        for d in list(dirnames):
            dn = d.lower()
            if any(k in dn for k in ('saved_model', 'variables', 'assets')):
                drop_dirs.append(os.path.join(dirpath, d))
                dirnames.remove(d)
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            if keep(p, sz):
                kept += 1
                kept_b += sz
            else:
                dropped += 1
                dropped_b += sz
                if not dry:
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    for d in drop_dirs:
        if not dry:
            shutil.rmtree(d, ignore_errors=True)
    print('%s  keep %d files %.1f GB   drop %d files %.1f GB' %
          ('DRY ' if dry else 'DONE', kept, kept_b / 1e9, dropped, dropped_b / 1e9))
    if drop_dirs:
        print('  drop dirs: %d' % len(drop_dirs))


if __name__ == '__main__':
    main()
