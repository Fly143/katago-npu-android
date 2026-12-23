"""Run snpe-onnx-to-dlc with a tolerant shutil.rmtree.

Why this wrapper exists
-----------------------
1. The converter's move_wrapper -> remove_external_file rmtree's a temp dir
   that Windows still holds (CWD of a worker) and aborts the conversion.
   Swallow just that cleanup failure so the dlc still gets written.
2. Under a sandbox that denies delete, tempfile's usability probe
   (create + delete a file) fails and the converter aborts with
   "No usable temporary directory". Set KATAGO_TMP to pin the dir.

Usage
-----
    python scripts/conv_wrap.py <snpe-onnx-to-dlc args...>

Environment
-----------
    QAIRT_SDK   QAirT install dir. Default: <repo>/../tools/qairt/qairt/2.51.0.260929
    KATAGO_TMP  optional; pin tempfile.tempdir (needed under restricted sandboxes)
"""
import os
import runpy
import shutil
import sys
import tempfile

_tmp = os.environ.get("KATAGO_TMP")
if _tmp:
    os.makedirs(_tmp, exist_ok=True)
    tempfile.tempdir = _tmp

_orig = shutil.rmtree


def _safe(path, *a, **k):
    try:
        _orig(path, *a, **k)
    except Exception as e:
        print(f"[wrap] rmtree({path}) ignored: {e}")


shutil.rmtree = _safe

_here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_sdk = os.environ.get("QAIRT_SDK") or os.path.abspath(
    os.path.join(_here, "..", "tools", "qairt", "qairt", "2.51.0.260929"))
_target = os.path.join(_sdk, "bin", "x86_64-windows-msvc", "snpe-onnx-to-dlc")
if not os.path.exists(_target):
    raise SystemExit(
        f"snpe-onnx-to-dlc not found: {_target}\n"
        f"  set QAIRT_SDK to your QAirT install directory")

# 转换器 import qti.*，需要 $QAIRT_SDK/lib/python 在 sys.path 上。
# 外部设 PYTHONPATH 也行，但脚本自己保证更省事。
_pp = os.path.join(_sdk, "lib", "python")
if os.path.isdir(_pp) and _pp not in sys.path:
    sys.path.insert(0, _pp)

sys.argv[0] = _target
runpy.run_path(_target, run_name="__main__")