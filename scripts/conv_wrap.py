"""Run snpe-onnx-to-dlc with a tolerant shutil.rmtree.

The converter's move_wrapper -> remove_external_file rmtree's a temp dir that
Windows still holds (CWD of a worker) and aborts the conversion. Swallow just
that cleanup failure so the dlc still gets written.
"""
import runpy
import shutil
import sys

_orig = shutil.rmtree

def _safe(path, *a, **k):
    try:
        _orig(path, *a, **k)
    except Exception as e:
        print(f"[wrap] rmtree({path}) ignored: {e}")

shutil.rmtree = _safe

TARGET = r"D:\DS\tools\qairt\qairt\2.51.0.260929\bin\x86_64-windows-msvc\snpe-onnx-to-dlc"
sys.argv[0] = TARGET
runpy.run_path(TARGET, run_name="__main__")
