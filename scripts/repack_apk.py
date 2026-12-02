"""Repack BadukAI with OUR libkatago.so, then sign it.

Only lib/arm64-v8a/libkatago.so is replaced; everything else is copied
verbatim (same order, same compression method), so the result differs from the
original APK in exactly one entry.
"""
import os
import shutil
import sys
import zipfile

SRC_APK = r"D:\DS\go\BadukAI_1.24.apk"
OUR_ENGINE = r"D:\DS\katago-npu-android\build-android\arm64-v8a\libkatago.so"
# C-API TFLite runtime (libLiteRt.so exports the full TfLite* C API) shipped
# under the native name so the engine's "libtensorflowlite.so" dlopen succeeds.
OUR_TFLITE = r"D:\DS\katago-npu-android\runtime\lib\libLiteRt.so"
REPLACEMENTS = {
    "lib/arm64-v8a/libkatago.so": OUR_ENGINE,
    "lib/arm64-v8a/libtensorflowlite.so": OUR_TFLITE,
}
OUT_UNSIGNED = r"D:\DS\_tmp\badukai_patched_unsigned.apk"

def main():
    for p in REPLACEMENTS.values():
        if not os.path.exists(p):
            print("missing:", p)
            return 1
    zin = zipfile.ZipFile(SRC_APK, "r")
    if os.path.exists(OUT_UNSIGNED):
        os.remove(OUT_UNSIGNED)
    replaced = set()
    with zipfile.ZipFile(OUT_UNSIGNED, "w", allowZip64=True) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename in REPLACEMENTS:
                data = open(REPLACEMENTS[info.filename], "rb").read()
                replaced.add(info.filename)
                print("replaced %s: %d -> %d bytes" % (info.filename, info.file_size, len(data)))
            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
            zi.compress_type = info.compress_type
            zi.external_attr = info.external_attr
            zi.internal_attr = info.internal_attr
            zi.create_system = info.create_system
            zout.writestr(zi, data)
    print("replaced entries:", sorted(replaced), "| unsigned apk:", OUT_UNSIGNED,
          "%.1f MB" % (os.path.getsize(OUT_UNSIGNED) / 1e6))
    missing = set(REPLACEMENTS) - replaced
    if missing:
        print("NOT FOUND in apk:", missing)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
