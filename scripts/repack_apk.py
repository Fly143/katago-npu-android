"""Repack BadukAI with OUR engine libs, then sign it.

Entries:
  * libkatago.so / libkatago_without_snpe.so -> OUR engine (both slots; the app
    picks without_snpe for tflite models).
  * libLiteRt.so -> ADDED: the C-API LiteRT runtime. The engine's litertbackend
    falls back to openLib("libLiteRt.so") when the bundled libtensorflowlite.so
    lacks the TfLite C API, so shipping it inside the APK means clearing app
    data / re-importing models can never lose it.
  * libtensorflowlite.so stays ORIGINAL: libimgToSgf.so / libleelaz.so
    DT_NEEDED it with version nodes (replacing it broke their link step).
"""
import os
import shutil
import sys
import zipfile

SRC_APK = r"D:\DS\go\BadukAI_1.24.apk"
OUR_ENGINE = r"D:\DS\katago-npu-android\build-android\arm64-v8a\libkatago.so"
OUR_LITERT = r"D:\DS\katago-npu-android\runtime\lib\libLiteRt.so"
REPLACEMENTS = {
    "lib/arm64-v8a/libkatago.so": OUR_ENGINE,
    "lib/arm64-v8a/libkatago_without_snpe.so": OUR_ENGINE,
}
ADDITIONS = {
    "lib/arm64-v8a/libLiteRt.so": OUR_LITERT,
}
OUT_UNSIGNED = r"D:\DS\_tmp\badukai_patched_unsigned.apk"

def main():
    for p in list(REPLACEMENTS.values()) + list(ADDITIONS.values()):
        if not os.path.exists(p):
            print("missing:", p)
            return 1
    zin = zipfile.ZipFile(SRC_APK, "r")
    if os.path.exists(OUT_UNSIGNED):
        os.remove(OUT_UNSIGNED)
    replaced = set()
    added = set()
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
        existing = {i.filename for i in zin.infolist()}
        for name, src in ADDITIONS.items():
            if name in existing:
                continue
            data = open(src, "rb").read()
            zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zout.writestr(zi, data)
            added.add(name)
            print("added %s: %d bytes" % (name, len(data)))
    print("replaced:", sorted(replaced), "| added:", sorted(added),
          "| unsigned apk:", OUT_UNSIGNED, "%.1f MB" % (os.path.getsize(OUT_UNSIGNED) / 1e6))
    missing = set(REPLACEMENTS) - replaced
    if missing:
        print("NOT FOUND in apk:", missing)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
