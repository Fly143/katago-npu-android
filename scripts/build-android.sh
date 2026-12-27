#!/usr/bin/env bash
# 交叉编译 katago 引擎为 Android arm64-v8a。
#
# 产物是 PIE 可执行文件（不是 .so），改名 libkatago.so 放进 APK 的
# lib/<abi>/，由 App 以子进程方式拉起。理由见 docs/architecture.md。
#
# 用法：
#   scripts/build-android.sh                      # HYBRID（Eigen + TFLite/QNN + SNPE）
#   BACKEND=EIGEN scripts/build-android.sh        # 纯 CPU，无外部依赖
#   ABI=arm64-v8a BACKEND=HYBRID scripts/build-android.sh
#
# 可用环境变量覆盖：NDK / EIGEN3_INCLUDE_DIRS / BUILD_DIR / EXTRA_CMAKE_ARGS
#   NO_STRIP=1  保留符号表，产出调试版（~94MB，用于崩溃回溯）
#
# 大棋盘版（50x50）单独编译，与标准版共存：
#   EXTRA_CMAKE_ARGS="-DUSE_BIGGER_BOARDS_EXPENSIVE=1" \
#     BUILD_DIR="$PWD/build-android-big/arm64-v8a" scripts/build-android.sh
# 注意 BUILD_DIR 要**含 ABI 子目录**（脚本直接 cd 进去）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="$REPO_ROOT/cpp"

# CMake / Ninja / NDK 是原生 Windows 程序，不认 MSYS 的 /d/... 路径，
# 统一转成 Windows 风格。NDK / Eigen 的默认值已是 Windows 风格，无需转换。
if command -v cygpath >/dev/null 2>&1; then
  to_win() { cygpath -w "$1"; }
else
  to_win() { echo "$1"; }
fi
SRC_DIR="$(to_win "$SRC_DIR")"

ABI="${ABI:-arm64-v8a}"
BACKEND="${BACKEND:-HYBRID}"
NDK="${NDK:?请设置 NDK 环境变量指向 Android NDK r27c}"
EIGEN3_INCLUDE_DIRS="${EIGEN3_INCLUDE_DIRS:?请设置 EIGEN3_INCLUDE_DIRS 指向 Eigen 3.4.0}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-android/$ABI}"

# Android 33 (Android 13)。NDK r27c 支持到 API 35。
ANDROID_PLATFORM="${ANDROID_PLATFORM:-android-33}"

CMAKE="${CMAKE:-cmake}"
NINJA="${NINJA:-ninja}"

command -v "$CMAKE" >/dev/null 2>&1 || {
  echo "错误：找不到 cmake。安装：pip install cmake ninja" >&2
  exit 1
}
[ -f "$NDK/build/cmake/android.toolchain.cmake" ] || {
  echo "错误：NDK 不在 $NDK（需要 build/cmake/android.toolchain.cmake）" >&2
  exit 1
}

# EXTRA_CMAKE_ARGS lets one build pass extra -D flags (e.g.
# -DUSE_BIGGER_BOARDS_EXPENSIVE=1 for the50x50 engine) together with a
# separate BUILD_DIR, so both variants coexist.
CMAKE_ARGS=(
  -G Ninja
  -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
  -DANDROID_ABI="$ABI"
  -DANDROID_PLATFORM="$ANDROID_PLATFORM"
  -DCMAKE_BUILD_TYPE=Release
  -DUSE_BACKEND="$BACKEND"
  -DEIGEN3_INCLUDE_DIRS="$EIGEN3_INCLUDE_DIRS"
)
if [ -n "${EXTRA_CMAKE_ARGS:-}" ]; then
  # shellcheck disable=SC2206
  CMAKE_ARGS+=($EXTRA_CMAKE_ARGS)
fi

# HYBRID 分支的 USE_LITERT_BACKEND / USE_SNPE_BACKEND 编译宏由 CMakeLists
# 在 USE_BACKEND=HYBRID 时自动添加（cpp/CMakeLists.txt 约 1690 行），
# 脚本不需要额外传参。TFLite 与 SNPE 运行库都是运行期 dlopen，构建期零依赖。

echo "==> 配置 $BACKEND / $ABI -> $BUILD_DIR"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
"$CMAKE" "${CMAKE_ARGS[@]}" "$SRC_DIR"

echo "==> 编译"
"$NINJA" -j "${JOBS:-4}"

OUT="$BUILD_DIR/katago"
if [ -f "$OUT" ]; then
  echo "==> 完成：$OUT ($(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") 字节)"
  # strip 符号表，从 ~90MB 降到 ~8MB（对齐参考引擎 7.9MB）
  # NO_STRIP=1 保留符号表，产出调试版（~94MB），用于崩溃回溯。
  if [ -n "${NO_STRIP:-}" ]; then
    echo "==> NO_STRIP=1，跳过 strip（调试版）"
  elif [ -x "$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/llvm-strip.exe" ]; then
    # strip 到临时文件（Windows 上直接改原文件会 Permission denied）
    "$NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/llvm-strip.exe" -o "$OUT.stripped" "$OUT" 2>/dev/null || true
    [ -f "$OUT.stripped" ] && mv -f "$OUT.stripped" "$OUT"
    echo "==> 已 strip：$(stat -c%s "$OUT" 2>/dev/null || stat -f%z "$OUT") 字节"
  fi
  # 打包成 APK 里要的名字：libkatago.so
  cp "$OUT" "$BUILD_DIR/libkatago.so"
  echo "==> 已复制为 $BUILD_DIR/libkatago.so"
else
  echo "错误：编译结束但没找到 $OUT" >&2
  exit 1
fi