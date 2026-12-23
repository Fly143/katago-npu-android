#!/usr/bin/env bash
# setup-native-deps.sh -- 为 build-win.bat 准备 Eigen / zlib / protobuf。
#
# 为什么需要这个脚本
# ------------------
# TF3 必须用自建的 katago.exe（含 RoPE split-half 修复），而 build-win.bat
# 需要三个外部依赖。手工找版本、找下载地址、猜目录结构很烦，这个脚本把
# 能自动下载的（Eigen / zlib）直接装好，装不了的（protobuf 要编译）给出
# 明确的一步一步指引。
#
# 用法
# ----
#   bash scripts/setup-native-deps.sh              # 装到默认位置（推荐）
#   bash scripts/setup-native-deps.sh --check      # 只检查，不下载
#   bash scripts/setup-native-deps.sh --force      # 已存在也重装
#   DEST=D:/deps bash scripts/setup-native-deps.sh # 装到别处
#
# 环境变量
# --------
#   DEST           依赖根目录，默认 <repo>/../tools
#   ZLIB_ROOT      zlib 目标目录，默认 <DEST>/zlib
#   PROTOBUF_ROOT  protobuf 目标目录，默认 <DEST>/protobuf/install
#   PROTOBUF_VER   protobuf 版本，默认 3.21.12（与实测一致）
#   PROTOBUF_URL   protobuf 源码包直链（留空用 GitHub release）
#
# 产物
# ----
#   <DEST>/eigen-3.4.0/Eigen/...
#   <DEST>/zlib/{include,lib,bin}/...
#   <DEST>/protobuf/install/{include,lib}/...   （需手工或 vcpkg）
#
# 装完之后直接跑：cd <repo> && build-win.bat

set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${DEST:-$(cd "$REPO/.." && pwd)/tools}"
# 先记调用方是否显式给了 ZLIB_ROOT（用于查找顺序），再赋默认值
ZLIB_ROOT_ENV="${ZLIB_ROOT:-}"
ZLIB_ROOT="${ZLIB_ROOT:-$DEST/zlib}"
PROTOBUF_ROOT="${PROTOBUF_ROOT:-$DEST/protobuf/install}"
PROTOBUF_VER="${PROTOBUF_VER:-3.21.12}"
EIGEN_VER="3.4.0"
EIGEN_URL="https://gitlab.com/libeigen/eigen/-/archive/${EIGEN_VER}/eigen-${EIGEN_VER}.tar.gz"
ZLIB_VER="1.3.1"
ZLIB_URL="https://zlib.net/fossils/zlib-${ZLIB_VER}.tar.gz"

CHECK_ONLY=0
FORCE=0
for a in "$@"; do
  case "$a" in
    --check) CHECK_ONLY=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "未知参数: $a" >&2; exit 1 ;;
  esac
done

# Windows 上下载用 curl，解压用 tar（Git Bash 自带 bsdtar，支持 zip/tar.gz）
have() { command -v "$1" >/dev/null 2>&1; }
have curl || { echo "ERROR: 需要 curl" >&2; exit 1; }
have tar  || { echo "ERROR: 需要 tar" >&2; exit 1; }

say()  { printf '\033[1m==>\033[0m %s\n' "$*"; }
ok()   { printf '  \033[32mOK\033[0m   %s\n' "$*"; }
warn() { printf '  \033[33m!!\033[0m   %s\n' "$*"; }
bad()  { printf '  \033[31mXX\033[0m   %s\n' "$*"; }

fetch() {  # fetch <url> <dest-file>
  local url="$1" out="$2"
  if [ -s "$out" ]; then say "已有 $out，跳过下载"; return 0; fi
  say "下载 $(basename "$out")"
  curl -sL --retry 3 --max-time 900 -o "$out.part" "$url" || { rm -f "$out.part"; return 1; }
  mv "$out.part" "$out"
  ok "$(basename "$out")  $(wc -c < "$out" | tr -d ' ') bytes"
}

# ---------------------------------------------------------------- Eigen
setup_eigen() {
  local dir="$DEST/eigen-$EIGEN_VER"
  echo
  say "Eigen $EIGEN_VER  ->  $dir"
  if [ -f "$dir/Eigen/Core" ] && [ "$FORCE" = 0 ]; then ok "已存在"; return 0; fi
  if [ "$CHECK_ONLY" = 1 ]; then warn "缺失（--check 模式不下载）"; return 1; fi
  local tgz="$DEST/eigen-$EIGEN_VER.tar.gz"
  fetch "$EIGEN_URL" "$tgz" || return 1
  mkdir -p "$DEST"
  say "解压"
  tar -xzf "$tgz" -C "$DEST" || return 1
  [ -f "$dir/Eigen/Core" ] && ok "Eigen/Core 就位" || { bad "解压后找不到 Eigen/Core"; return 1; }
}

# ----------------------------------------------------------------- zlib
# zlib 的查找顺序跟 build-win.bat 一致：
#   1. ZLIB_ROOT 环境变量
#   2. <DEST>/zlib（本脚本装的）
#   3. 系统常见位置（vcpkg / 手工装的）
zlib_find() {
  local cands=()
  [ -n "${ZLIB_ROOT_ENV:-}" ] && cands+=("$ZLIB_ROOT_ENV")
  cands+=("$ZLIB_ROOT")
  cands+=("/c/Program Files (x86)/zlib" "/c/Program Files/zlib")
  [ -n "${VCPKG_ROOT:-}" ] && cands+=("$VCPKG_ROOT/installed/x64-windows")
  local d
  for d in "${cands[@]}"; do
    [ -f "$d/include/zlib.h" ] && { echo "$d"; return 0; }
  done
  return 1
}

setup_zlib() {
  local found
  if found="$(zlib_find)"; then
    echo
    say "zlib  ->  $found"
    [ "$found" = "$ZLIB_ROOT" ] || warn "用的是现有位置（不是 $ZLIB_ROOT）"
    ok "zlib.h 就位"
    return 0
  fi
  echo
  say "zlib $ZLIB_VER  ->  $ZLIB_ROOT"
  if [ "$CHECK_ONLY" = 1 ]; then warn "缺失（--check 模式不下载）"; return 1; fi
  local tgz="$DEST/zlib-$ZLIB_VER.tar.gz" src="$DEST/zlib-$ZLIB_VER"
  fetch "$ZLIB_URL" "$tgz" || return 1
  mkdir -p "$DEST"
  tar -xzf "$tgz" -C "$DEST" || return 1
  say "构建 zlib（cmake）"
  if ! have cmake; then
    warn "没有 cmake，无法编译 zlib"
    warn "请手工把 zlib 的 include/ 和 lib/ 放到 $ZLIB_ROOT"
    return 1
  fi
  cmake -S "$src" -B "$src/build" -DCMAKE_INSTALL_PREFIX="$ZLIB_ROOT" \
        -DCMAKE_BUILD_TYPE=Release >/dev/null || { bad "cmake configure 失败"; return 1; }
  cmake --build "$src/build" --target install -j 8 >/dev/null || { bad "编译失败"; return 1; }
  [ -f "$ZLIB_ROOT/include/zlib.h" ] && ok "zlib.h 就位" || { bad "安装后找不到 zlib.h"; return 1; }
}

# ------------------------------------------------------------- protobuf
setup_protobuf() {
  echo
  say "protobuf $PROTOBUF_VER  ->  $PROTOBUF_ROOT"
  if [ -f "$PROTOBUF_ROOT/lib/libprotobuf.lib" ] || [ -f "$PROTOBUF_ROOT/lib/libprotobuf.a" ]; then
    ok "已存在"; return 0
  fi
  if [ "$CHECK_ONLY" = 1 ]; then warn "缺失（--check 模式不下载）"; return 1; fi

  warn "protobuf 需要编译（约 15-25 分钟），脚本不静默执行。"
  echo
  echo "  三条路，任选一条："
  echo
  echo "  A. vcpkg（最省事，如果你已经装了 vcpkg）"
  echo "       vcpkg install protobuf:x64-windows"
  echo "       set PROTOBUF_ROOT=%VCPKG_ROOT%\\installed\\x64-windows"
  echo "       （同时把 ZLIB_ROOT 也指到同一目录，vcpkg 会带上 zlib）"
  echo
  echo "  B. 源码编译（约 20 分钟，产物落在 $PROTOBUF_ROOT）"
  echo "       curl -L -o pb.tar.gz https://github.com/protocolbuffers/protobuf/releases/download/v${PROTOBUF_VER}/protobuf-cpp-${PROTOBUF_VER}.tar.gz"
  echo "       tar -xzf pb.tar.gz"
  echo "       cmake -S protobuf-${PROTOBUF_VER}/cmake -B pb-build \\"
  echo "             -DCMAKE_INSTALL_PREFIX=\"$PROTOBUF_ROOT\" -Dprotobuf_BUILD_TESTS=OFF"
  echo "       cmake --build pb-build --target install -j 8"
  echo
  echo "  C. 借现成的：从任何一台已经跑通 build-win 的机器上，"
  echo "      把 <repo>/../tools/protobuf/install 整个目录拷过来"
  echo
  return 1
}

# ------------------------------------------------------------------ main
echo "仓库根: $REPO"
echo "依赖根: $DEST"
[ "$CHECK_ONLY" = 1 ] && echo "模式: 只检查"
[ "$FORCE" = 1 ] && echo "模式: 强制重装"

rc=0
setup_eigen      || rc=1
setup_zlib       || rc=1
setup_protobuf   || rc=1

echo
if [ "$rc" = 0 ]; then
  say "三个依赖都齐了。下一步："
  echo "  cd \"$REPO\" && build-win.bat"
  echo "  python scripts/build_tf3_fp16.py <kata1-tf3-*.bin.gz>"
else
  say "还有依赖没就绪（见上面的 XX / !! 行）。"
  echo "  protobuf 那步按 A/B/C 任选一条做完，再跑："
  echo "  bash scripts/setup-native-deps.sh --check"
fi
exit $rc