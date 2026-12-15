#!/usr/bin/env bash
# Build llama-server with Metal (Apple GPU) enabled, self-contained in .deps/.
#
# llama.cpp commit is pinned to v1.1.1 (2026-12-04), which supports Qwen3-ASR
# audio (mtmd) and includes the fix for placing the transcription prompt in the
# system turn instead of beside the audio (#33135).
#
#   ./build-llama-server.sh              # build only
#   ./build-llama-server.sh --install    # build + copy to ./bin/
#
# Resulting binaries land in .deps/llama.cpp/build/bin and (with --install)
# ./bin/llama-server + ./bin/llama-quantize.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PINNED_LLAMA="1579b02545274244eb159d204218d8dfab37baf0"
SRC="$SCRIPT_DIR/.deps/llama.cpp"
BUILD="$SRC/build"

mkdir -p "$SRC"

STAMP="$SRC/.pin"
echo "==> 1/3 拉取 llama.cpp (pin $PINNED_LLAMA)"
if [ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$PINNED_LLAMA" ] && [ -f "$SRC/CMakeLists.txt" ]; then
  echo "      已存在 $SRC 且 pin 匹配, 跳过下载"
else
  echo "      下载 tarball (codeload.github.com)"
  TMP="$(mktemp -d)"
  curl -fL --retry 3 --connect-timeout 15 \
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$PINNED_LLAMA" \
    -o "$TMP/llama.cpp.tar.gz"
  # 清掉旧源码, 保留 build/ 以复用编译缓存
  find "$SRC" -mindepth 1 -maxdepth 1 ! -name build -exec rm -rf {} +
  tar -xzf "$TMP/llama.cpp.tar.gz" -C "$SRC" --strip-components=1
  echo "$PINNED_LLAMA" > "$STAMP"
  rm -rf "$TMP"
fi

echo "==> 2/3 配置编译 (GGML_METAL=ON)"
# 项目目录移动过的话旧 CMakeCache 指向失效路径, 必须清掉重建
if [ -f "$BUILD/CMakeCache.txt" ] && ! grep -q "CMAKE_HOME_DIRECTORY:INTERNAL=$SRC\$" "$BUILD/CMakeCache.txt"; then
  echo "      检测到失效的 CMakeCache, 清理 build/"
  rm -rf "$BUILD"
fi
cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_HTML=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_CURL=OFF
cmake --build "$BUILD" -j --target llama-server llama-quantize

BIN_SERVER="$BUILD/bin/llama-server"
BIN_QUANT="$BUILD/bin/llama-quantize"

echo "==> 3/3 产物"
if "$BIN_SERVER" --version 2>&1 | grep -q "built with"; then
  echo "      ✓ llama-server: $BIN_SERVER"
fi

if [ "${1:-}" = "--install" ]; then
  mkdir -p "$SCRIPT_DIR/bin"
  cp "$BIN_SERVER" "$SCRIPT_DIR/bin/llama-server"
  cp "$BIN_QUANT" "$SCRIPT_DIR/bin/llama-quantize"
  echo "      已安装到 $SCRIPT_DIR/bin/"
  # cmake 写入的是构建时的绝对 rpath, 目录一搬 dyld 就找不到 dylib;
  # 统一改写成相对路径, 让 bin/ 与 .deps/ 可以随项目整体移动。
  "$SCRIPT_DIR/fix-rpaths.sh"
fi

echo
echo "完成。用法:"
echo "  ./start-server.sh   # 默认拉起 ./bin/llama-server (Metal) + python 包装服务"
