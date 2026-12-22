#!/usr/bin/env bash
#
# Builds libfold_llm.so (llama.cpp behind our word scoring and JNI bridge) and the llama.cpp libraries it
# needs, and drops them into app/src/main/jniLibs/<abi>/.
#
# Like the sherpa-onnx and Bergamot libraries, the result is a reproducible build artifact and is not
# committed. Sources are fetched into tools/llm/build/, which is ignored as well.
#
# Usage:  tools/llm/build-android.sh [abi ...]      (default: arm64-v8a x86_64)
#
# x86_64 is there for the emulator the tests run on; it gets the plain CPU code and no GPU.
#
set -euo pipefail

LLAMA_COMMIT="7b923e60af99239b876f33c192b736623ab573cf"     # v1.2.0
OPENCL_HEADERS_COMMIT="8a97ebc88daa3495d6f57ec10bb515224400186f"  # v2025.07.22
OPENCL_LOADER_COMMIT="ad770a1b64c6b8d5f2ed4e153f22e4f45939f27f"   # v2025.07.22
MIN_SDK=28   # llama.cpp needs posix_spawn; on older phones the library does not load and the feature is off
if [ "$#" -gt 0 ]; then ABIS=("$@"); else ABIS=("arm64-v8a" "x86_64"); fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
WORK="$HERE/build"

SDK="${ANDROID_HOME:-$(grep '^sdk.dir=' "$REPO_ROOT/local.properties" | cut -d= -f2)}"
NDK_VERSION="$(grep '^ndk ' "$REPO_ROOT/gradle/tools.versions.toml" | sed -E 's/.*"(.*)".*/\1/')"
CMAKE_VERSION="$(grep '^cmake ' "$REPO_ROOT/gradle/tools.versions.toml" | sed -E 's/.*"(.*)".*/\1/')"
NDK="$SDK/ndk/$NDK_VERSION"
CMAKE="$SDK/cmake/$CMAKE_VERSION/bin/cmake"
NINJA="$SDK/cmake/$CMAKE_VERSION/bin/ninja"
TOOLS="$NDK/toolchains/llvm/prebuilt/linux-x86_64"
for tool in "$CMAKE" "$NINJA" "$TOOLS/bin/llvm-strip"; do
  [ -x "$tool" ] || { echo "Missing $tool — install NDK $NDK_VERSION and CMake $CMAKE_VERSION via the SDK manager." >&2; exit 1; }
done
JOBS="$(( $(nproc) / 2 > 0 ? $(nproc) / 2 : 1 ))"

fetch() { # url commit folder
  [ -d "$3/.git" ] || git init --quiet "$3"
  if [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" != "$2" ]; then
    git -C "$3" fetch --quiet --depth 1 "$1" "$2"
    git -C "$3" checkout --quiet "$2"
  fi
}
fetch https://github.com/ggml-org/llama.cpp "$LLAMA_COMMIT" "$WORK/llama.cpp"
fetch https://github.com/KhronosGroup/OpenCL-Headers "$OPENCL_HEADERS_COMMIT" "$WORK/OpenCL-Headers"
fetch https://github.com/KhronosGroup/OpenCL-ICD-Loader "$OPENCL_LOADER_COMMIT" "$WORK/OpenCL-ICD-Loader"

for ABI in "${ABIS[@]}"; do
  OUT="$WORK/out-$ABI"
  COMMON=(-G Ninja
    -DCMAKE_MAKE_PROGRAM="$NINJA"
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
    -DANDROID_ABI="$ABI" -DANDROID_PLATFORM="android-$MIN_SDK" -DANDROID_STL=c++_shared
    -DCMAKE_BUILD_TYPE=Release)
  if [ "$ABI" = arm64-v8a ]; then
    TRIPLE=aarch64-linux-android
    # Only to link against: the phone brings its own libOpenCL.so, which knows its GPU.
    "$CMAKE" -S "$WORK/OpenCL-ICD-Loader" -B "$WORK/out-opencl" "${COMMON[@]}" \
      -DOPENCL_ICD_LOADER_HEADERS_DIR="$WORK/OpenCL-Headers" -DBUILD_TESTING=OFF
    "$NINJA" -C "$WORK/out-opencl" -j "$JOBS" OpenCL
    EXTRA=(-DGGML_CPU_ALL_VARIANTS=ON -DGGML_CPU_KLEIDIAI=ON -DGGML_OPENCL=ON
      -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
      -DOpenCL_INCLUDE_DIR="$WORK/OpenCL-Headers" -DOpenCL_LIBRARY="$WORK/out-opencl/libOpenCL.so")
  else
    TRIPLE=x86_64-linux-android
    EXTRA=()
  fi
  "$CMAKE" -S "$HERE" -B "$OUT" "${COMMON[@]}" \
    -DLLAMA_SOURCE_DIR="$WORK/llama.cpp" \
    -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DGGML_LLAMAFILE=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    "${EXTRA[@]}"
  "$NINJA" -C "$OUT" -j "$JOBS"

  DEST="$REPO_ROOT/app/src/main/jniLibs/$ABI"
  mkdir -p "$DEST"
  rm -f "$DEST"/libggml*.so "$DEST"/libllama.so "$DEST"/libfold_llm.so
  find "$OUT" -type f \( -name 'libggml*.so' -o -name libllama.so -o -name libfold_llm.so \) | while read -r library; do
    "$TOOLS/bin/llvm-strip" --strip-unneeded -o "$DEST/$(basename "$library")" "$library"
  done
  "$TOOLS/bin/llvm-strip" --strip-unneeded -o "$DEST/libc++_shared.so" "$TOOLS/sysroot/usr/lib/$TRIPLE/libc++_shared.so"
  [ -f "$DEST/libfold_llm.so" ] || { echo "libfold_llm.so was not built for $ABI" >&2; exit 1; }
  echo "→ $DEST: $(cd "$DEST" && ls libggml*.so libllama.so libfold_llm.so libc++_shared.so | tr '\n' ' ')"
done
