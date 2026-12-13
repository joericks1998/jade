#!/usr/bin/env sh
# Builds the linker `jade build` runs, from an LLVM 18 install's static LLD and
# LLVM libraries.
#
# Usage: compiler/ld/build.sh <llvm-prefix> <output>
#   <llvm-prefix>  an LLVM 18 install with LLD's static libraries, such as
#                  /usr/lib/llvm-18 with liblld-18-dev, or $(brew --prefix llvm@18)
#   <output>       the program to write; name it ld.lld on Linux, ld64.lld on macOS
set -eu

prefix="$1"
out="$2"
here="$(cd "$(dirname "$0")" && pwd)"
config="$prefix/bin/llvm-config"

# LLVM's own flags, so this file agrees with how LLVM was built about the
# language level, RTTI and the standard library.
cxxflags="$("$config" --cxxflags)"
libdir="$("$config" --libdir)"
llvm_libs="$("$config" --link-static --libs)"
system_libs="$("$config" --link-static --system-libs)"

# On macOS zstd is Homebrew's, which a Mac may not have and the system linker
# does not search: link its static library in.
if [ "$(uname)" = Darwin ]; then
  zstd="$(brew --prefix zstd)/lib/libzstd.a"
  system_libs="$(printf '%s' "$system_libs" | sed "s|-lzstd|$zstd|g")"
fi

# shellcheck disable=SC2086
${CXX:-c++} $cxxflags "$here/main.cpp" -o "$out" \
  -L"$libdir" -llldMachO -llldELF -llldCommon $llvm_libs $system_libs -lpthread
