#!/usr/bin/env bash
#
# Every example must run without a memory error under AddressSanitizer.
#
# golden.sh proves each example prints the right thing. A use-after-free, a read
# past the end of a buffer or a read of memory nobody wrote can print the right
# thing too, until the allocator lays memory out differently. This builds each
# example with `JADE_SANITIZE=address` (src/codegen/sanitize.rs), which
# instruments every load and store in the program and the std library compiled
# into it, links compiler-rt's ASan runtime, and runs the binary. Any report
# fails the gate: heap, stack and global overflows, use-after-free, double free,
# and leaks.
#
# Leaks are LeakSanitizer's default policy, and that is the policy wanted: at
# exit it reports a block no live pointer reaches, which is memory the program
# lost, and says nothing of a block a global or a stack slot still points at,
# which a program may keep until exit on purpose. No suppressions are needed.
#
# Output is not compared; golden.sh does that. The exit status is not either,
# beyond a crash: an example may exit non-zero by design, and one that ends by a
# signal on purpose records that status in `<name>.expected-exit`, as for golden.sh.
#
# Needs compiler-rt's ASan runtime for LLVM 18, `libclang-rt-18-dev` on Ubuntu,
# or JADE_ASAN_RUNTIME naming libclang_rt.asan-x86_64.a. Linux only.
#
# Usage: compiler/src/scripts/memcheck.sh [path-to-jade-binary] [example ...]

set -uo pipefail

JADE="${1:-./target/debug/jade}"
# Absolute, so a build that changes directory still finds it.
JADE="$(cd "$(dirname "$JADE")" && pwd)/$(basename "$JADE")"
shift || true
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

source "$(dirname "${BASH_SOURCE[0]}")/skip-list.sh"

# Examples whose leak is the language's, not a bug: they run with leak detection
# off, and every other check still on. Keep this list as short as skip_reason's.
leak_reason() {
  case "$1" in
    # Builds an object that holds a reference to itself. Reference counting
    # cannot free a cycle and Jade has no cycle collector, so the three blocks
    # of the cycle are lost at exit, reported as indirect leaks with no direct
    # one, which is what a cycle and only a cycle looks like.
    examples/collections/self_reference/self_reference.jde)
      echo "a reference cycle" ;;
    *) echo "" ;;
  esac
}

export JADE_SANITIZE=address
# log_path sends each report to a file of its own, one per process, so a report
# from a child the program forks is caught as well as one from the program, and
# nothing depends on parsing what the example prints. Frames are named from the
# binary's symbol table, by LLVM 18's llvm-symbolizer when it is installed.
export ASAN_OPTIONS="log_path=$WORK/report:detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:check_initialization_order=1"
for s in "${ASAN_SYMBOLIZER_PATH:-}" /usr/lib/llvm-18/bin/llvm-symbolizer "$(command -v llvm-symbolizer-18)" "$(command -v llvm-symbolizer)"; do
  if [[ -n "$s" && -x "$s" ]]; then
    export ASAN_SYMBOLIZER_PATH="$s"
    break
  fi
done

pass=0; skip=0; fail=0
failures=()

if (( $# > 0 )); then
  examples=("$@")
else
  mapfile -t examples < <(find examples -name '*.jde' | sort)
fi

for file in "${examples[@]}"; do
  reason="$(skip_reason "$file")"
  if [[ -n "$reason" ]]; then
    printf '  skip  %-52s (%s)\n' "$file" "$reason"
    skip=$((skip + 1))
    continue
  fi

  bin="$WORK/$(echo "$file" | tr '/' '_').bin"
  # Prompt examples run on the scripted model, as golden.sh builds them.
  stem="${file%.jde}"
  replies=""
  [[ -f "$stem.replies" ]] && replies="$stem.replies"
  if ! build_err="$(JADE_SCRIPTED_MODEL="$replies" "$JADE" build "$file" -o "$bin" 2>&1)"; then
    printf '  FAIL  %-52s (build failed)\n' "$file"
    failures+=("$file: build failed: $build_err")
    fail=$((fail + 1))
    continue
  fi

  rm -f "$WORK"/report.*
  # A timeout bounds an example that waits on something forever under the
  # slower instrumented build; none should come near it.
  opts="$ASAN_OPTIONS"
  if [[ -n "$(leak_reason "$file")" ]]; then
    opts="$opts:detect_leaks=0"
  fi
  out="$(ASAN_OPTIONS="$opts" timeout 120 "$bin" 2>&1 </dev/null)"; rc=$?
  reports=("$WORK"/report.*)
  if [[ -e "${reports[0]}" ]]; then
    printf '  FAIL  %-52s (%s)\n' "$file" \
      "$(grep -ho 'ERROR: [A-Za-z]*Sanitizer: [a-z-]*' "${reports[@]}" | head -1)"
    failures+=("$file:
$(cat "${reports[@]}")")
    fail=$((fail + 1))
  elif (( rc >= 124 )) && [[ "$rc" != "$(cat "$stem.expected-exit" 2>/dev/null)" ]]; then
    printf '  FAIL  %-52s (exit %d)\n' "$file" "$rc"
    failures+=("$file: exit $rc with no sanitizer report
$out")
    fail=$((fail + 1))
  else
    printf '  ok    %s\n' "$file"
    pass=$((pass + 1))
  fi
done

if (( fail > 0 )); then
  echo
  for f in "${failures[@]}"; do
    echo "--- $f"
  done
fi

echo
echo "memcheck: $pass ok, $skip skipped, $fail failed"
(( fail == 0 ))
