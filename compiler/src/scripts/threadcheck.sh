#!/usr/bin/env bash
#
# Every example must run without a data race under ThreadSanitizer.
#
# Rust's checks cover the compiler, not the programs it writes: their worker
# threads, the model's lock, a batch's leader and the thread that asks dovata for
# memory are safe only as long as the code generator puts every lock where it
# belongs. This builds each example with `JADE_SANITIZE=thread`
# (src/codegen/sanitize.rs), which records every load, store and atomic in the
# program and the std library compiled into it, links compiler-rt's TSan
# runtime, which also watches every pthread lock and condition variable, and
# runs the binary. Any report fails the gate: two threads that reach the same
# memory with nothing ordering them, one of them writing, a lock taken in two
# orders, or a lock used after it was destroyed.
#
# Prompt examples run on the scripted model, as golden.sh builds them, so the
# code around a step is checked without a GPU; the GPU's own work is not.
#
# Output is not compared; golden.sh does that. The exit status is not either,
# beyond a crash, and an example that ends by a signal on purpose records that
# status in `<name>.expected-exit`.
#
# Needs compiler-rt's TSan runtime for LLVM 18, `libclang-rt-18-dev` on Ubuntu,
# or JADE_TSAN_RUNTIME naming libclang_rt.tsan-x86_64.a. Linux only.
#
# Usage: compiler/src/scripts/threadcheck.sh [path-to-jade-binary] [example ...]

set -uo pipefail

JADE="${1:-./target/debug/jade}"
# Absolute, so a build that changes directory still finds it.
JADE="$(cd "$(dirname "$JADE")" && pwd)/$(basename "$JADE")"
shift || true
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

source "$(dirname "${BASH_SOURCE[0]}")/skip-list.sh"

export JADE_SANITIZE=thread
# log_path sends each report to a file of its own, one per process, so a report
# from a child the program forks is caught as well as one from the program.
# halt_on_error is off so one run shows every race, not only the first.
export TSAN_OPTIONS="log_path=$WORK/report:halt_on_error=0:second_deadlock_stack=1"
for s in "${TSAN_SYMBOLIZER_PATH:-}" /usr/lib/llvm-18/bin/llvm-symbolizer "$(command -v llvm-symbolizer-18)" "$(command -v llvm-symbolizer)"; do
  if [[ -n "$s" && -x "$s" ]]; then
    export TSAN_SYMBOLIZER_PATH="$s"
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
  out="$(timeout 180 "$bin" 2>&1 </dev/null)"; rc=$?
  reports=("$WORK"/report.*)
  if [[ -e "${reports[0]}" ]]; then
    printf '  FAIL  %-52s (%s)\n' "$file" \
      "$(grep -ho 'WARNING: ThreadSanitizer: [a-z -]*' "${reports[@]}" | sort | uniq -c | tr -s ' ' | paste -sd ',')"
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
echo "threadcheck: $pass ok, $skip skipped, $fail failed"
(( fail == 0 ))
