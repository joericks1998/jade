#!/usr/bin/env bash
#
# Every example must print what it printed before the VM was removed.
#
# Up to v1.4.8, src/scripts/backend-parity.sh ran each example on the bytecode VM
# and on the compiled backend and diffed the two. v2 has one engine, so there is
# nothing left to diff against. Before the VM went, each example's output was
# recorded beside it as `<name>.expected`, from a run where both engines agreed.
# This builds each example, runs the binary, and compares it to that file.
#
# An example that should exit non-zero records its status in `<name>.expected-exit`.
# An example with no `.expected` file is reported as missing, never as passing.
#
# Every example builds against the scripted model (src/infer/scripted.rs), not
# a model dovata holds, so one that dereferences a prompt runs here with no
# dovata or GPU and prints the same every time. Its replies come from
# `<name>.replies` beside it, when there is one; a prompt no line answers gets
# its own text back.
#
# The examples under examples/ffi/rust_* call Rust packages, so building them runs
# cargo, which fetches their crates the first time.
#
# Usage: compiler/src/scripts/golden.sh [path-to-jade-binary]

set -uo pipefail

JADE="${1:-./target/debug/jade}"
# Absolute, so a build that changes directory still finds it.
JADE="$(cd "$(dirname "$JADE")" && pwd)/$(basename "$JADE")"
# The longest an example may run; the slowest takes a few seconds.
TIMEOUT="${JADE_GOLDEN_TIMEOUT:-60}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

# Examples excluded from the gate, each for a reason that is not a regression,
# shared with memcheck.sh.
source "$(dirname "${BASH_SOURCE[0]}")/skip-list.sh"

pass=0; skip=0; fail=0
failures=()

while IFS= read -r file; do
  reason="$(skip_reason "$file")"
  if [[ -n "$reason" ]]; then
    printf '  skip  %-52s (%s)\n' "$file" "$reason"
    skip=$((skip + 1))
    continue
  fi

  stem="${file%.jde}"
  if [[ ! -f "$stem.expected" ]]; then
    printf '  FAIL  %-52s (no .expected file)\n' "$file"
    failures+=("$file: no $stem.expected; record one before relying on this example")
    fail=$((fail + 1))
    continue
  fi
  want_rc=0
  if [[ -f "$stem.expected-exit" ]]; then
    want_rc="$(cat "$stem.expected-exit")"
  fi

  bin="$WORK/$(echo "$file" | tr '/' '_').bin"
  replies=""
  [[ -f "$stem.replies" ]] && replies="$stem.replies"
  if ! build_err="$(JADE_SCRIPTED_MODEL="$replies" "$JADE" build "$file" -o "$bin" 2>&1)"; then
    printf '  FAIL  %-52s (build failed)\n' "$file"
    failures+=("$file: build failed: $build_err")
    fail=$((fail + 1))
    continue
  fi

  # The output goes to a file rather than through $(...), which would wait for
  # every process holding the pipe: a child the example started and left
  # running would hang the gate. A watchdog ends an example that runs past
  # TIMEOUT seconds; macOS has no `timeout` command, so it is done here.
  out="$bin.out"
  "$bin" >"$out" 2>&1 </dev/null &
  pid=$!
  ( sleep "$TIMEOUT"; kill -9 "$pid" 2>/dev/null ) &
  watchdog=$!
  wait "$pid"; got_rc=$?
  kill "$watchdog" 2>/dev/null; wait "$watchdog" 2>/dev/null
  # Command substitution drops trailing newlines, so compare through the same
  # printf the recording used.
  got="$(cat "$out")"
  if (( got_rc == 137 )); then
    printf '  FAIL  %-52s (no exit within %ss)\n' "$file" "$TIMEOUT"
    failures+=("$file: killed after ${TIMEOUT}s; its output so far:
$got")
    fail=$((fail + 1))
  elif [[ "$(printf '%s\n' "$got")" == "$(cat "$stem.expected")" && "$got_rc" == "$want_rc" ]]; then
    printf '  ok    %s\n' "$file"
    pass=$((pass + 1))
  else
    printf '  FAIL  %-52s (output differs)\n' "$file"
    # Said here as well as at the end, so a run cut short still shows it.
    detail="rc=$got_rc, want $want_rc
$(diff <(printf '%s\n' "$got") "$stem.expected")"
    printf '%s\n' "$detail" | sed 's/^/        /'
    failures+=("$file: $detail")
    fail=$((fail + 1))
  fi
done < <(find examples -name '*.jde' | sort)

if (( fail > 0 )); then
  echo
  for f in "${failures[@]}"; do
    echo "--- $f"
  done
fi

echo
echo "golden: $pass ok, $skip skipped, $fail failed"
(( fail == 0 ))
