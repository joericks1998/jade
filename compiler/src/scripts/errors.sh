#!/usr/bin/env bash
#
# Every rejected-program fixture must be rejected with the diagnostic it documents.
#
# A fixture named `*_error.jde` pins a program the language refuses. Until 2.0.24
# CI only asserted that `jade check` exited non-zero on it, so a Rust panic, or a
# different error on a different line, passed as well as the right refusal did.
# The message is the point of these fixtures: it is what a user reads. So each
# one's output is recorded beside it as `<name>.stderr`, and this compares
# `jade check`'s output with that file, the way golden.sh compares a binary's
# output with `<name>.expected`.
#
# A fixture with no `.stderr` file fails, never passes. A panic fails whatever it
# printed: exit status 101 or "panicked at" in the output. The few fixtures whose
# message changes from run to run are listed in loose_pattern below, and are
# held to a fragment of it instead of a file.
#
# The output is normalized before it is compared, so the files hold on any
# machine: the repository root is removed from absolute paths, a note cargo's
# first build prints is dropped, and of a Rust package's failed build only
# rustc's `error` headings are kept, since the body of a rustc diagnostic changes
# with the stable toolchain CI installs.
#
# The examples under examples/ffi/ call Rust packages, so checking them runs
# cargo, which fetches their crates the first time.
#
# Usage: compiler/src/scripts/errors.sh [--bless] [path-to-jade-binary]
#   --bless (or JADE_BLESS=1) rewrites every `.stderr` from the current output.
#   Read the diff before committing it: a blessed file is a claim the message is right.

set -uo pipefail

BLESS="${JADE_BLESS:-0}"
if [[ "${1:-}" == "--bless" ]]; then
  BLESS=1
  shift
fi
JADE="${1:-./target/debug/jade}"
JADE="$(cd "$(dirname "$JADE")" && pwd)/$(basename "$JADE")"
ROOT="$(pwd)"

# Fixtures whose message is not the same from run to run, each with the text
# every run's message holds, which is checked instead of a `.stderr` file. These
# are compiler bugs, not a convention: an entry here is a blind spot, so fix the
# order and delete the entry rather than add to the list.
loose_pattern() {
  case "$1" in
    # None now. An entry here is a nondeterministic diagnostic: a bug to fix.
    *) echo "" ;;
  esac
}

normalize() {
  awk -v root="$ROOT/" '
    { while ((i = index($0, root)) > 0) $0 = substr($0, 1, i - 1) substr($0, i + length(root)) }
    /^note: building this project.s Rust packages with cargo/ { next }
    rustc && !/^error/ { next }
    /did not build:$/ { rustc = 1 }
    { print }
  '
}

pass=0; loose=0; blessed=0; fail=0
failures=()

while IFS= read -r file; do
  stem="${file%.jde}"
  raw="$("$JADE" check "$file" 2>&1)"; rc=$?

  if (( rc == 101 )) || [[ "$raw" == *"panicked at"* ]]; then
    printf '  FAIL  %-52s (compiler panicked)\n' "$file"
    failures+=("$file: rc=$rc
$raw")
    fail=$((fail + 1))
    continue
  fi
  if (( rc == 0 )); then
    printf '  FAIL  %-52s (accepted)\n' "$file"
    failures+=("$file: expected 'jade check' to reject this fixture, but it passed")
    fail=$((fail + 1))
    continue
  fi

  pattern="$(loose_pattern "$file")"
  if [[ -n "$pattern" ]]; then
    if [[ "$raw" == *"$pattern"* ]]; then
      printf '  loose %-52s (message varies; holds "%s")\n' "$file" "$pattern"
      loose=$((loose + 1))
    else
      printf '  FAIL  %-52s (diagnostic differs)\n' "$file"
      failures+=("$file: want a message holding \"$pattern\", got:
$raw")
      fail=$((fail + 1))
    fi
    continue
  fi

  got="$(printf '%s\n' "$raw" | normalize)"
  if [[ "$BLESS" == 1 ]]; then
    printf '%s\n' "$got" > "$stem.stderr"
    printf '  bless %s\n' "$file"
    blessed=$((blessed + 1))
    continue
  fi
  if [[ ! -f "$stem.stderr" ]]; then
    printf '  FAIL  %-52s (no .stderr file)\n' "$file"
    failures+=("$file: no $stem.stderr; record one with --bless and read it")
    fail=$((fail + 1))
    continue
  fi
  # Command substitution drops trailing newlines, so compare through the same
  # printf the recording used.
  if [[ "$(printf '%s\n' "$got")" == "$(cat "$stem.stderr")" ]]; then
    printf '  ok    %s\n' "$file"
    pass=$((pass + 1))
  else
    printf '  FAIL  %-52s (diagnostic differs)\n' "$file"
    failures+=("$file:
$(diff <(printf '%s\n' "$got") "$stem.stderr")")
    fail=$((fail + 1))
  fi
done < <(find examples -name '*_error.jde' | sort)

if (( fail > 0 )); then
  echo
  for f in "${failures[@]}"; do
    echo "--- $f"
  done
fi

echo
if [[ "$BLESS" == 1 ]]; then
  echo "errors: $blessed blessed, $loose loose, $fail failed"
else
  echo "errors: $pass ok, $loose loose, $fail failed"
fi
(( fail == 0 ))
