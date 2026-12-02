# The examples golden.sh and memcheck.sh do not run, each for a reason that is
# not a regression. Sourced, not run: it defines `skip_reason`, which prints why
# an example is skipped, or nothing when it runs. One list, so the two gates
# never disagree about which examples are covered.
#
# Keep this list short and justified: an entry here is a blind spot.
skip_reason() {
  case "$1" in
    # Reach the real network or a Docker socket; output depends on the
    # environment. http/local and uhttp/local drive the same request path
    # against a stand-in for curl, so they run.
    examples/http/basic/*|examples/uhttp/basic/*|examples/uhttp/stream/*)
      echo "needs the network" ;;
    # Fixtures that document rejected programs. `jade check` in CI asserts they fail.
    *_error.jde)
      echo "intentional-error fixture" ;;
    # Use what v2 does not compile yet: a grammar, or a reply decoded into a
    # class. CI's `jade check` step reports them as pending.
    examples/llvm/grammar_new/*|examples/llm/stream_aot/*|\
    examples/llm/typed_struct/*|examples/llm/typed_struct_messy/*)
      echo "not compiled yet" ;;
    *) echo "" ;;
  esac
}
