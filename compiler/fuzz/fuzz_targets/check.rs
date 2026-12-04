//! Feed arbitrary bytes to everything `jade check` runs: the lexer, the parser,
//! the per-file pass, the import walk, the checker and MIR lowering. Any input
//! may be rejected; none may panic, overflow the stack or hang.
#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| check_bytes(data));

/// Purpose: This function runs `jade check` over one fuzz input.
///
/// Inputs:
/// - `data`: the input's bytes.
///
/// Outputs: nothing; a crash, overflow or hang is the finding.
fn check_bytes(data: &[u8]) {
    // `jade check` reads the file as UTF-8 and refuses anything else before the
    // lexer sees it, so invalid UTF-8 is not an input the compiler can get.
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    let source = source.to_owned();
    // The compiler recurses over the source and `jade` runs it on a thread with
    // a stack sized for that, so the harness does the same. A panic on this
    // thread still aborts the process, which is how libFuzzer sees a crash.
    std::thread::Builder::new()
        .stack_size(jade::frontend::error::COMPILER_STACK_SIZE)
        .spawn(move || {
            let _ = jade::cli::check::check_detached(&source);
        })
        .expect("spawn the checking thread")
        .join()
        .expect("the checking thread panicked");
}
