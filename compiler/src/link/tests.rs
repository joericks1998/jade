use super::*;

#[test]
fn the_libsystem_stub_lists_what_the_object_imports() {
    let tbd =
        stub_tbd("arm64", "/usr/lib/libSystem.B.dylib", &["_malloc".into(), "___error".into()]);
    assert!(tbd.starts_with("--- !tapi-tbd\n"));
    assert!(tbd.contains("install-name:    '/usr/lib/libSystem.B.dylib'"));
    assert!(tbd.contains("[ arm64-macos ]"));
    assert!(tbd.contains("'_malloc', '___error', 'dyld_stub_binder'"));
}

/// Purpose: This function makes an empty file and the directories above it.
fn touch(root: &Path, p: &str) {
    let f = root.join(p);
    std::fs::create_dir_all(f.parent().unwrap()).unwrap();
    std::fs::write(f, b"").unwrap();
}

#[test]
fn glibc_is_found_in_its_multiarch_directory() {
    let root = std::env::temp_dir().join(format!("jade_link_glibc_{}", std::process::id()));
    touch(&root, "lib/x86_64-linux-gnu/libc.so.6");
    touch(&root, "lib/x86_64-linux-gnu/libm.so.6");
    let c = c_library_in(&root, "x86_64").unwrap();
    assert_eq!(c.loader, "/lib64/ld-linux-x86-64.so.2");
    assert_eq!(c.libs.len(), 2);
    // With musl beside it, glibc still wins: it is what the system's own
    // programs use.
    touch(&root, "lib/ld-musl-x86_64.so.1");
    assert_eq!(c_library_in(&root, "x86_64").unwrap().loader, "/lib64/ld-linux-x86-64.so.2");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn musl_is_found_where_there_is_no_glibc() {
    let root = std::env::temp_dir().join(format!("jade_link_musl_{}", std::process::id()));
    touch(&root, "lib/ld-musl-aarch64.so.1");
    let c = c_library_in(&root, "aarch64").unwrap();
    assert_eq!(c.loader, "/lib/ld-musl-aarch64.so.1");
    assert_eq!(c.libs, vec![root.join("lib/ld-musl-aarch64.so.1").display().to_string()]);
    // Alpine's soname, when it is there, is what the program records.
    touch(&root, "lib/libc.musl-aarch64.so.1");
    let c = c_library_in(&root, "aarch64").unwrap();
    assert_eq!(c.libs.last().unwrap(), "-l:libc.musl-aarch64.so.1");
    let _ = std::fs::remove_dir_all(&root);
    assert!(c_library_in(&root, "aarch64").is_err());
}

#[test]
fn imports_are_sorted_by_the_library_that_exports_them() {
    let syms: Vec<String> =
        ["_malloc", "_objc_msgSend", "_sel_registerName", "_MTLCreateSystemDefaultDevice"]
            .iter()
            .map(|s| s.to_string())
            .collect();
    let libs = by_library(&syms);
    assert_eq!(libs[0].1, vec!["_malloc".to_string()]);
    assert!(libs[1].0.ends_with("libobjc.A.dylib"));
    assert_eq!(libs[1].1.len(), 2);
    assert!(libs[2].0.ends_with("Metal"));
    // Only libSystem's stub lists the stub binder.
    assert!(!stub_tbd("arm64", libs[2].0, &libs[2].1).contains("dyld_stub_binder"));
}

#[test]
fn a_rust_staticlibs_system_libraries_are_found_beside_the_c_library() {
    let root = std::env::temp_dir().join(format!("jade_link_rustlibs_{}", std::process::id()));
    touch(&root, "lib/x86_64-linux-gnu/libc.so.6");
    touch(&root, "lib/x86_64-linux-gnu/libgcc_s.so.1");
    let libc = c_library_in(&root, "x86_64").unwrap();
    let libs: Vec<String> =
        ["-lgcc_s", "-lutil", "-lpthread", "-lc"].iter().map(|s| s.to_string()).collect();
    let found = rust_system_libs(&libs, &root, &libc).unwrap();
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found[0].ends_with("libgcc_s.so.1"));
    assert!(found[1].ends_with("libc.so.6"));
    let missing = rust_system_libs(&["-lsqlite3".to_string()], &root, &libc);
    assert!(missing.unwrap_err().contains("libsqlite3"));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_file_that_is_not_mach_o_is_refused() {
    assert!(macho_symbols(b"\x7fELF").is_err());
}
