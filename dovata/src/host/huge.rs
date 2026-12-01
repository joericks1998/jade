//! Author: Joe Ricks
//! File: src/host/huge.rs
//! Description: Huge pages for dovata's host memory: what this Linux gives, turning them
//! on, and asking for them.
//!
//! When an NVIDIA GPU reads the experts and KV cells dovata keeps in RAM, every 4 KB page
//! it touches is a translation the IOMMU and the CPU look up; on 2 MB pages there are 512
//! times fewer. dovata's RAM is POSIX shared memory, which Linux backs with huge pages
//! only when `/sys/kernel/mm/transparent_hugepage/shmem_enabled` allows it, and most
//! distributions ship that `never`. dovata wants it `within_size`: an object gets huge
//! pages wherever a whole one fits, which covers memory committed with `fallocate`, as
//! dovata commits a model's, and leaves small objects on small pages. Ordinary memory
//! wants `madvise`: huge pages for what asks.
//!
//! Turning them on writes those two files, which takes root: `dovata start` tries, and
//! `sudo dovata setup huge-pages` does it and keeps it across reboots with a systemd
//! `tmpfiles.d` entry. A Linux built without transparent huge pages has no such files,
//! and dovata runs on 4 KB pages there.

use std::path::{Path, PathBuf};

/// The directory of Linux's transparent huge page settings.
const SYS: &str = "/sys/kernel/mm/transparent_hugepage";

/// What shared memory's setting should be, and ordinary memory's.
const SHMEM_WANT: &str = "within_size";
const ANON_WANT: &str = "madvise";

/// The `tmpfiles.d` entry that sets them at every boot.
pub const TMPFILES: &str = "/etc/tmpfiles.d/dovata-huge-pages.conf";

/// Purpose: This enum holds whether dovata's shared memory gets huge pages here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HugePages {
    /// Linux was built without transparent huge pages, or this is not Linux.
    Unavailable,
    /// Linux has them, and shared memory's setting, given, keeps them from dovata.
    Off(String),
    /// Shared memory gets them, under the setting given.
    On(String),
}

impl HugePages {
    /// Purpose: This function says it in a line for `dovata machine` and `dovata start`.
    pub fn text(&self) -> String
    {
        match self {
            HugePages::Unavailable => "4 KB pages: this Linux was built without transparent huge pages (CONFIG_TRANSPARENT_HUGEPAGE)".into(),
            HugePages::Off(mode) => format!("4 KB pages: shared memory's huge pages are `{mode}`; `sudo dovata setup huge-pages` turns them on"),
            HugePages::On(mode) => format!("2 MB huge pages for dovata's RAM (shared memory `{mode}`)"),
        }
    }
}

/// Purpose: This function reads which of a settings file's choices is in effect: the one
/// in brackets, as in `always within_size advise [never] deny force`.
fn chosen(
    text: &str,
) -> Option<String>
{
    let open = text.find('[')?;
    let close = text[open..].find(']')? + open;
    Some(text[open + 1..close].to_string())
}

/// Purpose: This function reads whether dovata's shared memory gets huge pages, from the
/// settings under `dir`, `/sys/kernel/mm/transparent_hugepage` but in tests.
pub fn state_in(
    dir: &Path,
) -> HugePages
{
    match std::fs::read_to_string(dir.join("shmem_enabled")).ok().and_then(|t| chosen(&t)) {
        None => HugePages::Unavailable,
        Some(m) if ["always", "within_size", "advise", "force"].contains(&m.as_str()) => HugePages::On(m),
        Some(m) => HugePages::Off(m),
    }
}

/// Purpose: This function reads whether dovata's shared memory gets huge pages here.
pub fn state() -> HugePages
{
    state_in(Path::new(SYS))
}

/// Purpose: This function turns huge pages on under `dir` for dovata, when they are off:
/// shared memory `within_size`, and ordinary memory `madvise` when it is `never`. A
/// setting already giving huge pages is left as the system's owner chose it.
///
/// Outputs: the state after, or the system's error, such as permission denied without
/// root.
pub fn enable_in(
    dir: &Path,
) -> Result<HugePages, String>
{
    match state_in(dir) {
        HugePages::Unavailable => return Ok(HugePages::Unavailable),
        HugePages::On(_) => {}
        HugePages::Off(_) => {
            let f = dir.join("shmem_enabled");
            std::fs::write(&f, SHMEM_WANT).map_err(|e| format!("{}: {e}", f.display()))?;
        }
    }
    let anon = dir.join("enabled");
    if std::fs::read_to_string(&anon).ok().and_then(|t| chosen(&t)).as_deref() == Some("never") {
        std::fs::write(&anon, ANON_WANT).map_err(|e| format!("{}: {e}", anon.display()))?;
    }
    Ok(state_in(dir))
}

/// Purpose: This function turns huge pages on for dovata, as [`enable_in`] does.
pub fn enable() -> Result<HugePages, String>
{
    enable_in(Path::new(SYS))
}

/// Purpose: This function gives the `tmpfiles.d` entry that sets dovata's huge pages at
/// boot.
pub fn tmpfiles_text() -> String
{
    format!(
        "# Written by `dovata setup huge-pages`: 2 MB pages for the RAM dovata holds models in.\n\
         w {SYS}/shmem_enabled - - - - {SHMEM_WANT}\n\
         w {SYS}/enabled - - - - {ANON_WANT}\n"
    )
}

/// Purpose: This function writes the `tmpfiles.d` entry, so huge pages stay on after a
/// reboot.
///
/// Outputs: the file written, or a message saying why not: no `/etc/tmpfiles.d`, where
/// systemd is not what boots the machine, or no permission.
pub fn persist() -> Result<PathBuf, String>
{
    let path = PathBuf::from(TMPFILES);
    let dir = path.parent().unwrap_or(Path::new("/"));
    if !dir.is_dir() {
        return Err(format!(
            "{} does not exist, so this machine is not booted by systemd; to keep huge pages on, add \
             `transparent_hugepage=madvise` to the kernel's command line and set {SYS}/shmem_enabled to \
             {SHMEM_WANT} at boot",
            dir.display()
        ));
    }
    std::fs::write(&path, tmpfiles_text()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

/// Purpose: This function asks Linux for huge pages for a mapping, before its pages are
/// touched. Where Linux has none to give, it does nothing.
///
/// Inputs:
/// - `ptr`, `len`: the mapping.
#[cfg(all(feature = "host", target_os = "linux"))]
pub(crate) fn advise(
    ptr: *mut u8,
    len: usize,
)
{
    if len >= HUGE {
        // SAFETY: a mapping this process made, `len` bytes from `ptr`; madvise changes only
        // how the system backs it.
        unsafe {
            libc::madvise(ptr.cast(), len, libc::MADV_HUGEPAGE);
        }
    }
}

/// Purpose: This function does nothing where Linux's huge pages are not.
#[cfg(all(feature = "host", not(target_os = "linux")))]
pub(crate) fn advise(
    _ptr: *mut u8,
    _len: usize,
)
{
}

/// A huge page: 2 MB.
pub const HUGE: usize = 2 << 20;

#[cfg(test)]
mod tests {
    use super::*;

    /// Purpose: This function makes a settings directory as Linux's looks.
    fn sys(shmem: &str, anon: &str) -> PathBuf
    {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("dovata-thp-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("shmem_enabled"), shmem).unwrap();
        std::fs::write(d.join("enabled"), anon).unwrap();
        d
    }

    #[test]
    fn the_setting_in_brackets_is_the_one_in_effect()
    {
        let off = sys("always within_size advise [never] deny force", "always madvise [never]");
        assert_eq!(state_in(&off), HugePages::Off("never".into()));
        let on = sys("always [within_size] advise never deny force", "[always] madvise never");
        assert_eq!(state_in(&on), HugePages::On("within_size".into()));
        assert_eq!(state_in(Path::new("/nonexistent/thp")), HugePages::Unavailable);
    }

    #[test]
    fn enabling_writes_what_dovata_wants_and_keeps_what_already_gives_huge_pages()
    {
        // Linux's files show every choice; a write of one selects it. A test file just
        // holds what was written.
        let d = sys("always within_size advise [never] deny force", "always madvise [never]");
        let _ = enable_in(&d);
        assert_eq!(std::fs::read_to_string(d.join("shmem_enabled")).unwrap(), "within_size");
        assert_eq!(std::fs::read_to_string(d.join("enabled")).unwrap(), "madvise");
        let d = sys("[advise]", "[always] madvise never");
        assert_eq!(enable_in(&d).unwrap(), HugePages::On("advise".into()));
        assert_eq!(std::fs::read_to_string(d.join("enabled")).unwrap(), "[always] madvise never", "the owner's choice stays");
        assert_eq!(enable_in(Path::new("/nonexistent/thp")).unwrap(), HugePages::Unavailable);
        assert!(tmpfiles_text().contains("shmem_enabled - - - - within_size"));
    }
}
