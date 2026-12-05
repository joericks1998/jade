/// `jade cache info`
pub fn run_cache_info() {
    let entries = crate::cache::list_entries();
    let total = entries.len();
    let stale = entries.iter().filter(|e| e.version != crate::cache::JADE_VERSION).count();
    let total_bytes: u64 = entries.iter().map(|e| e.size_bytes).sum();

    let cache_path = crate::cache::cache_root().display().to_string();

    println!("cache location:  {}", cache_path);
    println!("jade version:    {}", crate::cache::JADE_VERSION);
    println!("total entries:   {}", total);
    println!("stale entries:   {} (from older jade versions)", stale);
    println!("total size:      {}", super::format_bytes(total_bytes));
}

/// Whether `jade cache clean` removes an entry: one from another version, or,
/// with `--older-than`, one older than that many days.
fn should_clean(
    entry: &crate::cache::CacheEntry,
    current_version: &str,
    older_than_days: Option<u64>,
    now: std::time::SystemTime,
) -> bool {
    use std::time::Duration;

    // Always remove version-mismatched entries.
    if entry.version != current_version {
        return true;
    }
    // Optionally remove entries older than N days.
    if let Some(days) = older_than_days
        && let Some(modified) = entry.modified
    {
        let age = now.duration_since(modified).unwrap_or(Duration::ZERO);
        // Saturating: `--older-than` takes any u64, and a day count
        // that overflows in seconds means "older than any entry can be",
        // which is what the saturated value says. A plain multiply
        // panicked on it.
        return age > Duration::from_secs(days.saturating_mul(86_400));
    }
    false
}

/// `jade cache clean [--older-than N] [--dry-run]`
pub fn run_cache_clean(older_than_days: Option<u64>, dry_run: bool) {
    use std::time::SystemTime;

    let now = SystemTime::now();
    let current_version = crate::cache::JADE_VERSION;

    let (count, bytes) = crate::cache::purge_entries(
        |entry| should_clean(entry, current_version, older_than_days, now),
        dry_run,
    );

    if dry_run {
        println!("would remove {} entries ({})", count, super::format_bytes(bytes));
    } else {
        println!("removed {} entries ({} freed)", count, super::format_bytes(bytes));
    }
}
