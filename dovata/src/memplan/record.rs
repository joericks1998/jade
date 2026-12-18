//! The record of a model's KV cache and recurrent state that every program shares: which
//! pages each conversation lists, the token id in every cell, and what each row of state
//! has read. dovata makes it at `add`, one shared memory object per model, and every
//! program maps it. See design/dovata-shared-kv.md.
//!
//! Every word is an `i64` and nothing in it is a pointer, since each program maps it at its
//! own address. Its parts, in order, each where [`KvRecord`] says it starts:
//!
//! | part | words |
//! |---|---|
//! | header | [`HEADER_WORDS`] |
//! | refs: how many conversations list each page | `entries` |
//! | twins: each pool page's copy in RAM | `pool_pages` |
//! | ids: the token id in every cell | `entries × page` |
//! | row heads: each row of state's own words | `rows × ROW_HEAD` |
//! | row ids: the ids each row has read | `rows × n_ctx` |
//! | conversations | `conversation_words` each, as many as are started |
//!
//! The conversations come last because they are the part that grows: there is no limit on
//! them but memory, so the object spans [`MOST_CONVERSATIONS`] and dovata takes memory for
//! more as programs ask.

use serde::{Deserialize, Serialize};

use super::address::{AddressEntry, Plan, Role};

/// The most pages a cache is cut into: a page table fits in the 4 KB Metal's `setBytes`
/// takes.
pub const MAX_PAGES: u64 = 1024;

/// The words of the header.
pub const HEADER_WORDS: u64 = 128;

/// Header word 0: [`FORMAT`], which a program checks before it reads anything else.
pub const H_FORMAT: u64 = 0;
/// Header word 1: how many conversations have memory. Only dovata writes it.
pub const H_CONVERSATIONS: u64 = 1;

/// Header word 2: the clock of last use, which every program advances.
pub const H_TICK: u64 = 2;
/// Header word 3: the last generation a conversation was given, so a handle to one taken back
/// is caught.
pub const H_GEN: u64 = 3;
/// Header word 4: the process id of the program changing the record, 0 when none is. A
/// program that takes the turn and finds it set knows the one before died in the middle of a
/// change.
pub const H_CHANGE: u64 = 4;
/// Header words 5, 6 and 7: the cells in VRAM, the cells in RAM and the rows of state the
/// pool has memory for, as the last program to grow it heard from dovata. A program that finds
/// more than it has mapped maps the rest before it reads the record.
pub const H_CELLS: u64 = 5;
pub const H_RAM: u64 = 6;
pub const H_STATES: u64 = 7;

/// Header word 8: how many pages the change under way has written into, listed from word 9,
/// or -1 when it wrote more than [`TOUCHED_MOST`]. A program that finds a change left by
/// one that died cuts each conversation's pages before the first of them, or empties the
/// record when there were too many to list.
pub const H_TOUCHED_N: u64 = 8;
pub const H_TOUCHED: u64 = 9;
pub const TOUCHED_MOST: u64 = HEADER_WORDS - H_TOUCHED;

/// A conversation's words that dovata reads as well as programs: its state, free, live or
/// ended; whether a reply to it is under way; and the pid and start time of the program that
/// started it, which dovata ends it for once that program is gone.
pub const C_STATE: u64 = 0;
pub const C_REPLY: u64 = 10;
/// A conversation's words dovata writes when a program asks it to: the generation its handle
/// carries, how many cells hold tokens, how many are pure, how many are the pinned prefix, and
/// 1 while `kv.resident` keeps it in VRAM.
pub const C_GEN: u64 = 1;
pub const C_LEN: u64 = 2;
pub const C_PURE: u64 = 3;
pub const C_PINNED: u64 = 4;
pub const C_RESIDENT: u64 = 7;

/// What a program asks dovata through the record's socket, the first of four `i64` words: room
/// for more conversations (the second word, how many); to keep a conversation in VRAM or let it
/// move down (its handle, then 1 or 0); and to pin a conversation's first cells (its handle,
/// then how many). The answer is one word: how many conversations have room, or 1 when a
/// setting was made and 0 when the handle names no conversation any more.
pub const ASK_GROW: i64 = 0;
pub const ASK_RESIDENT: i64 = 1;
pub const ASK_PIN: i64 = 2;
pub const C_PID: u64 = 11;
pub const C_START: u64 = 12;
/// [`C_STATE`]'s values for a live conversation and one that ended, whose pages stay cached.
pub const LIVE: i64 = 1;
pub const ENDED: i64 = 2;

/// A row head's words: how many ids the row has read, the handle of the conversation going on
/// in it, the tick it last ran at, and 1 while a reply is under way in it. Words 4 and 5 are
/// the pid and start time of the program running it.
pub const R_LEN: u64 = 0;
pub const R_OWNER: u64 = 1;
pub const R_LAST: u64 = 2;
pub const R_BUSY: u64 = 3;
pub const R_PID: u64 = 4;
pub const R_START: u64 = 5;

/// The layout [`H_FORMAT`] holds. A program built for another refuses the record.
pub const FORMAT: i64 = 1;

/// A conversation's words before its page table: a program's 11 and the pid and start
/// time of the program running it.
pub const CONVERSATION_HEAD: u64 = 13;

/// A row of state's words before its ids: how many it has read, the conversation going on
/// in it, when it last ran, whether a reply is under way in it, and the pid and start
/// time of the program running it.
pub const ROW_HEAD: u64 = 6;

/// The conversations a model has memory for when it is added: as many as a program held
/// before the record was shared.
pub const START_CONVERSATIONS: u64 = 128;

/// The conversations the object has addresses for. Memory is taken only for those started.
pub const MOST_CONVERSATIONS: u64 = 1 << 20;

/// Purpose: This struct holds the shape of a model's record, in words from its start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvRecord {
    /// The cells in one page.
    pub page: u64,
    /// The cells a conversation may hold: whole pages.
    pub n_ctx: u64,
    /// The pages wholly in VRAM, the first ones: all of the pool's unless the cache spills.
    pub vram_pages: u64,
    /// The pages of the pool, VRAM's and then RAM's.
    pub pool_pages: u64,
    /// The pages of the swap file, after the pool's.
    pub disk_pages: u64,
    /// The bytes of one page in the swap file: every cache tensor's rows for its cells, in
    /// name order. 0 when the cache's pages cannot be moved, and there is no swap file.
    pub page_bytes: u64,
    /// The rows of recurrent state, 0 for a model without Mamba layers.
    pub rows: u64,
    /// Where refs start.
    pub refs: u64,
    /// Where twins start.
    pub twins: u64,
    /// Where ids start.
    pub ids: u64,
    /// Where the row heads start.
    pub row_heads: u64,
    /// Where the row ids start.
    pub row_ids: u64,
    /// Where the conversations start.
    pub conversations: u64,
    /// The words of one conversation: its head and a page table as long as the pool.
    pub conversation_words: u64,
}

impl KvRecord {
    /// Purpose: This function lays out a record from the cache's shape.
    ///
    /// Inputs:
    /// - `page`, `n_ctx`: the cells in a page, and in a conversation.
    /// - `vram_pages`, `pool_pages`, `disk_pages`: the pages in VRAM, in the pool, and in the
    ///   swap file.
    /// - `page_bytes`: the bytes of a page in the swap file.
    /// - `rows`: the rows of recurrent state.
    ///
    /// Outputs: the record, each part where the one before it ends.
    pub fn new(
        page: u64,
        n_ctx: u64,
        vram_pages: u64,
        pool_pages: u64,
        disk_pages: u64,
        page_bytes: u64,
        rows: u64,
    ) -> KvRecord
    {
        let entries = pool_pages + disk_pages;
        let refs = HEADER_WORDS;
        let twins = refs + entries;
        let ids = twins + pool_pages;
        let row_heads = ids + entries * page;
        let row_ids = row_heads + rows * ROW_HEAD;
        let conversations = row_ids + rows * n_ctx;
        KvRecord {
            page,
            n_ctx,
            vram_pages,
            pool_pages,
            disk_pages,
            page_bytes,
            rows,
            refs,
            twins,
            ids,
            row_heads,
            row_ids,
            conversations,
            conversation_words: CONVERSATION_HEAD + pool_pages,
        }
    }

    /// Purpose: This function gives every page a conversation's table may name: the pool's,
    /// then the swap file's.
    pub fn entries(&self) -> u64
    {
        self.pool_pages + self.disk_pages
    }

    /// Purpose: This function gives the bytes of the record with memory for `conversations`.
    pub fn bytes_for(
        &self,
        conversations: u64,
    ) -> u64
    {
        (self.conversations + conversations * self.conversation_words) * 8
    }

    /// Purpose: This function gives the bytes of addresses the object spans.
    pub fn span(&self) -> u64
    {
        self.bytes_for(MOST_CONVERSATIONS)
    }
}

/// Purpose: This function gives a KV cache's page size: the largest power of two up to
/// `most` that divides `n_ctx`, so the pages tile the cache and a kernel finds a cell's page
/// with a shift; or `most` itself when those pages would be more than [`MAX_PAGES`], and
/// the cells past the last whole page go unused. See design/dovata-paged-kv.md.
pub fn page_cells(
    n_ctx: u64,
    most: u64,
) -> u64
{
    let most = most.max(1);
    let mut p = most;
    while p > 1 && !n_ctx.is_multiple_of(p) {
        p /= 2;
    }
    if n_ctx / p > MAX_PAGES {
        return most;
    }
    p
}

/// Purpose: This function gives the page size of a cache added without `--kv-page`: 256
/// cells, or the fewest that cut `n_ctx` into [`MAX_PAGES`] pages or less.
pub fn fitting_page(
    n_ctx: u64,
) -> u64
{
    let fewest = n_ctx.max(1).div_ceil(MAX_PAGES).next_power_of_two();
    page_cells(n_ctx, fewest.max(256))
}

/// Purpose: This function lays out the record of a planned model.
///
/// Inputs:
/// - `plan`: the plan, with its step.
///
/// Outputs: the record, `Ok(None)` for a model with no KV cache, or the error for a
/// `--kv-page` that cuts the cache into more than [`MAX_PAGES`] pages.
pub fn layout(
    plan: &Plan,
) -> Result<Option<KvRecord>, String>
{
    let Some(step) = &plan.step else { return Ok(None) };
    let asked = u64::from(step.options.n_ctx);
    let cache: Vec<&AddressEntry> = plan.entries.iter().filter(|e| e.role == Role::Kv).collect();
    if cache.is_empty() || asked == 0 {
        return Ok(None);
    }
    let page = match plan.kv.page {
        Some(most) => page_cells(asked, most),
        None => fitting_page(asked),
    };
    let pages = asked / page;
    if pages > MAX_PAGES {
        return Err(format!(
            "a KV cache of {asked} cells in pages of {page} is {pages} pages, more than {MAX_PAGES}; \
             add the model with a --kv-page of {} or more, or without one",
            fitting_page(asked)
        ));
    }
    let n_ctx = pages * page;
    let (vram_pages, pool_pages) = match cache.iter().find_map(|e| e.spill.map(|s| (s, e))) {
        Some((s, e)) => {
            let rows = s.rows(e.dims.last().copied().unwrap_or(0));
            (s.cells / page, (s.cells + rows) / page)
        }
        None => (pages, pages),
    };
    let each = page_bytes(&cache, asked, page);
    let disk_pages = match (plan.kv.disk, each) {
        (_, None) => 0,
        (Some(bytes), Some(each)) => (bytes / each.max(1)).min(pages * 64),
        (None, Some(_)) => pages,
    };
    let rows = state_rows(plan);
    Ok(Some(KvRecord::new(page, n_ctx, vram_pages, pool_pages, disk_pages, each.unwrap_or(0), rows)))
}

/// Purpose: This function gives the bytes one page of the cache takes in every cache tensor,
/// which the swap file is counted in.
///
/// Inputs:
/// - `cache`: the cache's tensors.
/// - `cells`: the cells each was planned for.
/// - `page`: the cells in a page.
///
/// Outputs: the bytes, or `None` when a tensor is not one row per cell, so its pages cannot
/// be moved and there is no swap file.
fn page_bytes(
    cache: &[&AddressEntry],
    cells: u64,
    page: u64,
) -> Option<u64>
{
    let mut sum = 0;
    for e in cache {
        let rows: u64 = e.dims.iter().skip(1).product();
        if rows != cells {
            return None;
        }
        let here = e.spill.map_or(rows, |s| s.cells);
        if here == 0 || !e.bytes.is_multiple_of(here) {
            return None;
        }
        sum += e.bytes / here * page;
    }
    Some(sum)
}

/// Purpose: This function gives the rows of recurrent state a plan has: the third dimension
/// of every state tensor, which they share; 0 for none.
fn state_rows(
    plan: &Plan,
) -> u64
{
    let states = plan.entries.iter().filter(|e| e.role == Role::State);
    states.map(|e| e.dims.get(2).copied().unwrap_or(1)).max().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_window_cuts_into_pages_a_program_can_run()
    {
        let cut = |n: u64| {
            let page = fitting_page(n);
            (page, n / page * page)
        };
        // A window whole pages tile is kept as it is, in smaller pages if it must be.
        assert_eq!(cut(40960), (256, 40960));
        assert_eq!(cut(1000), (8, 1000));
        assert_eq!(cut(1 << 20), (1024, 1 << 20));
        // One they do not loses the cells past its last whole page.
        assert_eq!(cut(300_000), (512, 299_520));
        assert_eq!(cut(100_001), (256, 99_840));
        for n in (16..600_000).step_by(977) {
            let (page, cells) = cut(n);
            assert!(cells / page <= MAX_PAGES, "{n}: {cells} cells in pages of {page}");
            assert_eq!(cells % page, 0, "{n}");
            assert!(n - cells < page, "{n} lost {} cells", n - cells);
        }
    }

    #[test]
    fn an_asked_page_is_the_largest_that_tiles_the_window()
    {
        assert_eq!(page_cells(4096, 256), 256);
        assert_eq!(page_cells(1000, 256), 8);
        // Too small to tile in few enough pages: kept as asked.
        assert_eq!(page_cells(1 << 20, 16), 16);
    }
}
