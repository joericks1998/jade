//! Memory that grows: a region whose addresses are laid out for the longest conversation
//! and the most of them, with memory behind only part of it. See
//! design/dovata-shared-pool.md.
//!
//! Every KV cache tensor and tensor of recurrent state starts on a [`PIECE`] and spans all
//! its rows, so where a row is never changes. What has memory is counted in rows: the
//! first `cells` of every cache tensor and the first `states` of every state tensor.

use serde::{Deserialize, Serialize};

use super::address::{AddressEntry, Role};

/// The smallest piece of VRAM the driver puts behind reserved addresses.
pub const PIECE: u64 = 2 << 20;

/// The KV cache a model is added with when `--kv-start` does not say.
pub const KV_START: u64 = 2 << 30;

/// The most VRAM a model's KV cache may take when `--kv-vram` does not say, so that one
/// model leaves room for others.
pub const KV_VRAM: u64 = 4 << 30;

/// The most RAM a model's KV cache may take past that when `--kv-ram` does not say.
pub const KV_RAM: u64 = 2 << 30;

/// The VRAM dovata leaves free on a GPU, for CUDA contexts, the desktop and other programs.
pub const VRAM_KEPT: u64 = 1 << 30;

/// The cells VRAM's part of a cache that also has a part in RAM is a multiple of: as many as
/// the largest page a program cuts a cache into, so that no page is in both.
pub const SPLIT_CELLS: u64 = 1024;

/// The conversations' states a model with recurrent state is added with.
pub const STATES_START: u64 = 8;

/// Purpose: This struct holds how much of a growing region has memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Grown {
    /// The first cells of every KV cache tensor.
    pub cells: u64,
    /// The first rows of every tensor of recurrent state.
    pub states: u64,
}

/// Purpose: This struct holds one run of addresses that gets memory at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extent {
    /// Where it starts in the region: a multiple of [`PIECE`].
    pub offset: u64,
    /// Its bytes: a multiple of [`PIECE`].
    pub bytes: u64,
}

/// Purpose: This struct holds one tensor of a growing region, as rows.
struct Rows {
    /// Where row 0 is in the region.
    offset: u64,
    /// The bytes of a row.
    row: u64,
    /// The rows its addresses are for.
    most: u64,
    /// Whether the rows are cells of the KV cache, else conversations' states.
    is_cache: bool,
}

/// Purpose: This function gives a region's growing tensors, in the entries' order: those in
/// it, or for the host memory a cache goes on in, the cells of each that are there.
fn rows_of(
    entries: &[AddressEntry],
    region: u16,
) -> Vec<Rows>
{
    let mut out = Vec::new();
    for e in entries {
        let is_cache = match e.role {
            Role::Kv => true,
            Role::State => false,
            _ => continue,
        };
        let cells = e.dims.last().copied().unwrap_or(1);
        let most = e.spill.map_or(cells, |s| s.cells).max(1);
        let row = e.bytes / most;
        if e.region == region {
            out.push(Rows { offset: e.offset, row, most, is_cache });
        }
        if let Some(s) = e.spill.filter(|s| s.region == region) {
            out.push(Rows { offset: s.offset, row, most: s.rows(cells), is_cache });
        }
    }
    out
}

impl Rows {
    /// Purpose: This function gives how many of its rows `to` asks for, all it has at most.
    fn wanted(
        &self,
        to: Grown,
    ) -> u64
    {
        if self.is_cache { to.cells.min(self.most) } else { to.states.min(self.most) }
    }
}

/// Purpose: This function gives the bytes `rows` rows take in whole pieces.
pub(super) fn piece_bytes(
    rows: u64,
    row: u64,
) -> u64
{
    (rows * row).div_ceil(PIECE) * PIECE
}

/// Purpose: This function gives what a region can hold with the memory `to` takes: whole
/// pieces hold more rows than asked for, and every tensor must hold a row for it to count.
///
/// Inputs:
/// - `entries`: the plan's entries.
/// - `region`: the region.
/// - `to`: the rows asked for.
///
/// Outputs: the rows that fit, no more than the region has addresses for.
pub fn whole(
    entries: &[AddressEntry],
    region: u16,
    to: Grown,
) -> Grown
{
    let mut out = Grown { cells: u64::MAX, states: u64::MAX };
    for t in rows_of(entries, region) {
        let fit = (piece_bytes(t.wanted(to), t.row) / t.row.max(1)).min(t.most);
        let least = if t.is_cache { &mut out.cells } else { &mut out.states };
        *least = (*least).min(fit);
    }
    let none = |n: u64| if n == u64::MAX { 0 } else { n };
    Grown { cells: none(out.cells), states: none(out.states) }
}

/// Purpose: This function gives the addresses that get memory when a region grows.
///
/// Inputs:
/// - `entries`: the plan's entries.
/// - `region`: the region.
/// - `from`: what has memory already.
/// - `to`: what must have it.
///
/// Outputs: one extent for each tensor that needs more, in the entries' order.
pub fn extents(
    entries: &[AddressEntry],
    region: u16,
    from: Grown,
    to: Grown,
) -> Vec<Extent>
{
    let mut out = Vec::new();
    for t in rows_of(entries, region) {
        let have = piece_bytes(t.wanted(from), t.row);
        let want = piece_bytes(t.wanted(to), t.row);
        if want > have {
            out.push(Extent { offset: t.offset + have, bytes: want - have });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memplan::address::Source;

    /// Purpose: This function gives an entry of `rows` rows of `row` bytes.
    fn entry(
        role: Role,
        offset: u64,
        row: u64,
        rows: u64,
    ) -> AddressEntry
    {
        AddressEntry {
            tensor: format!("t{offset}"),
            role,
            region: 1,
            offset,
            bytes: row * rows,
            align: PIECE,
            ggml_type: 1,
            dims: vec![1, rows],
            source: Source::None,
            live: None,
            spill: None,
            experts: None,
        }
    }

    #[test]
    fn a_region_grows_by_whole_pieces_of_every_tensor()
    {
        // Two cache tensors of 512 bytes a cell, as Lightning's, and states of 2 MiB and 72 KiB.
        let span = 64 * PIECE;
        let es = vec![
            entry(Role::Kv, 0, 512, 100_000),
            entry(Role::Kv, span, 512, 100_000),
            entry(Role::State, 2 * span, PIECE, 36),
            entry(Role::State, 3 * span, 72 << 10, 36),
        ];
        let none = Grown::default();
        assert_eq!(whole(&es, 1, Grown { cells: 1, states: 1 }), Grown { cells: 4096, states: 1 });
        let first = Grown { cells: 4096, states: 8 };
        let got = extents(&es, 1, none, first);
        assert_eq!(got.iter().map(|e| e.bytes / PIECE).collect::<Vec<_>>(), vec![1, 1, 8, 1]);
        // One more state takes a piece of the large tensor and none of the small one.
        let more = extents(&es, 1, first, Grown { states: 9, ..first });
        assert_eq!(more, vec![Extent { offset: 2 * span + 8 * PIECE, bytes: PIECE }]);
        // It stops at the rows it has addresses for.
        let all = whole(&es, 1, Grown { cells: u64::MAX, states: u64::MAX });
        assert_eq!(all, Grown { cells: 100_000, states: 36 });
        assert!(extents(&es, 1, all, Grown { cells: u64::MAX, states: 99 }).is_empty());
        assert!(extents(&es, 2, none, all).is_empty(), "another region");
    }

    #[test]
    fn growing_step_by_step_takes_each_address_once()
    {
        // Rows that do not divide a piece.
        let es = vec![entry(Role::Kv, 0, 384, 50_000), entry(Role::Kv, 16 * PIECE, 1000, 50_000)];
        let mut have = Grown::default();
        let mut taken: Vec<Extent> = Vec::new();
        while have.cells < 50_000 {
            let to = whole(&es, 1, Grown { cells: have.cells + 1, states: 0 });
            assert!(to.cells > have.cells);
            taken.extend(extents(&es, 1, have, to));
            have = to;
        }
        taken.sort_by_key(|e| e.offset);
        assert!(taken.windows(2).all(|w| w[0].offset + w[0].bytes <= w[1].offset), "{taken:?}");
        let total: u64 = taken.iter().map(|e| e.bytes).sum();
        assert_eq!(total, piece_bytes(50_000, 384) + piece_bytes(50_000, 1000));
    }
}
