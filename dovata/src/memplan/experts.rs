//! Author: Joe Ricks
//! File: src/memplan/experts.rs
//! Description: Lays out the block of VRAM a MoE model's offloaded experts are paged through.

use serde::{Deserialize, Serialize};

use super::address::EXPERT_ALIGN;

/// The most experts a layer may have for them to be offloaded: what the GPU kernel that
/// gives them pages has room to rank.
pub const MOST_EXPERTS: u64 = 512;

/// The alignment of each layer's pages, of each tensor in a page, and of the tables.
const ALIGN: u64 = 256;

/// Purpose: This struct holds one region of VRAM, dovata's, that offloaded experts are
/// paged through: every layer's pages, then the tables of what is in them, then two
/// buffers a step of more than one token stages a layer's other experts in. It is full
/// from `dovata add` on, and what programs page in stays for the next one.
///
/// A layer's tables are 32-bit words, at [`PoolLayer::tables`]: a clock, which counts its
/// steps of one token; `pages` words, the pages whose bytes are not all there yet, as many
/// as the layer's word of `pending` says; `pages` words, the expert in each page; `experts`
/// words, the clock when each expert was last picked; and `experts` floats, its score.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertPool {
    /// The region.
    pub region: u16,
    /// Each layer with offloaded experts, in order.
    pub layers: Vec<PoolLayer>,
    /// Where a word for each layer is, together: how many of its pages' bytes are not all
    /// there yet. A program that ends in the middle of a step leaves it above 0, and the
    /// next one copies those pages again.
    pub pending: u64,
    /// Where the two staging buffers start.
    pub stages: [u64; 2],
}

/// Purpose: This struct holds one layer's part of an [`ExpertPool`]. One page holds one
/// expert: its rows of each of the layer's expert tensors, side by side.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PoolLayer {
    /// The layer's number in the model.
    pub layer: u32,
    /// Its experts.
    pub experts: u32,
    /// Its pages.
    pub pages: u32,
    /// Where its pages start.
    pub at: u64,
    /// The bytes of one page.
    pub page_bytes: u64,
    /// Where its tables start.
    pub tables: u64,
}

impl PoolLayer {
    /// Purpose: This function gives how many pages are kept for the experts with the best
    /// scores: half. A missing expert takes one of the others, the one picked longest ago.
    pub fn popular(&self) -> u32
    {
        self.pages / 2
    }

    /// Purpose: This function gives the word the layer's list of pending pages starts at.
    pub fn pending_list(&self) -> u64
    {
        1
    }

    /// Purpose: This function gives the word the expert in each page starts at.
    pub fn in_page(&self) -> u64
    {
        self.pending_list() + u64::from(self.pages)
    }

    /// Purpose: This function gives the word the clock of each expert's last pick starts at.
    pub fn last(&self) -> u64
    {
        self.in_page() + u64::from(self.pages)
    }

    /// Purpose: This function gives the word each expert's score starts at.
    pub fn scores(&self) -> u64
    {
        self.last() + u64::from(self.experts)
    }

    /// Purpose: This function gives how many words the layer's tables have.
    pub fn words(&self) -> u64
    {
        self.scores() + u64::from(self.experts)
    }

    /// Purpose: This function writes the layer's tables as they are when the model is
    /// added: the first of `order` in the pages, and scores that fall along it, all under
    /// one pick's, so the order counts only until picks do.
    ///
    /// Inputs:
    /// - `order`: the layer's expert ids, most picked first.
    ///
    /// Outputs: the tables' bytes.
    pub fn starting_tables(
        &self,
        order: &[u16],
    ) -> Vec<u8>
    {
        let mut words = vec![0u32; self.words() as usize];
        for (rank, id) in order.iter().enumerate() {
            if rank < self.pages as usize {
                words[self.in_page() as usize + rank] = u32::from(*id);
            }
            let score = 1.0 - rank as f32 / order.len() as f32;
            words[self.scores() as usize + usize::from(*id)] = score.to_bits();
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// Purpose: This struct holds what the pool needs to know of one layer: its number, its
/// experts, the pages it gets, and the bytes of an expert in each of its tensors.
pub(super) struct LayerExperts {
    pub(super) layer: u32,
    pub(super) experts: u32,
    pub(super) pages: u32,
    pub(super) strides: Vec<u64>,
}

/// Purpose: This function lays out the pool.
///
/// Inputs:
/// - `region`: the region's id.
/// - `layers`: each layer with offloaded experts, in order.
///
/// Outputs: the pool, the region's bytes, and for each layer where each of its tensors'
/// rows of an expert are in a page.
pub(super) fn lay_out(
    region: u16,
    layers: &[LayerExperts],
) -> (ExpertPool, u64, Vec<Vec<u64>>)
{
    let up = |x: u64, align: u64| x.div_ceil(align) * align;
    let mut at = 0;
    let mut placed = Vec::new();
    let mut tensors_at = Vec::new();
    let mut stage = 0;
    for l in layers {
        let mut page = 0;
        let mut offsets = Vec::new();
        let mut staged = 0;
        for stride in &l.strides {
            offsets.push(page);
            page = up(page + stride, ALIGN);
            staged += u64::from(l.experts - l.pages) * up(*stride, EXPERT_ALIGN);
        }
        stage = stage.max(staged);
        placed.push(PoolLayer { layer: l.layer, experts: l.experts, pages: l.pages, at, page_bytes: page, tables: 0 });
        tensors_at.push(offsets);
        at += u64::from(l.pages) * page;
    }
    let pending = at;
    at = up(at + 4 * layers.len() as u64, ALIGN);
    for l in &mut placed {
        l.tables = at;
        at = up(at + 4 * l.words(), ALIGN);
    }
    let first = up(at, EXPERT_ALIGN);
    let stages = [first, first + stage];
    (ExpertPool { region, layers: placed, pending, stages }, first + 2 * stage, tensors_at)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_page_holds_one_expert_of_every_tensor_and_nothing_overlaps()
    {
        let layer = |n: u32, strides: &[u64]| LayerExperts { layer: n, experts: 8, pages: 5, strides: strides.to_vec() };
        let (pool, bytes, at) = lay_out(3, &[layer(0, &[1000, 600]), layer(2, &[1000, 700])]);
        assert_eq!(at, vec![vec![0, 1024], vec![0, 1024]], "a page's tensors side by side");
        let [a, b] = &pool.layers[..] else { panic!("{pool:?}") };
        assert_eq!((a.page_bytes, b.page_bytes), (1792, 1792));
        assert_eq!((a.at, b.at, pool.pending), (0, 5 * 1792, 10 * 1792), "one layer's pages after another's");
        assert!(a.tables >= pool.pending + 8 && b.tables >= a.tables + 4 * a.words());
        assert!(pool.stages[0] >= b.tables + 4 * b.words() && pool.stages[0].is_multiple_of(EXPERT_ALIGN));
        // The three experts of each tensor not in pages, each on 64 KB.
        assert_eq!(pool.stages[1] - pool.stages[0], 6 * EXPERT_ALIGN);
        assert_eq!(bytes, pool.stages[1] + 6 * EXPERT_ALIGN);
    }

    #[test]
    fn a_layers_tables_start_with_the_most_picked_experts_in_its_pages()
    {
        let l = PoolLayer { layer: 0, experts: 4, pages: 2, at: 0, page_bytes: 64, tables: 0 };
        let t = l.starting_tables(&[2, 0, 3, 1]);
        let word = |i: u64| u32::from_le_bytes(t[4 * i as usize..4 * i as usize + 4].try_into().unwrap());
        assert_eq!(t.len() as u64, 4 * l.words());
        assert_eq!((word(0), word(l.in_page()), word(l.in_page() + 1)), (0, 2, 0));
        let scores: Vec<f32> = (0..4).map(|e| f32::from_bits(word(l.scores() + e))).collect();
        assert_eq!(scores, [0.75, 0.25, 1.0, 0.5]);
        assert_eq!(l.popular(), 1);
    }
}
