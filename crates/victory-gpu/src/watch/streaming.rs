//! Opt-in batching of write guards for consecutive stores from a small
//! store loop (VICTORY_GUARD_BATCH=1). This deliberately marks extra blocks
//! dirty, not clean: every opened block goes through the usual journal and
//! alias handling. The caller clips the batch at gaps and armed snapshots.

use super::BLOCK;

pub(super) const MOST: usize = 16;
const CODE_BYTES: usize = 128;

pub(crate) static BATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static EXTRA_BLOCKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_BATCH").is_some_and(|v| v == "1"))
}

#[derive(Default)]
struct Stream {
    low_code: usize,
    high_code: usize,
    next: usize,
    count: u8,
}

impl Stream {
    fn blocks(&mut self, block: usize, instruction: usize, contiguous: usize) -> usize {
        if instruction == 0 || contiguous == 0 {
            *self = Self::default();
            return 1;
        }
        let low = self.low_code.min(instruction);
        let high = self.high_code.max(instruction);
        self.count = if self.count != 0 && self.next == block && high - low <= CODE_BYTES {
            self.low_code = low;
            self.high_code = high;
            self.count.saturating_add(1)
        } else {
            self.low_code = instruction;
            self.high_code = instruction;
            1
        };
        let blocks = if self.count >= 3 {
            contiguous.min(MOST)
        } else {
            1
        };
        self.next = block.saturating_add(blocks);
        blocks
    }
}

thread_local! {
    static STREAM: std::cell::RefCell<Stream> = const { std::cell::RefCell::new(Stream {
        low_code: 0, high_code: 0, next: 0, count: 0,
    }) };
}

pub(super) fn end(at: usize, instruction: usize, contiguous: usize) -> usize {
    let block = at / BLOCK;
    let blocks = STREAM.with_borrow_mut(|stream| stream.blocks(block, instruction, contiguous));
    if blocks <= 1 {
        return at.saturating_add(1);
    }
    BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    EXTRA_BLOCKS.fetch_add((blocks - 1) as u64, std::sync::atomic::Ordering::Relaxed);
    block
        .saturating_add(blocks)
        .saturating_mul(BLOCK)
        .max(at.saturating_add(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_run_from_one_store_loop_widens() {
        let mut stream = Stream::default();
        for (block, pc, expected) in [
            (10, 1, 1),
            (11, 1, 1),
            (12, 1, 16),
            (28, 1, 16),
            (44, 4096, 1),
            (45, 4096, 1),
            (47, 4096, 1),
            (48, 4096, 1),
            (49, 4096, 16),
            (49, 4096, 1),
        ] {
            assert_eq!(stream.blocks(block, pc, MOST), expected);
        }
    }

    #[test]
    fn unrolled_store_instructions_share_one_bounded_code_window() {
        let mut stream = Stream::default();
        assert_eq!(stream.blocks(0, 1000, MOST), 1);
        assert_eq!(stream.blocks(1, 1032, MOST), 1);
        assert_eq!(stream.blocks(2, 1064, MOST), MOST);
        assert_eq!(stream.blocks(18, 1000, MOST), MOST);
        assert_eq!(
            stream.blocks(34, 1129, MOST),
            1,
            "the whole code window must fit"
        );
    }

    #[test]
    fn batches_stop_at_gaps_armed_blocks_and_the_limit() {
        let mut stream = Stream::default();
        assert_eq!(stream.blocks(0, 1, 1), 1);
        assert_eq!(stream.blocks(1, 1, MOST), 1);
        assert_eq!(stream.blocks(2, 1, 3), 3);
        assert_eq!(stream.blocks(5, 1, 99), MOST);
        assert_eq!(stream.blocks(21, 1, 0), 1);
        assert_eq!(stream.blocks(22, 1, MOST), 1, "a barrier resets the run");
        assert_eq!(stream.blocks(23, 0, MOST), 1, "unknown code never widens");
    }

    #[test]
    fn streamed_guard_openings_are_reported_at_every_alias() {
        use super::super::*;
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory as mem;
        if !on() {
            return;
        }
        const SIZE: usize = 24 * BLOCK;
        // SAFETY: two views of a committed section owned by this test.
        unsafe {
            let section = mem::CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, SIZE);
            let alias = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, SIZE);
            assert!(!one.Value.is_null() && !alias.Value.is_null());
            let (at, other) = (one.Value as usize, alias.Value as usize);
            crate::inplace::title_memory_section(section as usize, SIZE as u64, true);
            crate::inplace::title_memory_view(at, SIZE, section as usize, 0);
            crate::inplace::title_memory_view(other, SIZE, section as usize, 0);
            guard(at, at + SIZE).unwrap();
            guard(other, other + SIZE).unwrap();
            // Artificially report the first three stores from the same PC,
            // before doing them: the same entry used by the real handler.
            for i in 0..3 {
                assert!(handle_write_fault(at + i * BLOCK, 0x5555));
                ((at + i * BLOCK) as *mut u8).write_volatile(0x74);
            }
            assert!((0..18).all(|i| writable(at + i * BLOCK) && writable(other + i * BLOCK)));
            assert!(!writable(at + 18 * BLOCK), "the bounded batch ends here");
            for base in [at, other] {
                let changed = guard(base, base + SIZE).unwrap();
                for i in 0..18 {
                    assert!(changed.contains(&((base + i * BLOCK) / PAGE)));
                }
                assert!(!changed.contains(&((base + 18 * BLOCK) / PAGE)));
            }
            assert_eq!(*((other + 2 * BLOCK) as *const u8), 0x74);
            assert_eq!(
                *((at + 10 * BLOCK) as *const u8),
                0,
                "opening a neighbour changes no bytes"
            );
            assert!(arm(other + 5 * BLOCK, other + 6 * BLOCK));
            for i in 0..3 {
                assert!(handle_write_fault(at + i * BLOCK, 0x5555));
            }
            assert!(writable(at + 4 * BLOCK));
            assert!(
                !writable(at + 5 * BLOCK),
                "an armed neighbour at another alias stops the batch"
            );
            assert!(matches!(
                armed_take(other + 5 * BLOCK),
                Some(Armed::Untouched)
            ));
            title_memory_remapped(at, SIZE);
            title_memory_remapped(other, SIZE);
            mem::UnmapViewOfFile(one);
            mem::UnmapViewOfFile(alias);
            CloseHandle(section);
        }
    }
}
