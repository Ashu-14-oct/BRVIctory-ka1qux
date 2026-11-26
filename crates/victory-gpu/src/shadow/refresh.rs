//! Split large CPU staging copies while retaining the existing VRAM buffer.
//! Opt-in VICTORY_REFRESH_WORKERS=1. Small copies and copies already inside
//! a parallel batch keep the original path. Every chunk uses copy_mapped's
//! normal fault recovery, sparse-page zero filling and lazy-copy handling.

use super::{Job, PAGE, WIDE_ACTIVE, wide, wide_worker_count};

const LEAST: usize = 16 << 20;

pub(crate) static COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_WORKERS").is_some_and(|v| v == "1"))
}

fn spans(len: usize, threads: usize) -> Vec<(usize, usize)> {
    if len == 0 {
        return Vec::new();
    }
    let piece = len.div_ceil(threads.max(1)).next_multiple_of(PAGE);
    (0..len)
        .step_by(piece)
        .map(|at| (at, piece.min(len - at)))
        .collect()
}

/// Returns false without touching memory if the normal serial path applies.
///
/// # Safety
/// dst must hold len writable host bytes, disjoint from src. The destination
/// must remain alive and exclusively owned for this call. The source is
/// allowed to be partly mapped or remapped, just as with copy_mapped.
pub(super) unsafe fn copy_to_host(dst: *mut u8, src: *const u8, len: usize) -> bool {
    if len < LEAST || WIDE_ACTIVE.get() || !on() {
        return false;
    }
    let threads =
        wide_worker_count(std::thread::available_parallelism().map_or(4, |n| n.get())) + 1;
    // SAFETY: forwarded lifetime, size and exclusive-ownership requirements.
    unsafe { copy_split(dst, src, len, threads) };
    COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
    true
}

unsafe fn copy_split(dst: *mut u8, src: *const u8, len: usize, threads: usize) {
    let (dst, src) = (dst as usize, src as usize);
    let jobs: Vec<Job> = spans(len, threads)
        .into_iter()
        .map(|(at, bytes)| {
            Box::new(move || {
                // No shadow locks or metadata here. The parent refresh still
                // owns them; these chunks have disjoint writable destinations.
                crate::host::copy_mapped(
                    (dst + at) as *mut u8,
                    (src + at) as *const u8,
                    bytes,
                    false,
                );
            }) as Job
        })
        .collect();
    // wide returns only after every queued job has completed, including
    // any work performed by its calling thread. No pointers escape.
    wide(jobs);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunks_cover_exactly_the_requested_range() {
        for len in [0, 1, PAGE - 1, PAGE, LEAST, LEAST + 317, 174 << 20] {
            for threads in [0, 1, 2, 4, 16] {
                let spans = spans(len, threads);
                let mut next = 0;
                for &(at, bytes) in &spans {
                    assert_eq!(at, next);
                    assert!(bytes > 0 && at + bytes <= len);
                    assert!(at.is_multiple_of(PAGE));
                    next += bytes;
                }
                assert_eq!(next, len);
                assert!(spans.len() <= threads.max(1));
            }
        }
    }

    #[test]
    fn wide_context_is_marked_on_workers_and_restored_on_the_caller() {
        assert!(!WIDE_ACTIVE.get());
        let jobs: Vec<Job> = (0..9)
            .map(|_| Box::new(|| assert!(WIDE_ACTIVE.get())) as Job)
            .collect();
        wide(jobs);
        assert!(!WIDE_ACTIVE.get());
        let _active = super::super::WideWork::enter();
        // Must decline before reading either pointer, even with the option
        // on. Nested work could wait on a lock held by this caller.
        let mut destination = vec![0xedu8; LEAST];
        assert!(!unsafe { copy_to_host(destination.as_mut_ptr(), std::ptr::null(), LEAST) });
        assert_eq!((destination[0], destination[LEAST - 1]), (0xed, 0xed));
    }

    #[test]
    fn parallel_copy_preserves_edges_and_zero_fills_unmapped_source_pages() {
        use windows_sys::Win32::System::Memory as mem;
        const SIZE: usize = 32 << 20;
        // SAFETY: a source allocation owned by this test, freed below.
        unsafe {
            let source = mem::VirtualAlloc(
                std::ptr::null(),
                SIZE,
                mem::MEM_RESERVE | mem::MEM_COMMIT,
                mem::PAGE_READWRITE,
            )
            .cast::<u8>();
            assert!(!source.is_null());
            let mut expected = vec![0u8; SIZE];
            for (i, chunk) in expected.chunks_mut(PAGE).enumerate() {
                chunk.fill((i * 31 + 7) as u8);
            }
            std::ptr::copy_nonoverlapping(expected.as_ptr(), source, SIZE);
            // Holes straddle a worker boundary and lie at both ends of
            // the asked range. copy_mapped's fallback must still zero them.
            for at in [4096, (SIZE / 4) - 4096, SIZE / 4, SIZE - 4096] {
                assert_ne!(
                    mem::VirtualFree(source.add(at).cast(), 4096, mem::MEM_DECOMMIT),
                    0
                );
                expected[at..at + 4096].fill(0);
            }
            let (offset, len) = (17, SIZE - 35);
            let mut destination = vec![0xedu8; len + 64];
            copy_split(destination.as_mut_ptr().add(32), source.add(offset), len, 4);
            assert_eq!(&destination[32..32 + len], &expected[offset..offset + len]);
            assert!(
                destination[..32]
                    .iter()
                    .chain(&destination[32 + len..])
                    .all(|&b| b == 0xed)
            );
            assert_ne!(mem::VirtualFree(source.cast(), 0, mem::MEM_RELEASE), 0);
        }
    }
}
