//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! Writes into physical pages through another view are seen too: the
//! runtime tells us the views of the pages it wrote itself ([`writing_held`],
//! xmem's `write_physical` and DirectStorage's page destinations, through
//! [`title_memory_written`]), and a write by the title through any view of
//! a guarded page faults like one at the guarded address (the guard makes
//! every view of the page read-only, [`open`] gives them all back; not a
//! page of more than [`MANY_VIEWS`] views; `VICTORY_VIEW_GUARD=0` guards
//! the address alone, as before).
//!
//! A system call writing into a guarded block, or into a block guarded for
//! another view's sake, fails; the runtime opens them first, and holds them
//! open until the write is done ([`writing_held`]): no other view of those
//! pages is guarded meanwhile. An overlapped `ReadFile` is held only until
//! it is started.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

pub(crate) mod streaming;

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

struct Journal {
    /// Numbers the askings; 0 is "never".
    asked: u64,
    /// Page number → the asking that last found it written.
    written: BTreeMap<usize, u64>,
    /// Room for the kernel's answer.
    found: Vec<usize>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
}

static JOURNAL: Mutex<Journal> = Mutex::new(Journal {
    asked: 0,
    written: BTreeMap::new(),
    found: Vec::new(),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
});

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    let mut pieces: Vec<(usize, usize)> = ranges
        .iter()
        .filter(|r| r.0 < r.1)
        .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
        .collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if j.kept {
        return;
    }
    // View memory the guards hold is left to `writes`, which answers it
    // from the guards ([`known_view`]): the kernel's write watch can only
    // fail there. Asked here with the others, a run holding such a range
    // failed, was asked again by halves down to single ranges, failing
    // each time, and the range then went to `writes` all the same (after
    // triippywhale d0581a55). `VICTORY_VIEW_ASK=1` asks as before.
    #[cfg(feature = "diagnostics")]
    let all = pieces.len();
    pieces.retain(|&(first, _)| !known_view(first * PAGE));
    #[cfg(feature = "diagnostics")]
    AHEAD_VIEWS.fetch_add((all - pieces.len()) as u64, std::sync::atomic::Ordering::Relaxed);
    j.asked += 1;
    j.ahead_asked = j.asked;
    j.ahead.clear();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(j, &pieces[i..k]);
        i = k;
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// Since the last frame line: ranges of view memory the guards hold that a
/// submission's askings ahead ([`ask_ahead`], [`ask_once`]) left out. Each
/// was a kernel asking that failed, or several, before.
#[cfg(feature = "diagnostics")]
pub(crate) static AHEAD_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept {
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ask_once_end();
    ask_ahead(ranges);
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    if j.ahead.is_empty() {
        // `ask_ahead` asked nothing (fewer than two ranges).
        j.asked += 1;
        j.ahead_asked = j.asked;
    }
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    for &(start, end) in ranges {
        if start >= end {
            continue;
        }
        // View memory the guards hold is not asked about: the asking can
        // only fail there, one failed kernel call for each such copy at
        // every submission, and `writes` answers it from the guards
        // (after triippywhale cc368c7c).
        if known_view(start) {
            #[cfg(feature = "diagnostics")]
            AHEAD_VIEWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if !j.ahead.iter().any(|&(a, b)| a <= first && last <= b) && ask_kernel(j, first, last) {
            j.ahead.push((first, last));
        }
    }
    j.kept = !j.ahead.is_empty();
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if j.kept {
        j.kept = false;
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    if !j.kept || len == 0 {
        return;
    }
    j.asked += 1;
    let now = j.asked;
    // The asking that stands moves with it: `asked` and `writes` give it as
    // "now", and a page noted written after "now" stays stale for every
    // copy that takes it (copied at `now`, written at `now + 1`): copied
    // again at every refresh, and a reason to settle flights
    // (fxceless/victory-fork#410).
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.written.insert(page, now);
    }
}

/// We wrote the 64 KiB page numbered `page` of title memory through a
/// view of our own (`crate::inplace::write_own`): no guard was opened and
/// no kernel write-watch bit set, so the journal is told here. The page,
/// and the same physical page at its other title addresses (`others`,
/// page numbers), count as written at a new asking, which every host copy
/// that holds them takes at its next refresh. Returns the asking that had
/// last found `page` written (0: never) and the new one, for the copy
/// that wrote to note itself current.
pub(crate) fn wrote_own(page: usize, others: &[usize]) -> (u64, u64) {
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    j.asked += 1;
    let now = j.asked;
    // As in [`wrote`]: an asking that stands for a submission, or for a
    // flush, moves with it, or a copy taking the page at the standing
    // asking would find it written "later" at every refresh.
    if j.kept || !j.ahead.is_empty() {
        j.ahead_asked = now;
    }
    let before = j.written.insert(page, now).unwrap_or(0);
    for &other in others {
        if other != page {
            j.written.insert(other, now);
        }
    }
    (before, now)
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`].
fn ask_run(j: &mut Journal, pieces: &[(usize, usize)]) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    if ask_kernel(j, first, last) {
        j.ahead.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(j, a);
    ask_run(j, b);
}

/// Asks the kernel for the written pages of pages `[first, last)` and notes
/// them in the journal under the ahead asking; false (and nothing changed)
/// if the range is not write-watched memory of one reservation.
fn ask_kernel(j: &mut Journal, first: usize, last: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the answer buffer holds `count` entries.
    let failed = unsafe {
        GetWriteWatch(
            WRITE_WATCH_FLAG_RESET,
            (first * PAGE) as *const _,
            (last - first) * PAGE,
            j.found.as_mut_ptr().cast(),
            &mut count,
            &mut granularity,
        )
    } != 0;
    if failed {
        return false;
    }
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    let now = j.ahead_asked;
    for k in 0..count {
        let page = j.found[k] / PAGE;
        j.written.insert(page, now);
    }
    true
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    j.ahead
        .iter()
        .any(|&(a, b)| a <= first && last <= b)
        .then(|| (j.ahead_asked, j.written.range(first..last).map(|(&p, &w)| (p, w)).collect()))
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    writes_how(start, end, guarded).map(|(now, written, _)| (now, written))
}

/// [`writes`], and whether the guards answered (the memory is view
/// memory, which the write watch does not know).
pub(crate) fn writes_how(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>, bool)> {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    let j = &mut *j;
    // Asked ahead with the submission's other ranges: the journal has it.
    if j.ahead.iter().any(|&(a, b)| a <= first && last <= b) {
        return Some((
            j.ahead_asked,
            j.written
                .range(first..last)
                .map(|(&p, &w)| (p, w))
                .collect(),
            false,
        ));
    }
    let mut count = (last - first) * PAGE / KERNEL_PAGE;
    j.found.resize(count.max(j.found.len()), 0);
    let mut granularity = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // View memory the guards already hold cannot be write-watched: the
    // kernel asking would only fail. Copies of it are flushed many times a
    // frame, each time paying that failed call before the guards answer.
    // With `VICTORY_WATCH_INTERVALS=1` the guards answer the asking that
    // finds it out under the one taking of their lock.
    let mut answered = None;
    let known_view = guarded
        && if intervals() {
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            answered = guard_settled_known(first * PAGE, last * PAGE).map(|(written, _)| written);
            #[cfg(feature = "diagnostics")]
            if answered.is_some() {
                crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
            }
            answered.is_some()
        } else {
            known_view(first * PAGE)
        };
    // SAFETY: the answer buffer holds `count` entries.
    let failed = known_view
        || unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                j.found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(
        if known_view {
            crate::copystat::C::WatchKnownView
        } else {
            crate::copystat::C::WatchFailed
        },
        failed as u64,
    );
    let by_guards = failed;
    #[cfg(feature = "diagnostics")]
    if failed && !known_view && guarded {
        failed_asking(first * PAGE, last * PAGE);
    }
    let guarded = if failed {
        count = 0;
        if !guarded {
            return None;
        }
        match answered {
            // (Counted when it was asked, above.)
            Some(written) => written,
            None => {
                #[cfg(feature = "diagnostics")]
                let guarding = std::time::Instant::now();
                let written = guard(first * PAGE, last * PAGE);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::GuardUs, guarding.elapsed().as_micros() as u64);
                written?
            }
        }
    } else {
        Vec::new()
    };
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        add(C::Watches, 1);
        add(C::WatchUs, started.elapsed().as_micros() as u64);
        slow(started.elapsed().as_micros() as u64);
    }
    j.asked += 1;
    let now = j.asked;
    let pages = j.found[..count].iter().map(|&at| at / PAGE).chain(guarded);
    for page in pages.collect::<Vec<_>>() {
        j.written.insert(page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
        by_guards,
    ))
}

/// [`writes`] with `guarded`, for memory a last asking found to be view
/// memory ([`writes_how`]): the write watch, which fails for views, is
/// not asked first. `None` if the memory is no view now; the caller then
/// asks [`writes`].
///
/// A copy or a texture in view memory asked the write watch at every
/// refresh, and a submission's one asking ([`ask_once`], [`ask_ahead`])
/// asked it again for each such range, halving runs that held one:
/// system calls that fail, thousands a frame. `VICTORY_GUARD_KNOWN=0`
/// asks the write watch first every time, as before.
///
/// Also whether every block of the range is clean after the asking
/// ([`guard_changes`] then tells whether it still is).
pub(crate) fn writes_guarded(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>, bool)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // Held across the guards' answer, as `writes` holds it: another asker
    // must not find the blocks clean before their writes are in the
    // journal.
    let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let (written, settled) = guard_settled(first * PAGE, last * PAGE)?;
    #[cfg(feature = "diagnostics")]
    {
        use crate::copystat::{C, add};
        let us = started.elapsed().as_micros() as u64;
        add(C::GuardUs, us);
        add(C::Watches, 1);
        add(C::WatchUs, us);
        slow(us);
    }
    j.asked += 1;
    let now = j.asked;
    for page in written {
        j.written.insert(page, now);
    }
    Some((
        now,
        j.written
            .range(first..last)
            .map(|(&p, &w)| (p, w))
            .collect(),
        settled,
    ))
}

/// Whether memory found to be view memory is asked of the guards alone
/// from then on ([`writes_guarded`]); `VICTORY_GUARD_KNOWN=0`: no.
pub(crate) fn guards_known() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_KNOWN").is_none_or(|v| v != "0"))
}

/// Diagnostics: one in 2,048 of the askings the kernel's write watch
/// refused for memory the guards did not know (some 200 a frame in the
/// first rooms, each followed by a question to Windows about the memory):
/// what the memory is and what the guards hold of its first block.
#[cfg(feature = "diagnostics")]
fn failed_asking(start: usize, end: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if !N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(2048) {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(start as *const _, &mut info, size_of_val(&info)) };
    let (protected, clean, absent, viewed, aliased) = {
        let g = guards();
        let b = start / BLOCK;
        (g.protected.contains(b), g.clean.contains(b), g.absent.contains(b), g.viewed.contains(b), g.aliased.contains(b))
    };
    tracing::info!(
        "a failed write-watch asking (one in 2048): {start:#x}+{:#x}; Windows says (answered {n}): base {:#x} region {:#x} state {:#x} type {:#x} protect {:#x} allocation protect {:#x}; \
         the guards of its first block: protected {protected} clean {clean} absent {absent} viewed {viewed} aliased {aliased}; is a view: {}",
        end - start,
        info.BaseAddress as usize,
        info.RegionSize,
        info.State,
        info.Type,
        info.Protect,
        info.AllocationProtect,
        is_view(start, end)
    );
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (page, write) in pages {
            if seen.get(&page).is_some_and(|&last| last >= write) {
                continue;
            }
            let (start, end) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            if start >= end {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            match ranges.last_mut() {
                Some((_, last)) if *last == start => *last = end,
                _ => ranges.push((start, end)),
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// `VICTORY_WATCH_INTERVALS=1` (off by default): the guards work a run of
/// blocks at a time, after victory-fork pull request #1279, which found
/// the guards' walks cost a step for each block of a range and a call into
/// Windows for each block they changed: an asking passes over a whole run
/// of clean blocks, or of holes known to be in a placeholder (no question to
/// Windows, until the runtime tells that something is mapped or committed
/// there), in one step; the blocks of a run that need guarding are made
/// read-only with one call for each run of them, and so are the other views
/// of their pages (one look at the views for the whole range, not one for
/// each block); a write that opens a block opens the other views of its
/// page the same way; and an asking that finds its first block is known
/// view memory takes the guards' lock once, not twice. The sets the guards
/// keep are runs of blocks either way (`BlockSet`), with the same answers.
pub(crate) fn intervals() -> bool {
    #[cfg(test)]
    if let Some(on) = INTERVALS_TEST.get() {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WATCH_INTERVALS").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// A test's choice for the thread it runs on (`None`: the environment's).
    static INTERVALS_TEST: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    /// Calls the guards made into Windows on this thread: protection
    /// changes, region queries, placeholder questions.
    static OS_CALLS: std::cell::Cell<[u64; 3]> = const { std::cell::Cell::new([0; 3]) };
}

/// Since the last line of the copy statistics (`crate::copystat`): what the
/// guards asked of Windows.
#[cfg(feature = "diagnostics")]
fn counted(c: crate::copystat::C) {
    crate::copystat::add(c, 1);
}

/// Changes the protection of blocks `[from, to)` in one call.
fn os_virtual_protect(from: usize, to: usize, protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::VirtualProtect;
    #[cfg(feature = "diagnostics")]
    counted(crate::copystat::C::WatchProtects);
    #[cfg(test)]
    OS_CALLS.with(|c| c.set([c.get()[0] + 1, c.get()[1], c.get()[2]]));
    let mut old = 0;
    // SAFETY: title view memory; only its protection changes.
    unsafe { VirtualProtect((from * BLOCK) as *const _, (to - from) * BLOCK, protect, &mut old) != 0 }
}

/// Asks Windows what is at `addr`.
fn os_virtual_query(addr: usize, info: &mut windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION) -> usize {
    use windows_sys::Win32::System::Memory::VirtualQuery;
    #[cfg(feature = "diagnostics")]
    counted(crate::copystat::C::WatchQueries);
    #[cfg(test)]
    OS_CALLS.with(|c| c.set([c.get()[0], c.get()[1] + 1, c.get()[2]]));
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery(addr as *const _, info, size_of_val(info)) }
}

/// Per block (its number folded onto the table), a count bumped under the
/// guards' lock whenever the block stops being guarded: bytes read of a
/// guarded block without the lock are still its bytes if, back under the
/// lock, the block is guarded and its count did not move (blocks sharing a
/// count only make the check fail more often). The fault handler reads the
/// bytes of an armed block this way ([`keep_before_unlocked`]): the lock is
/// not held across a 64 KiB read. After upstream VIctory #3035.
static OPENED: [std::sync::atomic::AtomicU32; OPENED_COUNTS] = [const { std::sync::atomic::AtomicU32::new(0) }; OPENED_COUNTS];
const OPENED_COUNTS: usize = 1 << 12;

fn opened(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &OPENED[block % OPENED_COUNTS]
}

/// Whether the block holding `start` is view memory the guards already
/// hold (read-only by our hand, or noted absent): asking the kernel's write
/// watch about it can only fail. `VICTORY_VIEW_ASK=1` (or
/// `VICTORY_GUARD_ASK=1`) asks the kernel anyway, as before.
fn known_view(start: usize) -> bool {
    if force_view_ask() {
        return false;
    }
    let g = guards();
    let first = start / BLOCK;
    g.is_known_view_block(first)
}

/// A set of blocks kept as disjoint runs `[start, end)` that touch no other
/// (`start -> end`), after victory-fork pull request #1279's `BlockSet`
/// (this replaces the bit words of pull request #987, which asked a range
/// "all in the set?" a word at a time, and the sets of single blocks, which
/// took a tree entry for each block of a run the guards made read-only).
/// Whether all of a range is in it, where the run that holds a block ends
/// and where the next one begins are one lookup in the tree, whatever the
/// length of the run: the guards ask that of the clean blocks some 10,000
/// times a frame, over hundreds of thousands of blocks, and made and took
/// back runs of hundreds at a time.
#[derive(Default)]
struct BlockSet(BTreeMap<usize, usize>);

impl BlockSet {
    const fn new() -> Self {
        Self(BTreeMap::new())
    }

    fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn contains(&self, block: usize) -> bool {
        self.0.range(..=block).next_back().is_some_and(|(_, &end)| block < end)
    }

    fn insert(&mut self, block: usize) {
        self.insert_range(block, block.saturating_add(1));
    }

    fn extend(&mut self, range: std::ops::Range<usize>) {
        self.insert_range(range.start, range.end);
    }

    /// Puts every block of `[from, to)` in the set.
    fn insert_range(&mut self, mut from: usize, mut to: usize) {
        if from >= to {
            return;
        }
        // The run that begins at or before `from` and reaches it joins.
        if let Some((&start, &end)) = self.0.range(..=from).next_back()
            && end >= from
        {
            if end >= to {
                return;
            }
            from = start;
        }
        // Runs that begin inside or touch the end join too.
        while let Some((&start, &end)) = self.0.range(from..=to).next() {
            self.0.remove(&start);
            to = to.max(end);
        }
        self.0.insert(from, to);
    }

    /// Takes `block` out; whether it was in.
    fn remove(&mut self, block: usize) -> bool {
        let Some((&start, &end)) = self.0.range(..=block).next_back() else {
            return false;
        };
        if block >= end {
            return false;
        }
        if start == block {
            self.0.remove(&start);
        } else {
            self.0.insert(start, block);
        }
        if block + 1 < end {
            self.0.insert(block + 1, end);
        }
        true
    }

    /// Takes every block of `[from, to)` out.
    fn remove_range(&mut self, from: usize, to: usize) {
        self.take_range(from, to);
    }

    /// Takes every block of `[from, to)` out and gives the runs it took, in
    /// order.
    fn take_range(&mut self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut taken = Vec::new();
        if from >= to {
            return taken;
        }
        // The run that begins before `from` and reaches into the range.
        if let Some((&start, &end)) = self.0.range(..from).next_back()
            && end > from
        {
            self.0.insert(start, from);
            taken.push((from, end.min(to)));
            if end > to {
                self.0.insert(to, end);
                return taken;
            }
        }
        // Runs that begin inside it.
        while let Some((&start, &end)) = self.0.range(from..to).next() {
            self.0.remove(&start);
            taken.push((start, end.min(to)));
            if end > to {
                self.0.insert(to, end);
                break;
            }
        }
        taken
    }

    /// Whether every block of `range` is in the set (an empty range is).
    fn holds(&self, range: std::ops::Range<usize>) -> bool {
        range.is_empty()
            || self.0.range(..=range.start).next_back().is_some_and(|(_, &end)| end >= range.end)
    }

    /// If `block` is in the set, where the run it is in ends (exclusive).
    fn run_end_at(&self, block: usize) -> Option<usize> {
        self.0.range(..=block).next_back().and_then(|(_, &end)| (block < end).then_some(end))
    }

    /// The first block at or after `block` that is in the set.
    fn next_from(&self, block: usize) -> Option<usize> {
        match self.run_end_at(block) {
            Some(_) => Some(block),
            None => self.0.range(block..).next().map(|(&start, _)| start),
        }
    }

    /// The runs of the set inside `[from, to)`, cut to it, in order.
    fn runs(&self, from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        let into = if from < to { self.0.range(..from).next_back().filter(|&(_, &end)| end > from) } else { None };
        let first = into.map(|(_, &end)| (from, end.min(to)));
        let inside = self.0.range(from..to.max(from)).map(move |(&start, &end)| (start, end.min(to)));
        first.into_iter().chain(inside)
    }

    /// The set's blocks in `range`, in order.
    fn range(&self, range: std::ops::Range<usize>) -> impl Iterator<Item = usize> + '_ {
        self.runs(range.start, range.end).flat_map(|(from, to)| from..to)
    }

    /// Whether any block of `[from, to)` is in the set.
    fn any_in(&self, from: usize, to: usize) -> bool {
        self.runs(from, to).next().is_some()
    }

    /// How many blocks of `[from, to)` are in the set.
    fn count_in(&self, from: usize, to: usize) -> usize {
        self.runs(from, to).map(|(a, b)| b - a).sum()
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: BlockSet,
    /// Of those, the ones not written since a copy took them.
    clean: BlockSet,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    /// With [`holes_level`] 2 those also in `clean` were found uncommitted
    /// and hold as holes; the others are due a look.
    absent: BlockSet,
    /// With `VICTORY_WATCH_INTERVALS=1`, the part of `absent` that lies in
    /// placeholder reservations ([`placeholder_region_info`]): pages come to
    /// be there only by mapping a view or making an allocation in a
    /// placeholder's place, which the runtime does and tells of
    /// ([`title_memory_remapped`], [`title_pages_changed`]), so Windows is
    /// not asked about them again until it does. Always inside `absent`:
    /// nothing leaves one without the other ([`Guards::forget_absent`]).
    placeholder_absent: BlockSet,
    /// Blocks whose physical page was guarded together with its other views
    /// (those views' blocks are in it too): a write to one opens them all.
    /// A write range can be huge (`fread`), so only these are looked up.
    aliased: BlockSet,
    /// With [`view_known`]: blocks made read-only at least once since the
    /// runtime last mapped or unmapped them. They are view memory whether
    /// their guard stands now or a write has opened it.
    viewed: BlockSet,
    /// Block ranges a kernel write is under way into ([`writing_held`]):
    /// `(first, end, id)`.
    held: Vec<(usize, usize, u64)>,
    /// `(guarded, alias)`: other views of a guarded block's page that were
    /// not guarded with it because a kernel write was under way into them;
    /// the guarded block is taken as written again when the write ends.
    deferred: Vec<(usize, usize)>,
    /// Clean blocks with another view of their page that is not guarded
    /// (a kernel write under way there, a protection refused, too many
    /// views): a write through it is not seen, so they are never armed
    /// (after upstream VIctory #2455).
    exposed: BlockSet,
    /// Blocks a submission's shaders write through marked views
    /// (`crate::marks`), from the moment they were found clean until the
    /// copy-back: what is known of their bytes from before ([`Armed`]).
    armed: BTreeMap<usize, Armed>,
    /// Blocks an asynchronous kernel write may still land in
    /// ([`writing_async`]): from, to, and until when. Treated as held.
    pins: Vec<(usize, usize, std::time::Instant)>,
    /// Room for blocks' bytes, made before the submission: the fault
    /// handler that keeps a block's bytes takes it from here and allocates
    /// nothing.
    spare: Vec<Box<[u8]>>,
    /// With [`holes_level`] 1 and 2: runs of uncommitted blocks as Windows
    /// described them in frame `holes_frame`, first block to end.
    holes: BTreeMap<usize, usize>,
    holes_frame: u64,
    /// With [`holes_level`] 2: the frame whose share of the holes was last
    /// made due ([`holes_due`]).
    due_frame: u64,
}

/// What an armed block's bytes were before the submission
/// (`crate::marks`).
pub(crate) enum Armed {
    /// Nothing changed it since it was armed: they are title memory's now.
    Untouched,
    /// Its bytes as they were when something was about to write it first.
    Saved(Box<[u8]>),
    /// It changed with its bytes from before not kept (a remapping, a write
    /// told when done, no room): unknown.
    Lost,
}

/// Blocks' bytes kept ready for armed blocks the title writes first
/// ([`arm`]).
const SPARE: usize = 32;

/// Arms `[start, end)` for a submission's shaders that mark their writes
/// (`crate::marks`): true if every block of it is guarded and clean, with
/// every other view of its pages guarded too, so that any change to it
/// until the copy-back is seen ([`armed_take`]). False changes nothing:
/// the caller keeps a snapshot instead.
pub(crate) fn arm(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let mut g = guards();
    if first >= last
        || !view_guard()
        || !g.clean.holds(first..last)
        || g.exposed.range(first..last).next().is_some()
        // Holes held clean ([`holes_level`] 2) have no bytes to keep.
        || g.absent.range(first..last).next().is_some()
    {
        return false;
    }
    for block in first..last {
        g.armed.entry(block).or_insert(Armed::Untouched);
    }
    while g.spare.len() < SPARE {
        g.spare.push(vec![0u8; BLOCK].into_boxed_slice());
    }
    true
}

/// What is known of the bytes from before of the armed block holding
/// `at`; it is armed no more (our own write back into it is no title
/// write). None if it was not armed.
pub(crate) fn armed_take(at: usize) -> Option<Armed> {
    guards().armed.remove(&(at / BLOCK))
}

/// Whether the 64 KiB block of title memory at `at` shows a physical page
/// that is guarded together with its other views: a write into one opens
/// them all ([`writing_held`]).
pub(crate) fn aliased(at: usize) -> bool {
    guards().aliased.contains(at / BLOCK)
}

/// The submission's copy-back is done: nothing is armed any more.
pub(crate) fn disarm() {
    let mut g = guards();
    let armed = std::mem::take(&mut g.armed);
    for (_, state) in armed {
        if let Armed::Saved(bytes) = state
            && g.spare.len() < SPARE
        {
            g.spare.push(bytes);
        }
    }
}

/// `block` is about to change (`before`: its bytes are still those from
/// before) or has changed: if armed and untouched, its bytes are kept, or
/// it becomes unknown.
fn touched(g: &mut Guards, block: usize, before: bool) {
    let Some(state) = g.armed.get_mut(&block) else {
        return;
    };
    if !matches!(state, Armed::Untouched) {
        return;
    }
    *state = Armed::Lost;
    if !before {
        return;
    }
    let Some(mut bytes) = g.spare.pop() else {
        return;
    };
    // Through the kernel: this may run in the fault handler.
    if crate::host::read_into_kernel((block * BLOCK) as *const u8, &mut bytes) {
        g.armed.insert(block, Armed::Saved(bytes));
    } else {
        g.spare.push(bytes);
    }
}

/// [`touched`] for the armed blocks of `[first, last)`.
fn touched_range(g: &mut Guards, first: usize, last: usize, before: bool) {
    if g.armed.is_empty() {
        return;
    }
    let armed: Vec<usize> = g.armed.range(first..last).map(|(&block, _)| block).collect();
    for block in armed {
        touched(g, block, before);
    }
}

/// Whether a block once guarded stays known as view memory while its
/// guard is open (`VICTORY_VIEW_KNOWN=1`; off by default).
///
/// A range whose first block the title wrote since the last check has
/// that block neither read-only nor noted absent, so nothing says it is a
/// view: the kernel's write watch is asked and fails, and then Windows is
/// asked what the memory is (`is_view`), a walk of the page tables to the
/// end of the pages that share the first one's state. In runs 222 and 225
/// that was 338-450 failed askings a frame and 6.5-7.8 ms a frame of the
/// submitting thread in `VirtualQuery`. With the switch the block is
/// remembered from the time it was first made read-only until the runtime
/// maps or unmaps it ([`title_memory_remapped`]).
///
/// `VICTORY_VIEW_KNOWN=alt`: twenty seconds with, twenty without, in turn,
/// each change said in the log, for measuring it in one scene. (Blocks
/// noted in one phase are forgotten at a remapping in either.)
fn view_known() -> bool {
    /// 0 off, 1 on, 2 in turn.
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    match *MODE.get_or_init(|| match std::env::var("VICTORY_VIEW_KNOWN").as_deref() {
        Ok("1") => 1,
        Ok("alt") => 2,
        _ => 0,
    }) {
        0 => false,
        1 => true,
        _ => {
            static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            let on = (EPOCH.get_or_init(std::time::Instant::now).elapsed().as_secs() / 20) % 2 == 1;
            static LAST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);
            if LAST.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) != u8::from(on) {
                tracing::info!(
                    "view memory stays known while its guard is open from now (VICTORY_VIEW_KNOWN=alt): {}",
                    if on { "ON" } else { "off, as usual" }
                );
            }
            on
        }
    }
}

static GUARDS: Mutex<Guards> = Mutex::new(Guards {
    protected: BlockSet::new(),
    clean: BlockSet::new(),
    absent: BlockSet::new(),
    placeholder_absent: BlockSet::new(),
    aliased: BlockSet::new(),
    viewed: BlockSet::new(),
    held: Vec::new(),
    deferred: Vec::new(),
    exposed: BlockSet::new(),
    armed: BTreeMap::new(),
    pins: Vec::new(),
    spare: Vec::new(),
    holes: BTreeMap::new(),
    holes_frame: 0,
    due_frame: 0,
});

impl Guards {
    /// Whether the guards hold `block` already (read-only by our hand, or
    /// noted absent), or know it as view memory ([`view_known`]): asking the
    /// kernel's write watch about it can only fail.
    fn is_known_view_block(&self, block: usize) -> bool {
        self.protected.contains(block)
            || self.absent.contains(block)
            || (view_known() && self.viewed.contains(block))
    }

    /// `[from, to)` is no longer noted absent: the blocks are mapped or
    /// committed now, or about to be looked at as so.
    fn forget_absent(&mut self, from: usize, to: usize) {
        self.absent.remove_range(from, to);
        if !self.placeholder_absent.is_empty() {
            self.placeholder_absent.remove_range(from, to);
        }
    }

    /// Whether a kernel write is under way into `block` and how far the
    /// state of the blocks after it, up to `limit`, is the same: one answer
    /// for the run (`false` up to the next range a write is under way into,
    /// `true` up to where the first range that holds `block` ends). The run
    /// may end earlier than it must, never later; expired pins go.
    fn writing_span(&mut self, block: usize, limit: usize) -> (bool, usize) {
        if !self.pins.is_empty() {
            let now = std::time::Instant::now();
            self.pins.retain(|&(_, _, until)| until > now);
        }
        let mut end = limit;
        let ranges = self.held.iter().map(|&(from, to, _)| (from, to)).chain(self.pins.iter().map(|&(from, to, _)| (from, to)));
        for (from, to) in ranges {
            if (from..to).contains(&block) {
                return (true, to.min(limit).max(block + 1));
            }
            if from > block {
                end = end.min(from);
            }
        }
        (false, end)
    }

    /// Whether a kernel write is under way into `block` (held, or pinned
    /// for an asynchronous one: [`writing_async`]); expired pins go.
    fn writing_into(&mut self, block: usize) -> bool {
        if self.held.iter().any(|&(from, to, _)| (from..to).contains(&block)) {
            return true;
        }
        if self.pins.is_empty() {
            return false;
        }
        let now = std::time::Instant::now();
        self.pins.retain(|&(_, _, until)| until > now);
        self.pins.iter().any(|&(from, to, _)| (from..to).contains(&block))
    }
}

fn guards() -> std::sync::MutexGuard<'static, Guards> {
    GUARDS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Clean blocks made written, by region of addresses ([`region_shift`];
/// folded into [`REGIONS`] counters): while the count of a range's regions
/// stays as it was, no block of it has been taken out of the clean ones,
/// so a range all clean then is all clean still ([`guard_changes`]).
/// Counted under the guards' lock, after the blocks are taken out.
static REGION_CHANGES: [AtomicU64; REGIONS] = [const { AtomicU64::new(0) }; REGIONS];
const REGIONS: usize = 16384;

/// The bits of an address below its region: regions of
/// `VICTORY_CLEAN_REGION_KB` KiB (1,024 if unset; 65,536 as before), at
/// least a block. Of 64 MiB, the regions were too large to say anything:
/// the title writes some of nearly every 64 MiB of its view memory every
/// frame (its big GPU heap is 174 MB), so of some 9,800 askings a frame
/// only about 300 found their range's regions unchanged. Smaller regions
/// only make the answer finer: a range whose regions did not change has no
/// block taken out of the clean ones, whatever their size.
/// The size of [`region_shift`]'s regions in KiB (for the frame line).
#[cfg(feature = "diagnostics")]
pub(crate) fn clean_region_kb() -> usize {
    (1usize << region_shift()) >> 10
}

fn region_shift() -> u32 {
    static SHIFT: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *SHIFT.get_or_init(|| {
        let kb = std::env::var("VICTORY_CLEAN_REGION_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&kb| kb > 0)
            .unwrap_or(1024);
        (kb.saturating_mul(1024)).max(BLOCK).next_power_of_two().trailing_zeros()
    })
}

/// Counts a change in the regions of blocks `[from, to)`.
fn changed(from: usize, to: usize) {
    if from >= to {
        return;
    }
    let (first, last) = (block_region(from), block_region(to - 1));
    if last - first >= REGIONS {
        for counter in &REGION_CHANGES {
            counter.fetch_add(1, Ordering::Release);
        }
        return;
    }
    for region in first..=last {
        REGION_CHANGES[region % REGIONS].fetch_add(1, Ordering::Release);
    }
}

fn block_region(block: usize) -> usize {
    block.saturating_mul(BLOCK) >> region_shift()
}

/// The changes counted so far in the regions of `[start, end)`: as long
/// as it is the same, no guarded block there was written, mapped or
/// unmapped since. It only grows.
pub(crate) fn guard_changes(start: usize, end: usize) -> u64 {
    if start >= end {
        return 0;
    }
    let shift = region_shift();
    let (first, last) = (start >> shift, (end - 1) >> shift);
    if last - first >= REGIONS {
        return REGION_CHANGES.iter().map(|c| c.load(Ordering::Acquire)).fold(0, u64::wrapping_add);
    }
    (first..=last)
        .map(|region| REGION_CHANGES[region % REGIONS].load(Ordering::Acquire))
        .fold(0, u64::wrapping_add)
}

/// Whether the block `page` is read-only by our hand and unwritten since a
/// copy took it (diagnostics of `VICTORY_BACK_OWN_CHECK`).
pub(crate) fn clean(page: usize) -> bool {
    guards().clean.contains(page)
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    guard_settled(start, end).map(|(written, _)| written)
}

/// [`guard`], and whether every block of the range is clean after it:
/// none absent, held or left unguarded, which the next asking would take
/// as written again whatever happened.
fn guard_settled(start: usize, end: usize) -> Option<(Vec<usize>, bool)> {
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    install();
    // One taking of the guards' lock when the range is known to be a view
    // (nearly every asking): the lock is the fault handler's too.
    let mut g = guards();
    let known = !ask_every_time() && g.is_known_view_block(start / BLOCK);
    if !known {
        drop(g);
        if !is_view(start, end) {
            return None;
        }
        g = guards();
    }
    Some(guard_locked(&mut g, start / BLOCK, end.div_ceil(BLOCK)))
}

/// `VICTORY_GUARD_ASK=1`: the guards ask Windows whether a range is view
/// memory every time.
fn ask_every_time() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
}

/// [`guard_settled`] for a range whose first block the guards know already
/// as view memory, answered under one taking of their lock, with the
/// asking that found that out (`VICTORY_WATCH_INTERVALS=1`, from
/// [`writes_how`]: it took the lock for the one and again for the other).
/// `None` if they do not (or `VICTORY_VIEW_ASK=1`, `VICTORY_GUARD_ASK=1`
/// ask Windows anyway): the range is for the kernel's write watch to
/// answer, as before.
fn guard_settled_known(start: usize, end: usize) -> Option<(Vec<usize>, bool)> {
    if force_view_ask() || ask_every_time() {
        return None;
    }
    install();
    let mut g = guards();
    if !g.is_known_view_block(start / BLOCK) {
        return None;
    }
    Some(guard_locked(&mut g, start / BLOCK, end.div_ceil(BLOCK)))
}

/// Whether `VICTORY_VIEW_ASK=1` or `VICTORY_GUARD_ASK=1` has the kernel
/// asked even for blocks the guards know.
fn force_view_ask() -> bool {
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASK.get_or_init(|| {
        ["VICTORY_VIEW_ASK", "VICTORY_GUARD_ASK"]
            .iter()
            .any(|n| std::env::var_os(n).is_some_and(|v| v == "1"))
    })
}

/// [`guard_settled`] with the guards' lock held, for the blocks
/// `[first, last)` of a range known to be view memory.
fn guard_locked(g: &mut Guards, first: usize, last: usize) -> (Vec<usize>, bool) {
    apply_changed(g);
    holes_due(g);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::GuardAsks, 1);
    if g.clean.holds(first..last) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardAllClean, 1);
        // Nothing written, mapped or new since the range was last taken.
        return (Vec::new(), true);
    }
    let written = if intervals() { guard_walk_runs(g, first, last) } else { guard_walk_blocks(g, first, last) };
    (written, g.clean.holds(first..last))
}

/// [`guard_locked`]'s walk over the range, a block at a time: the pages of
/// the blocks found written (not guarded, or written since guarded), which
/// it guards again.
fn guard_walk_blocks(g: &mut Guards, first: usize, last: usize) -> Vec<usize> {
    let mut written = Vec::new();
    let mut run: Option<usize> = None;
    // The range's clean blocks, in order: read off the set in one pass,
    // not looked up one block at a time. A frame asks about some 10 GB of
    // view memory, 150,000 blocks, nearly all clean: the lookups were most
    // of the 60-90 ms a frame of "guards" (run 54). What the loop adds to
    // the set meanwhile is the block it stands at or ones before it.
    let clean: Vec<usize> = g.clean.range(first..last).collect();
    let mut next_clean = 0;
    let mut uncommitted_until = first;
    for block in first..=last {
        while next_clean < clean.len() && clean[next_clean] < block {
            next_clean += 1;
        }
        let is_clean = next_clean < clean.len() && clean[next_clean] == block;
        let mut open = block < last && !is_clean;
        if open && g.absent.contains(block) {
            // Ordinary commits need no runtime mapping notification. Reuse
            // this asking's query for the following blocks in the same region.
            if block >= uncommitted_until {
                uncommitted_until = hole_end(g, block);
            }
            open = block >= uncommitted_until;
            if open {
                g.forget_absent(block, block + 1);
                if holes_level() == 2 {
                    untold(block);
                }
            } else if holes_level() == 2 {
                // A hole still: it holds until it is due again, or told
                // mapped or committed.
                g.clean.insert(block);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::HolesLooked, 1);
            }
        }
        if open {
            written.extend(block * BLOCK / PAGE..(block + 1) * BLOCK / PAGE);
            if g.writing_into(block) {
                // A kernel write is under way here: guarding the block
                // would fail it. Taken as written; the next copy after the
                // write guards it.
            } else if g.protected.contains(block) {
                // Written through the runtime, or guarded for another
                // view's sake, still read-only.
                g.clean.insert(block);
            } else {
                run.get_or_insert(block);
                continue;
            }
        }
        if let Some(from) = run.take() {
            protect(g, from, block);
        }
    }
    written
}

/// [`guard_walk_blocks`] a run of blocks at a time
/// (`VICTORY_WATCH_INTERVALS=1`): the same blocks are found written and
/// guarded, with a step for each run of blocks that are clean, holes,
/// already read-only, or in need of a guard, and one call to make a run
/// read-only (after victory-fork pull request #1279's `guard_locked`). Holes
/// known to lie in a placeholder reservation are passed over with no
/// question to Windows.
fn guard_walk_runs(g: &mut Guards, first: usize, last: usize) -> Vec<usize> {
    /// Guards the run of unguarded blocks that has ended.
    fn flush(g: &mut Guards, run: &mut Option<(usize, usize)>) {
        if let Some((from, to)) = run.take() {
            protect(g, from, to);
        }
    }
    let mut written = Vec::new();
    // Blocks `[from, to)` in need of a guard, until something else ends
    // the run.
    let mut run: Option<(usize, usize)> = None;
    let mut uncommitted_until = first;
    let mut cursor = first;
    while cursor < last {
        // Clean: nothing to do for the whole run.
        if let Some(end) = g.clean.run_end_at(cursor) {
            flush(g, &mut run);
            cursor = end.min(last);
            continue;
        }
        if let Some(absent_end) = g.absent.run_end_at(cursor) {
            // Not clean, noted absent: a hole, or about to be found
            // committed. Not past the next clean block, whose own answer
            // stands.
            let next_clean = g.clean.next_from(cursor).unwrap_or(usize::MAX);
            let hole_to = absent_end.min(last).min(next_clean);
            if let Some(placeholder_end) = g.placeholder_absent.run_end_at(cursor) {
                // In a placeholder reservation: nothing comes to be there
                // without the runtime telling of it, which takes the blocks
                // out of the holes.
                let to = placeholder_end.min(hole_to);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WatchHolesSkipped, (to - cursor) as u64);
                if holes_level() == 2 {
                    g.clean.insert_range(cursor, to);
                }
                flush(g, &mut run);
                cursor = to;
                continue;
            }
            if cursor >= uncommitted_until {
                uncommitted_until = hole_end(g, cursor);
            }
            if cursor < uncommitted_until {
                let to = uncommitted_until.min(hole_to);
                if holes_level() == 2 {
                    // A hole still: it holds until it is due again, or told
                    // mapped or committed.
                    g.clean.insert_range(cursor, to);
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::HolesLooked, (to - cursor) as u64);
                }
                flush(g, &mut run);
                cursor = to;
                continue;
            }
            // Committed now (the next block of the run is asked about again).
            g.forget_absent(cursor, cursor + 1);
            if holes_level() == 2 {
                untold(cursor);
            }
        }
        // Blocks to take as written, up to the next that is clean or a hole.
        let open_end = last
            .min(g.clean.next_from(cursor).unwrap_or(usize::MAX))
            .min(g.absent.next_from(cursor).unwrap_or(usize::MAX))
            .max(cursor + 1);
        let mut block = cursor;
        while block < open_end {
            let (writing, span_end) = g.writing_span(block, open_end);
            if writing {
                written.extend(block * BLOCK / PAGE..span_end * BLOCK / PAGE);
                // A kernel write is under way here: guarding the blocks
                // would fail it. Taken as written; the next copy after the
                // write guards them.
                flush(g, &mut run);
            } else if let Some(end) = g.protected.run_end_at(block) {
                // Written through the runtime, or guarded for another
                // view's sake, still read-only.
                let to = end.min(span_end);
                written.extend(block * BLOCK / PAGE..to * BLOCK / PAGE);
                flush(g, &mut run);
                g.clean.insert_range(block, to);
                block = to;
                continue;
            } else {
                let to = g.protected.next_from(block).map_or(span_end, |next| next.min(span_end));
                written.extend(block * BLOCK / PAGE..to * BLOCK / PAGE);
                match &mut run {
                    Some((_, end)) if *end == block => *end = to,
                    _ => {
                        flush(g, &mut run);
                        run = Some((block, to));
                    }
                }
                block = to;
                continue;
            }
            block = span_end;
        }
        cursor = open_end;
    }
    flush(g, &mut run);
    written
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION};
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let n = os_virtual_query(at, &mut info);
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// Another view a kernel write is under way into ([`writing_held`]) is
/// left writable, and the guarded block is taken as written again when
/// that write ends. `VICTORY_VIEW_GUARD=0` leaves the other views as they
/// are, as before.
fn protect(g: &mut Guards, from: usize, to: usize) {
    protect_here(g, from, to);
    if !view_guard() {
        return;
    }
    if intervals() {
        protect_other_views(g, from, to);
        return;
    }
    for (base, bytes) in crate::inplace::views_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK)) {
        let first = (base / BLOCK).max(from);
        let last = (base.saturating_add(bytes).div_ceil(BLOCK)).min(to);
        for block in first..last {
            let shown = crate::inplace::pages_of(block * BLOCK);
            // One view (nothing else to guard), or the page the title shows
            // wherever it has nothing (thousands of views): each view of
            // that one is guarded by itself.
            if shown.len() < 2 {
                continue;
            }
            if shown.len() > MANY_VIEWS {
                // Not guarded together: never armed.
                g.exposed.insert(block);
                continue;
            }
            #[cfg(feature = "diagnostics")]
            ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            for alias in shown {
                let alias = alias / BLOCK;
                g.aliased.insert(alias);
                if alias == block {
                    continue;
                }
                if g.held.iter().any(|&(from, to, _)| (from..to).contains(&alias)) {
                    // The kernel is writing there now, and a protection
                    // change would fail that write.
                    if !g.deferred.contains(&(block, alias)) {
                        g.deferred.push((block, alias));
                    }
                    g.exposed.insert(block);
                    continue;
                }
                if g.writing_into(alias) {
                    // An asynchronous write may land there: left open, and
                    // what the guarded block shows is taken as written (the
                    // next check guards both once the pin is over).
                    g.clean.remove(block);
                    g.exposed.insert(block);
                    changed(block, block + 1);
                    continue;
                }
                if !protect_alias(g, alias) {
                    g.exposed.insert(block);
                }
            }
        }
    }
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Makes `block` read-only: another view of pages a copy has just taken
/// through its own view, so that a write through this one faults too. It is
/// not noted clean. The copies of title memory at this view have not taken
/// the pages: noted clean, the block would not be reported written at their
/// next check and they would keep the bytes from before the write (`guard`
/// reports a block that is read-only and not clean as written, then notes it
/// clean). A block that is clean stays so: had the pages been written since
/// its copies took them, `open` would have opened it.
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    if g.protected.contains(block) {
        return true;
    }
    if os_virtual_protect(block, block + 1, PAGE_READONLY) {
        g.protected.insert(block);
        if view_known() {
            g.viewed.insert(block);
        }
        return true;
    }
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::PAGE_READONLY;
    if intervals() {
        protect_here_by_regions(g, from, to);
        return;
    }
    let set = |from: usize, to: usize| os_virtual_protect(from, to, PAGE_READONLY);
    let note = |g: &mut Guards, from: usize, to: usize| {
        g.protected.extend(from..to);
        g.clean.extend(from..to);
        if view_known() {
            g.viewed.extend(from..to);
        }
    };
    if set(from, to) {
        note(g, from, to);
        return;
    }
    // Block by block; a block that is not committed answers for the whole
    // uncommitted run it begins (one question, no protection asked for the
    // rest: 77 runs a frame were refused whole in the world, with 10,264
    // questions to Windows and 1,120 protections a frame, run int-i-1).
    let mut block = from;
    while block < to {
        if set(block, block + 1) {
            note(g, block, block + 1);
            block += 1;
            continue;
        }
        #[cfg(feature = "diagnostics")]
        let error = std::io::Error::last_os_error();
        let end = uncommitted_end(block).min(to);
        if end > block {
            g.absent.extend(block..end);
            if holes_level() == 2 {
                // Nothing to copy there until it is told mapped or
                // committed: the asking's first look takes it as clean.
                g.clean.extend(block..end);
            }
            block = end;
        } else {
            // Diagnostics: a committed block that will not be made
            // read-only is reported written at every asking and never
            // known to the guards (one in 1,024 said).
            #[cfg(feature = "diagnostics")]
            {
                static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(1024) {
                    tracing::info!("a block of title memory could not be made read-only (one in 1024): {:#x}: {error}", block * BLOCK);
                }
            }
            block += 1;
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let n = os_virtual_query(block * BLOCK, &mut info);
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// What Windows says of the region that holds `block` when asked how it was
/// reserved (`NtQueryVirtualMemory`, `MemoryRegionInformationEx`): whether
/// it is a placeholder reservation, and where the allocation ends (a block
/// number past `block`). Memory in a placeholder comes to be only by
/// mapping a view, or making an allocation, in its place, which the
/// runtime does and tells of ([`title_memory_remapped`],
/// [`title_pages_changed`]). An ordinary reservation can be committed by
/// anybody, and free memory taken by anybody, with no word to us:
/// `VirtualQuery` does not tell the three apart, this question does.
fn placeholder_region_info(block: usize) -> (bool, usize) {
    /// `MEMORY_REGION_INFORMATION` (ntddk); only the kinds and the size are
    /// read.
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: isize,
            base: *const std::ffi::c_void,
            class: u32,
            info: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    // (`RegionType`'s ninth bit: private, mapped data file, mapped image,
    // mapped page file, mapped physical, direct mapped, software enclave,
    // 64 KiB pages, placeholder reservation.)
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let Some(addr) = block.checked_mul(BLOCK) else {
        return (false, block.saturating_add(1));
    };
    #[cfg(feature = "diagnostics")]
    counted(crate::copystat::C::WatchPlaceholderQueries);
    #[cfg(test)]
    OS_CALLS.with(|c| c.set([c.get()[0], c.get()[1], c.get()[2] + 1]));
    let mut region = Region::default();
    // SAFETY: the answer's room and its size; the kernel checks the address.
    let status = unsafe {
        NtQueryVirtualMemory(
            -1, // the current process
            addr as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    if status < 0 {
        return (false, block.saturating_add(1));
    }
    let end = region.allocation_base.saturating_add(region.region_size) / BLOCK;
    (region.region_type & PLACEHOLDER_RESERVATION != 0 && end > block, end.max(block.saturating_add(1)))
}

/// `[from, to)` is read-only by our hand now, and committed: noted guarded
/// (and clean when `clean`), and no longer noted absent.
fn note_protected(g: &mut Guards, from: usize, to: usize, clean: bool) {
    if g.absent.any_in(from, to) {
        // Found committed or mapped without a word (or a word not heard yet):
        // what a copy took of it as zeros is not what it shows.
        for (a, b) in g.absent.take_range(from, to) {
            g.placeholder_absent.remove_range(a, b);
            if !clean {
                g.clean.remove_range(a, b);
                changed(a, b);
            }
        }
        g.holes.clear();
    }
    g.protected.insert_range(from, to);
    if clean {
        g.clean.insert_range(from, to);
    }
    if view_known() {
        g.viewed.insert_range(from, to);
    }
}

/// `[from, to)` is not committed (one region of Windows'): noted absent,
/// and where it lies in a placeholder reservation, known as holes that stay
/// so until the runtime tells otherwise.
fn note_absent_span(g: &mut Guards, from: usize, to: usize) {
    if from >= to {
        return;
    }
    g.absent.insert_range(from, to);
    if holes_level() == 2 {
        // Nothing to copy there until it is told mapped or committed: the
        // asking's first look takes it as clean.
        g.clean.insert_range(from, to);
    }
    let mut block = from;
    while block < to {
        let (placeholder, end) = placeholder_region_info(block);
        let next = end.min(to).max(block + 1);
        if placeholder {
            g.placeholder_absent.insert_range(block, next);
        }
        block = next;
    }
}

/// `block` would not be made read-only: where the uncommitted blocks it
/// begins end, noted absent, or `block + 1` for a committed block that
/// will not be guarded.
fn handle_protect_failure(g: &mut Guards, block: usize, limit: usize) -> usize {
    #[cfg(feature = "diagnostics")]
    let error = std::io::Error::last_os_error();
    let end = uncommitted_end(block).min(limit);
    if block < end {
        note_absent_span(g, block, end);
        return end;
    }
    // Diagnostics: a committed block that will not be made read-only is
    // reported written at every asking and never known to the guards (one
    // in 1,024 said).
    #[cfg(feature = "diagnostics")]
    {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed).is_multiple_of(1024) {
            tracing::info!("a block of title memory could not be made read-only (one in 1024): {:#x}: {error}", block * BLOCK);
        }
    }
    block + 1
}

/// [`protect_here`] with `VICTORY_WATCH_INTERVALS=1`: one call for the run,
/// and where Windows refuses it (the run spans views, or holes) one for each
/// region of Windows' that is committed, so that no block is tried alone
/// where a whole view would do, and no failing call is made for a hole.
fn protect_here_by_regions(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_READONLY};
    if os_virtual_protect(from, to, PAGE_READONLY) {
        note_protected(g, from, to, true);
        return;
    }
    if to <= from + 1 {
        handle_protect_failure(g, from, to);
        return;
    }
    let mut at = from;
    while at < to {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if os_virtual_query(at * BLOCK, &mut info) == 0 {
            at += 1;
            continue;
        }
        let region_end = ((info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK).min(to);
        if matches!(info.State, MEM_RESERVE | MEM_FREE) {
            if region_end > at {
                note_absent_span(g, at, region_end);
                at = region_end;
            } else {
                // A block that is part uncommitted: no guard, and not wholly
                // a hole.
                at += 1;
            }
            continue;
        }
        let sub_to = region_end.max(at + 1);
        if os_virtual_protect(at, sub_to, PAGE_READONLY) {
            note_protected(g, at, sub_to, true);
            at = sub_to;
        } else if sub_to > at + 1 {
            let mut block = at;
            while block < sub_to {
                if os_virtual_protect(block, block + 1, PAGE_READONLY) {
                    note_protected(g, block, block + 1, true);
                    block += 1;
                } else {
                    block = handle_protect_failure(g, block, sub_to).max(block + 1);
                }
            }
            at = sub_to;
        } else {
            at = handle_protect_failure(g, at, to).max(at + 1);
        }
    }
}

/// Makes the blocks `[from, to)`, other views of pages a copy has just
/// taken through its own view, read-only in one call ([`protect_alias`] for
/// each of them): not noted clean, for the reasons given there. Where Windows
/// refuses the run, by region, then by block.
fn protect_alias_run(g: &mut Guards, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY};
    if os_virtual_protect(from, to, PAGE_READONLY) {
        note_protected(g, from, to, false);
        return;
    }
    if to <= from + 1 {
        return;
    }
    let mut at = from;
    while at < to {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if os_virtual_query(at * BLOCK, &mut info) == 0 {
            at += 1;
            continue;
        }
        let region_end = (((info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK).min(to)).max(at + 1);
        if info.State != MEM_COMMIT {
            at = region_end;
            continue;
        }
        if os_virtual_protect(at, region_end, PAGE_READONLY) {
            note_protected(g, at, region_end, false);
        } else if region_end > at + 1 {
            for block in at..region_end {
                if os_virtual_protect(block, block + 1, PAGE_READONLY) {
                    note_protected(g, block, block + 1, false);
                }
            }
        }
        at = region_end;
    }
}

/// [`protect`]'s part for the other views of the pages of blocks
/// `[from, to)`, with `VICTORY_WATCH_INTERVALS=1`: the views are looked at
/// once for the whole range, and the blocks that need a guard are made
/// read-only a run at a time.
fn protect_other_views(g: &mut Guards, from: usize, to: usize) {
    let shown = crate::inplace::shown_between(from.saturating_mul(BLOCK), to.saturating_mul(BLOCK));
    if shown.is_empty() {
        return;
    }
    // The other views to guard, and for which block each.
    let mut wanted: Vec<(usize, usize)> = Vec::new();
    for (block, views) in shown {
        let Some(views) = views else {
            // The page the title shows wherever it has nothing (thousands of
            // views): each view of that one is guarded by itself, and not
            // guarded together: never armed.
            g.exposed.insert(block);
            continue;
        };
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        for alias in views {
            g.aliased.insert(alias);
            if alias == block {
                continue;
            }
            if g.held.iter().any(|&(from, to, _)| (from..to).contains(&alias)) {
                // The kernel is writing there now, and a protection change
                // would fail that write.
                if !g.deferred.contains(&(block, alias)) {
                    g.deferred.push((block, alias));
                }
                g.exposed.insert(block);
                continue;
            }
            if g.writing_into(alias) {
                // An asynchronous write may land there: left open, and what
                // the guarded block shows is taken as written (the next
                // check guards both once the pin is over).
                g.clean.remove(block);
                g.exposed.insert(block);
                changed(block, block + 1);
                continue;
            }
            wanted.push((alias, block));
        }
    }
    // Neighbours are one call.
    let mut blocks: Vec<usize> = wanted.iter().map(|&(alias, _)| alias).filter(|&alias| !g.protected.contains(alias)).collect();
    blocks.sort_unstable();
    blocks.dedup();
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        protect_alias_run(g, blocks[i], blocks[k - 1] + 1);
        i = k;
    }
    for (alias, block) in wanted {
        if !g.protected.contains(alias) {
            g.exposed.insert(block);
        }
    }
}

/// How long what Windows said of a run of uncommitted blocks holds
/// (`VICTORY_GUARD_HOLES_FRAME`): 0 (unset) every asking questions Windows
/// again; 1 for the rest of the frame; 2 until the runtime tells of a
/// mapping or a commit there (after victory-fork pull request #987).
///
/// The title's streamed buffers lie over placeholders with holes, and a
/// submission's askings walk them: 10,264 questions a frame in the world,
/// 7.5 ms of the submitting thread (run int-i-1), nearly all with the
/// answer of the asking before.
///
/// shortcut (1): a block the title commits by an ordinary commit (no word
/// from the runtime) after the frame's first question about it is copied
/// as zeros until the next frame begins.
///
/// shortcut (2): a hole found holds, with no question and no walk of its
/// blocks (they count as clean), until the runtime tells of a mapping
/// ([`title_memory_remapped`]) or of a commit ([`title_pages_changed`]: the
/// title's `VirtualAlloc` and `XMemVirtualAlloc`, `XMemAllocDefault`, and
/// our own allocations for it), or until it is due a look again
/// ([`holes_due`]). Memory committed in a way the runtime does not tell of
/// is copied as zeros until then, and is logged when the look finds it.
fn holes_level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOLES_FRAME")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&v| v <= 2)
            .unwrap_or(0)
    })
}

/// Ranges told by [`title_pages_changed`] and not applied yet: the next
/// asking takes them, so the title's threads never wait for the guards.
static CHANGED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static CHANGED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the runtime should tell of ordinary commits ([`holes_level`]
/// 2).
pub fn title_pages_told() -> bool {
    holes_level() == 2
}

/// The title's memory `[at, at + len)` was committed by an ordinary call
/// (no mapping changed): with [`holes_level`] 2, the holes noted there are
/// looked at again; so are those the guards know lie in a placeholder
/// reservation with `VICTORY_WATCH_INTERVALS=1`, which they do not ask
/// Windows about until they are told (the runtime tells of the
/// commits it makes in a placeholder's place). Nothing to do otherwise.
pub fn title_pages_changed(at: usize, len: usize) {
    if (!title_pages_told() && !intervals()) || len == 0 {
        return;
    }
    CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push((at, len));
    CHANGED_ANY.store(true, std::sync::atomic::Ordering::Release);
    // The regions' counts move now (no lock): a refresh that passes over a
    // range noted all clean (`crate::shadow`'s clean spans) asks the guards
    // again, and that asking applies what was told. (Only with
    // [`holes_level`] 2, where holes are held clean: with the switch alone
    // a range with a hole in it is never noted all clean, so the next asking
    // comes anyway and the title's commits do not make the clean spans fail.)
    if title_pages_told() {
        changed(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    }
}

/// Applies what [`title_pages_changed`] was told since the last asking.
fn apply_changed(g: &mut Guards) {
    if !CHANGED_ANY.swap(false, std::sync::atomic::Ordering::AcqRel) {
        return;
    }
    let told = std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
    for (at, len) in told {
        let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
        let absent = g.absent.take_range(first, last);
        for &(from, to) in &absent {
            g.placeholder_absent.remove_range(from, to);
            g.clean.remove_range(from, to);
        }
        if let (Some(&(from, _)), Some(&(_, to))) = (absent.first(), absent.last()) {
            g.holes.clear();
            changed(from, to);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::HolesTold, absent.iter().map(|&(from, to)| (to - from) as u64).sum());
    }
}

/// With [`holes_level`] 2: every how many frames a hole is looked at again
/// (`VICTORY_GUARD_HOLES_RECHECK`, 16 unset; 0 never).
fn holes_recheck() -> usize {
    static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        std::env::var("VICTORY_GUARD_HOLES_RECHECK")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(16)
    })
}

/// With [`holes_level`] 2, once a frame: a share of the holes (their words
/// of blocks by number, one share in [`holes_recheck`] each frame) is no
/// longer clean, so the askings of this frame and later question Windows
/// about them again, each once.
fn holes_due(g: &mut Guards) {
    if holes_level() != 2 {
        return;
    }
    let every = holes_recheck();
    let frame = crate::queue::presented();
    if every == 0 || g.due_frame == frame {
        return;
    }
    g.due_frame = frame;
    let turn = frame as usize % every;
    let Guards { absent, clean, .. } = g;
    let mut due = Vec::new();
    // The share is by words of 64 blocks, as it was when the holes were
    // kept as bits: the holes inside each word of the turn's.
    for (from, to) in absent.runs(0, usize::MAX) {
        let mut word = from / 64;
        word += (turn + every - word % every) % every;
        while word * 64 < to {
            clean.remove_range((word * 64).max(from), ((word + 1) * 64).min(to));
            due.push(word);
            word += every;
        }
    }
    // The regions' counts move, or a range noted all clean
    // (`crate::shadow`'s clean spans) would pass over the hole for good.
    due.dedup();
    for word in due {
        changed(word * 64, word * 64 + 64);
    }
}

/// A hole that was due a look is committed or mapped, and the runtime had
/// not told ([`holes_level`] 2): counted, the first ones named with what
/// Windows says of them (which way of committing the runtime misses).
fn untold(block: usize) {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let seen = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::HolesUntold, 1);
    if seen > 48 && !seen.is_power_of_two() {
        return;
    }
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    tracing::warn!(
        address = format_args!("{:#x}", block * BLOCK),
        state = format_args!("{:#x}", info.State),
        kind = format_args!("{:#x}", info.Type),
        allocation = format_args!("{:p}", info.AllocationBase),
        region = info.RegionSize,
        seen,
        "a hole was committed or mapped with no word from the runtime"
    );
}

/// [`uncommitted_end`] of an absent `block`, from this frame's answers
/// with [`holes_level`] 1 and 2.
fn hole_end(g: &mut Guards, block: usize) -> usize {
    if holes_level() == 0 {
        return uncommitted_end(block);
    }
    let frame = crate::queue::presented();
    if g.holes_frame != frame {
        g.holes.clear();
        g.holes_frame = frame;
    }
    if let Some((_, &end)) = g.holes.range(..=block).next_back()
        && block < end
    {
        return end;
    }
    let end = uncommitted_end(block);
    if end > block {
        g.holes.insert(block, end);
    }
    end
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; true if any was guarded. The same physical pages at
/// every other view of them are opened too: the write that faulted (or is
/// ours, `crate::host::copy_mapped`) goes through one view, and every
/// guard over the pages must copy them again. `before`: the write is still
/// to come (a fault, a kernel write held open), so the bytes of armed
/// blocks are kept first.
fn open(g: &mut Guards, start: usize, end: usize, before: bool) -> bool {
    open_as(g, start, end, before, None)
}

/// [`open`]; `fault`: the instruction of a store that faulted there (the
/// bake probe tells a store from a write of the runtime by it).
fn open_as(g: &mut Guards, start: usize, end: usize, before: bool, fault: Option<usize>) -> bool {
    let blocks = open_here(g, start, end, before);
    if start < end && !g.aliased.is_empty() && intervals() {
        open_other_views(g, start / BLOCK, end.div_ceil(BLOCK), before);
    } else if start < end && !g.aliased.is_empty() {
        let aliased: Vec<usize> = g.aliased.range(start / BLOCK..end.div_ceil(BLOCK)).collect();
        for block in aliased {
            g.aliased.remove(block);
            for alias in crate::inplace::pages_of(block * BLOCK) {
                if alias / BLOCK != block && !open_here(g, alias, alias.saturating_add(BLOCK), before).is_empty() {
                    #[cfg(feature = "diagnostics")]
                    ALIASES[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                g.aliased.remove(alias / BLOCK);
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    let probed = {
        let taken = probe_take(start, end);
        for &block in &taken {
            if blocks.binary_search(&block).is_err() {
                make_writable(block);
            }
            changed(block, block + 1);
        }
        if !taken.is_empty() {
            let kind = match fault {
                Some(_) => crate::bake_probe::Writer::ProbeFault,
                None => crate::bake_probe::Writer::RuntimeIntoGuarded,
            };
            crate::bake_probe::note(kind, start, end - start, fault.unwrap_or(0) as u64);
        } else if let Some(pc) = fault
            && !blocks.is_empty()
        {
            crate::bake_probe::note(crate::bake_probe::Writer::GuardFault, start, end - start, pc as u64);
        }
        !taken.is_empty()
    };
    #[cfg(not(feature = "diagnostics"))]
    let probed = {
        let _ = fault;
        false
    };
    !blocks.is_empty() || probed
}

/// [`open`] for one range, without the other views of its pages: the
/// blocks it gave write access back to, in order.
fn open_here(g: &mut Guards, start: usize, end: usize, before: bool) -> Vec<usize> {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // Before anything is made writable: no other thread can write them.
    touched_range(g, first, last, before);
    // The guarded blocks come out of the sets a run at a time.
    let runs = g.protected.take_range(first, last);
    let mut blocks = Vec::new();
    for &(from, to) in &runs {
        for block in from..to {
            opened(block).fetch_add(1, Ordering::Relaxed);
        }
        g.clean.remove_range(from, to);
        g.exposed.remove_range(from, to);
        blocks.extend(from..to);
    }
    make_writable_runs(&blocks);
    if let (Some(&(from, _)), Some(&(_, to))) = (runs.first(), runs.last()) {
        changed(from, to);
    }
    blocks
}

/// [`open`]'s part for the other views of the pages of the aliased blocks
/// of `[first, last)`, with `VICTORY_WATCH_INTERVALS=1`: the views are looked
/// at once for the whole range, and the blocks they show are opened a run at
/// a time.
fn open_other_views(g: &mut Guards, first: usize, last: usize, before: bool) {
    let runs = g.aliased.take_range(first, last);
    if runs.is_empty() {
        return;
    }
    let blocks = crate::inplace::aliases_for_blocks(&runs);
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        let (from, to) = (blocks[i], blocks[k - 1] + 1);
        g.aliased.remove_range(from, to);
        // (The blocks of the range itself are open already.)
        let opened = open_here(g, from * BLOCK, to * BLOCK, before);
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add(opened.len() as u64, std::sync::atomic::Ordering::Relaxed);
        #[cfg(not(feature = "diagnostics"))]
        let _ = opened;
        i = k;
    }
}

// Blocks the bake probe made read-only, each with the bake whose sources
/// it guards ([`probe_guard`]).
#[cfg(feature = "diagnostics")]
static PROBED: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

/// Takes the probe's blocks of `[start, end)` off its list (their
/// protection is the caller's to give back).
#[cfg(feature = "diagnostics")]
fn probe_take(start: usize, end: usize) -> Vec<usize> {
    let mut probed = PROBED.lock().unwrap_or_else(|e| e.into_inner());
    if probed.is_empty() {
        return Vec::new();
    }
    let taken: Vec<usize> = probed.range(start / BLOCK..end.div_ceil(BLOCK)).map(|(&b, _)| b).collect();
    for b in &taken {
        probed.remove(b);
    }
    taken
}

/// The bake probe: makes the blocks of `ranges` that are read-write view
/// memory read-only, for bake `bake`, so that the first store to each
/// faults once and is noted ([`open_as`]); the runtime's own writes there
/// open them as they open the copies' guards. Blocks a kernel write is
/// under way into, and blocks the copies guard already (their faults are
/// noted too), are left alone. Returns the blocks made read-only.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_guard(ranges: &[(usize, usize)], bake: u64) -> usize {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    install();
    let mut g = guards();
    let mut probed = PROBED.lock().unwrap_or_else(|e| e.into_inner());
    let mut made = 0;
    for &(start, end) in ranges {
        for block in start / BLOCK..end.div_ceil(BLOCK) {
            if probed.contains_key(&block)
                || g.protected.contains(block)
                || g.writing_into(block)
            {
                continue;
            }
            // Copy-back pages left pending in the block (`crate::lazy`) go
            // in first: their protection is about to be changed.
            crate::lazy::changing(block * BLOCK, BLOCK);
            let mut old = 0;
            // SAFETY: title view memory; only its protection changes.
            if unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } == 0 {
                continue;
            }
            if old != PAGE_READWRITE {
                // Not plain read-write memory: left as it was.
                let mut back = 0;
                // SAFETY: as above, back to the protection it had.
                unsafe { VirtualProtect((block * BLOCK) as *const _, BLOCK, old, &mut back) };
                continue;
            }
            probed.insert(block, bake);
            made += 1;
        }
    }
    made
}

/// The bake probe watched bake `bake`'s sources long enough: the blocks it
/// still guards for it get write access back (unless the copies guard
/// them now).
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_release(bake: u64) {
    let g = guards();
    let mut probed = PROBED.lock().unwrap_or_else(|e| e.into_inner());
    let mine: Vec<usize> = probed.iter().filter(|&(_, &b)| b == bake).map(|(&block, _)| block).collect();
    for block in mine {
        probed.remove(&block);
        if !g.protected.contains(block) {
            make_writable(block);
        }
    }
}

/// Gives write access back to `block`, one we made read-only; nothing
/// changes where it is not mapped.
fn make_writable(block: usize) {
    make_writable_span(block, block + 1);
}

/// Gives write access back to blocks `[from, to)` in one call; false if
/// Windows refused (the blocks are not all of one view, or not mapped).
fn make_writable_span(from: usize, to: usize) -> bool {
    use windows_sys::Win32::System::Memory::PAGE_READWRITE;
    os_virtual_protect(from, to, PAGE_READWRITE)
}

/// [`make_writable`] for `blocks` (in order): a run of neighbours is one
/// call, block by block only where Windows refuses the run (it spans two
/// views; it never changes part of a range). A remapping or a write the
/// runtime announces opens hundreds of neighbouring blocks, each a call
/// into the kernel and a flush of the other cores' address caches.
/// `VICTORY_GUARD_RUNS=0` opens block by block, as before.
fn make_writable_runs(blocks: &[usize]) {
    static RUNS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let runs = *RUNS.get_or_init(|| std::env::var_os("VICTORY_GUARD_RUNS").is_none_or(|v| v != "0"));
    let mut i = 0;
    while i < blocks.len() {
        let mut k = i + 1;
        while runs && k < blocks.len() && blocks[k] == blocks[k - 1] + 1 {
            k += 1;
        }
        if k - i == 1 || !make_writable_span(blocks[i], blocks[k - 1] + 1) {
            for &block in &blocks[i..k] {
                make_writable(block);
            }
        }
        i = k;
    }
}

/// Our own write into title memory `[at, at + len)` that the handler does
/// not see: opens its guarded blocks, and the same pages at their other
/// views. For a write already done when it is told; a kernel write that
/// is still to come takes [`writing_held`] (the runtime's
/// `kernel_will_write`), as a guard taken before it ends would fail it.
#[cfg(test)]
pub(crate) fn writing(at: usize, len: usize) {
    open(&mut guards(), at, at.saturating_add(len), false);
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// A kernel write into title memory that is under way ([`writing_held`]).
#[must_use = "the write is held only while this lives"]
pub struct Writing {
    id: u64,
    /// Its hold on pending copy-back pages (`crate::lazy::hold`).
    lazy: u64,
}

/// `writing` for a write that runs on after the call, perhaps on another
/// thread: until what it returns is dropped, the blocks of `[at, at + len)`
/// are not guarded again, through a texture's other view either. The end of
/// the write takes the textures that show those pages as written.
pub fn writing_held(at: usize, len: usize) -> Writing {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    // The length may be the title's (`fread`'s size times count, saturated).
    let end = at.saturating_add(len);
    // Copy-back pages left pending there (`VICTORY_LAZY_BACK`) go into
    // title memory first: the kernel's write would fail on them, and a
    // write of ours would land before their bytes.
    let lazy = crate::lazy::hold(at, end);
    {
        let mut g = guards();
        // Held first: the opening below must not be linked again between.
        g.held.push((at / BLOCK, end.div_ceil(BLOCK), id));
        open(&mut g, at, end, true);
    }
    crate::descriptor::host::remapped(at, len);
    Writing { id, lazy }
}

/// How long blocks stay open for an asynchronous kernel write
/// ([`writing_async`]): `VICTORY_ASYNC_WRITE_MS` (2000; 0: only until the
/// call returns, as before).
fn async_pin() -> Option<std::time::Duration> {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let ms = *MS.get_or_init(|| {
        std::env::var("VICTORY_ASYNC_WRITE_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(2000)
    });
    (ms > 0).then(|| std::time::Duration::from_millis(ms))
}

/// [`writing_held`] for a kernel write that may land after the call that
/// asked for it returns (an overlapped read): the blocks of `[at, at +
/// len)` and of the other views of their pages stay open, and count as
/// written at every check, for a while ([`async_pin`]). Held only until
/// the call returned, a block guarded again meanwhile failed the read
/// when it landed.
pub fn writing_async(at: usize, len: usize) {
    let Some(pin) = async_pin() else {
        drop(writing_held(at, len));
        return;
    };
    if len == 0 {
        return;
    }
    let end = at.saturating_add(len);
    let until = std::time::Instant::now() + pin;
    crate::lazy::pin_write(at, end, pin.as_millis() as u64);
    {
        let mut g = guards();
        let (first, last) = (at / BLOCK, end.div_ceil(BLOCK));
        g.pins.push((first, last, until));
        let others: Vec<usize> = if view_guard() && g.aliased.range(first..last).next().is_some() {
            g.aliased
                .range(first..last)
                .flat_map(|block| crate::inplace::pages_of(block * BLOCK))
                .map(|alias| alias / BLOCK)
                .filter(|alias| !(first..last).contains(alias))
                .collect()
        } else {
            Vec::new()
        };
        open(&mut g, at, end, true);
        // The same pages at their other views: the write lands there too.
        for block in others {
            g.pins.push((block, block + 1, until));
            open(&mut g, block * BLOCK, (block + 1) * BLOCK, true);
        }
    }
    crate::descriptor::host::remapped(at, len);
}

impl Drop for Writing {
    fn drop(&mut self) {
        crate::lazy::unhold(self.lazy);
        let mut g = guards();
        g.held.retain(|&(_, _, id)| id != self.id);
        let Guards {
            held,
            deferred,
            clean,
            armed,
            ..
        } = &mut *g;
        deferred.retain(|&(guarded, alias)| {
            let still = held
                .iter()
                .any(|&(from, to, _)| (from..to).contains(&alias));
            if !still {
                // What the guarded block showed may predate the write.
                clean.remove(guarded);
                changed(guarded, guarded + 1);
                if let Some(state) = armed.get_mut(&guarded) {
                    *state = Armed::Lost;
                }
            }
            still
        });
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only. `1`: bits
/// 1 and 2. `slots`: bit 2 alone. `all`: everything.
/// (Bit 1 by default: in every run of victory-fork 10,000 to 50,000
/// guarded blocks of host copies lay under such writes and kept the bytes
/// from before. Bit 2 makes texture slots due and flooded the queue in an
/// earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped). Otherwise a read to a plain address has finished,
/// of which [`writing_held`] was told before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = guards();
        let guarded = g.protected.count_in(at / BLOCK, end.div_ceil(BLOCK)) as u64;
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            // Told when done: the bytes from before are gone.
            open(&mut g, at, end, false);
        } else {
            touched_range(&mut g, at / BLOCK, end.div_ceil(BLOCK), false);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The card wrote title memory `[at, at + len)` in place, through a view
/// of ours on its section (`crate::inplace`'s stretches): no guard saw it.
/// Its blocks, and the same pages at every other view, count as written,
/// so every host copy of them takes them again; textures there are told.
pub(crate) fn gpu_wrote(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    {
        let mut g = guards();
        open(&mut g, at, at.saturating_add(len), false);
    }
    crate::descriptor::host::page_written(at, len);
}

/// Title memory `[at, at + len)` is about to be written (`before`) or has
/// just been written through a view of our own beside the guards
/// (`crate::inplace::write_own_runs`, `VICTORY_COPY_BACK_BESIDE=1`): no guard
/// is opened, so no protection changes, and the title's first write to a
/// block still faults and is seen. What opening one would have told is told
/// here: the blocks, and the same pages at their other views, are no longer
/// clean (the next asking of the guards finds them written, takes them as
/// such and has nothing to guard again: they are still read-only), the count
/// of changes of their regions moves (a range found all clean is not all
/// clean now), and the armed ones keep their bytes first (`before`).
///
/// Told before the write and again after it, as upstream VIctory pull
/// request 3069 does for its trackers: a copy that took a block between the
/// two read the bytes from before the write.
pub(crate) fn wrote_beside(at: usize, len: usize, before: bool) {
    if len == 0 {
        return;
    }
    let mut g = guards();
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    touched_range(&mut g, first, last, before);
    g.clean.remove_range(first, last);
    changed(first, last);
    if g.aliased.is_empty() {
        return;
    }
    let aliased: Vec<usize> = g.aliased.range(first..last).collect();
    for block in aliased {
        for alias in crate::inplace::pages_of(block * BLOCK) {
            let alias = alias / BLOCK;
            if alias != block {
                touched_range(&mut g, alias, alias + 1, before);
                g.clean.remove(alias);
                changed(alias, alias + 1);
            }
        }
    }
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again — and are, the pages noted written, which also has the next check
/// guard the new view (`protect`).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    if ranges.is_empty() {
        return;
    }
    let mut g = guards();
    for &(at, n) in &ranges {
        if !open_here(&mut g, at, at.saturating_add(n), true).is_empty() {
            #[cfg(feature = "diagnostics")]
            ALIASES[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
// A missing range is global, including overflow and unknown extents.
type MappingRange = Option<(usize, usize)>;
fn mapping_range(at: usize, len: usize) -> MappingRange {
    if len == 0 { return None; }
    at.checked_add(len).map(|end| (at, end))
}
fn mapping_overlaps(a: MappingRange, b: MappingRange) -> bool {
    match (a, b) {
        (Some((a, b)), Some((c, d))) => a < d && c < b,
        _ => true,
    }
}
#[derive(Default)]
struct MappingState {
    next: u64,
    readers: Vec<(u64, MappingRange)>,
    // Pending and active writers share one ordered queue. New readers wait
    // behind an overlapping queued writer to prevent writer starvation.
    writers: Vec<(u64, MappingRange, bool)>,
}
static MAPPING: std::sync::Mutex<MappingState> = std::sync::Mutex::new(MappingState {
    next: 0, readers: Vec::new(), writers: Vec::new(),
});
static MAPPING_MOVED: std::sync::Condvar = std::sync::Condvar::new();
fn mapping_state() -> std::sync::MutexGuard<'static, MappingState> {
    MAPPING.lock().unwrap_or_else(|e| e.into_inner())
}
fn mapping_id(state: &mut MappingState) -> u64 {
    let id = state.next;
    state.next = id.checked_add(1).expect("mapping guard identifiers exhausted");
    id
}

/// Guard for a mapping change. Dropping it wakes overlapping waiters.
pub struct Remapping(u64, std::time::Instant);
impl Drop for Remapping {
    fn drop(&mut self) {
        let mut state = mapping_state();
        state.writers.retain(|writer| writer.0 != self.0);
        MAPPING_MOVED.notify_all();
        // From asking for the lock until it is let go (the frame log).
        crate::framelog::add(crate::framelog::T::RemapUs, self.1.elapsed().as_micros() as u64);
    }
}
fn mapping_write(range: MappingRange) -> Remapping {
    let asked = std::time::Instant::now();
    let mut state = mapping_state();
    let id = mapping_id(&mut state);
    state.writers.push((id, range, false));
    loop {
        let busy_readers = state.readers.iter().any(|&(_, other)| mapping_overlaps(range, other));
        let busy_writers = state.writers.iter().any(|&(other_id, other, active)| {
            other_id != id && (active || other_id < id) && mapping_overlaps(range, other)
        });
        if !busy_readers && !busy_writers { break; }
        state = MAPPING_MOVED.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    state.writers.iter_mut().find(|writer| writer.0 == id).unwrap().2 = true;
    crate::framelog::add(crate::framelog::T::Remaps, 1);
    crate::framelog::add(crate::framelog::T::RemapWaitUs, asked.elapsed().as_micros() as u64);
    Remapping(id, asked)
}
/// Excludes all in-place readers during a mapping change of unknown extent.
pub fn title_memory_remapping() -> Remapping { mapping_write(None) }
/// Excludes readers overlapping the full range affected by a mapping change.
pub fn title_memory_remapping_range(at: usize, len: usize) -> Remapping {
    mapping_write(mapping_range(at, len))
}

/// Guard for an in-place title-memory read.
pub struct Reading(u64);
impl Drop for Reading {
    fn drop(&mut self) {
        let mut state = mapping_state();
        state.readers.retain(|reader| reader.0 != self.0);
        if !state.writers.is_empty() {
            MAPPING_MOVED.notify_all();
        }
    }
}
fn mapping_read(range: MappingRange, wait: bool) -> Option<Reading> {
    let mut state = if wait {
        mapping_state()
    } else {
        match MAPPING.try_lock() {
            Ok(state) => state,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        }
    };
    while state.writers.iter().any(|&(_, other, _)| mapping_overlaps(range, other)) {
        if !wait { return None; }
        state = MAPPING_MOVED.wait(state).unwrap_or_else(|e| e.into_inner());
    }
    let id = mapping_id(&mut state);
    state.readers.push((id, range));
    Some(Reading(id))
}
/// Global read, for callers whose read extent is not known. Do not acquire
/// a second read or map title memory while a read guard is held.
pub fn title_memory_reading() -> Reading { mapping_read(None, true).unwrap() }
/// Nonblocking global read.
pub fn title_memory_reading_now() -> Option<Reading> { mapping_read(None, false) }
/// Read only the given range; overflow falls back to global exclusion.
pub fn title_memory_reading_range(at: usize, len: usize) -> Reading {
    mapping_read(mapping_range(at, len), true).unwrap()
}
/// Nonblocking version of the range read.
pub fn title_memory_reading_range_now(at: usize, len: usize) -> Option<Reading> {
    mapping_read(mapping_range(at, len), false)
}
#[cfg(test)]
fn mapping_writer_pending_for_test(at: usize, len: usize) -> bool {
    let range = mapping_range(at, len);
    mapping_state().writers.iter().any(|&(_, other, active)| !active && mapping_overlaps(range, other))
}
/// The runtime mapped or unmapped title memory `[at, at + len)`: what it
/// shows is new and read-write, so it is no longer guarded (nor known
/// unmapped).
pub fn title_memory_remapped(at: usize, len: usize) {
    // Copy-back pages left pending there show something else now: let go.
    crate::lazy::gone(at, len, false);
    // The bake probe: the mapping is new (read-write); its blocks are no
    // longer guarded by the probe.
    #[cfg(feature = "diagnostics")]
    {
        crate::bake_probe::note(crate::bake_probe::Writer::Remap, at, len, 0);
        probe_take(at, at.saturating_add(len));
    }
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // Textures already uploaded from there must be uploaded again, or the
    // next list that samples them reads their old contents.
    crate::texture::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let mut g = guards();
    g.holes.clear();
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    // What it showed is gone: armed blocks there are unknown.
    touched_range(&mut g, range.start, range.end, false);
    // A view mapped there now is another: no write pending into the old
    // one keeps it open.
    g.pins.retain(|&(from, to, _)| to <= range.start || from >= range.end);
    g.exposed.remove_range(range.start, range.end);
    for (from, to) in g.absent.take_range(range.start, range.end) {
        g.clean.remove_range(from, to);
    }
    g.placeholder_absent.remove_range(range.start, range.end);
    // A copy on another thread may have guarded a new view between its
    // mapping and this call: given write access back, or the title's next
    // write there would fault with nothing here to open (where nothing is
    // mapped any more the call changes nothing).
    let runs = g.protected.take_range(range.start, range.end);
    let mut blocks = Vec::new();
    for &(from, to) in &runs {
        for block in from..to {
            opened(block).fetch_add(1, Ordering::Relaxed);
        }
        g.clean.remove_range(from, to);
        blocks.extend(from..to);
    }
    make_writable_runs(&blocks);
    // Only guarded blocks were clean: a range noted all clean is all
    // guarded, so a remapping elsewhere changes nothing it holds.
    if let (Some(&(from, _)), Some(&(_, to))) = (runs.first(), runs.last()) {
        changed(from, to);
    }
    g.aliased.remove_range(range.start, range.end);
    if view_known() {
        // The runtime calls this for two things only (`xmem`: `map` and
        // `unmap`): a range it has just mapped a section's pages into,
        // and a view it is about to make a placeholder again. Either way
        // what stands there is view memory or a hole in it, which is what
        // `is_view` would answer for a range that begins there; and the
        // write watch's asking can only fail there. The title remaps some
        // 83 times a frame, and each time the blocks were forgotten, so
        // that the next asking about each range went to the kernel twice
        // (run 235: 266 to 565 failed askings a frame with the blocks
        // remembered from their guards alone, no fewer than without).
        g.viewed.extend(at / BLOCK..at.saturating_add(len).div_ceil(BLOCK));
        return;
    }
    // What the range shows is new: no longer known to be a view.
    g.viewed.remove_range(range.start, range.end);
}

/// Handles a write access violation at `at` if the block belongs to our guards
/// or became writable concurrently.
///
/// Every title thread's write to a guarded block comes through here and
/// takes the guards' lock: the frame line says how long that took
/// (`faults:` in `crate::framelog`).
pub(crate) fn handle_write_fault(at: usize, instruction: usize) -> bool {
    use crate::framelog::{T, add};
    let entered = std::time::Instant::now();
    let mut waited = std::time::Duration::ZERO;
    let mut g = guards();
    waited += entered.elapsed();
    if save_unlocked() {
        g = keep_before_unlocked(g, at / BLOCK, &mut waited);
    }
    let handled = write_fault_locked(&mut g, at, instruction);
    drop(g);
    if handled {
        // Who wrote a block of the title's descriptor heap last (`crate::port_descriptors`).
        crate::port_descriptors::faulted(at, instruction);
    }
    add(T::GuardFaultUs, entered.elapsed().as_micros() as u64);
    add(T::GuardWaitUs, waited.as_micros() as u64);
    handled
}

/// [`handle_write_fault`] with the guards' lock held.
fn write_fault_locked(g: &mut Guards, at: usize, instruction: usize) -> bool {
    let end = if streaming::on() {
        let block = at / BLOCK;
        let mut contiguous = 0;
        for next in g.protected.range(block..block.saturating_add(streaming::MOST)) {
            if next != block + contiguous || g.armed.contains_key(&next) {
                break;
            }
            if !g.armed.is_empty()
                && crate::inplace::pages_of(next.saturating_mul(BLOCK))
                    .iter()
                    .any(|at| g.armed.contains_key(&(at / BLOCK)))
            {
                break;
            }
            contiguous += 1;
        }
        streaming::end(at, instruction, contiguous)
    } else {
        at.saturating_add(1)
    };
    if open_as(g, at, end, true, Some(instruction)) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::GuardFaults, 1);
        crate::framelog::add(crate::framelog::T::GuardFaults, 1);
        return true;
    }
    if writable(at) {
        return true;
    }
    // Read-only, in a view of the title's pages we were told of, and no
    // guard of ours: only we make those views read-only (a protection
    // left behind by a race between a mapping and its notice), so the
    // block is given back rather than the title stopped.
    if unknown_open() && !matches!(crate::inplace::cover(at, 1), crate::inplace::Cover::None) && read_only(at) {
        let block = at / BLOCK;
        if make_writable_span(block, block + 1) {
            g.clean.remove(block);
            changed(block, block + 1);
            touched(g, block, false);
            static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(at = format_args!("{at:#x}"), "a read-only view block no guard knew of was opened on a write to it");
            }
            return true;
        }
    }
    false
}

/// Whether the fault handler reads the bytes an armed block keeps with the
/// guards' lock released ([`keep_before_unlocked`]);
/// `VICTORY_GUARD_SAVE_UNLOCKED=0` reads them under it, as before.
fn save_unlocked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_SAVE_UNLOCKED").is_none_or(|v| v != "0"))
}

#[cfg(test)]
thread_local! {
    /// What a test does on this thread once the bytes are read and the
    /// lock is still released ([`keep_before_unlocked`]).
    static WHILE_UNLOCKED: std::cell::Cell<Option<Box<dyn FnOnce()>>> = const { std::cell::Cell::new(None) };
}

/// The first write to an armed block that stays guarded saves its bytes
/// from before ([`touched`]), and that 64 KiB read was made under the
/// guards' lock: every other title thread's fault, every asking and every
/// kernel write queued behind it. Here the bytes are read with the lock
/// released, the lock taken again, and they are kept only if the block
/// stayed guarded meanwhile, nothing opened it ([`OPENED`]), and it is still
/// armed and untouched: a guarded block's bytes can change only once it is
/// opened, and opening is under the lock. Otherwise nothing is kept and the
/// bytes are read under the lock by [`touched`] as before. The bytes go only
/// to the faulting block's own save, never to another view's. No protection
/// call leaves the lock. `waited` adds the time spent waiting to take it
/// again. After upstream VIctory #3035.
fn keep_before_unlocked(
    mut g: std::sync::MutexGuard<'static, Guards>,
    block: usize,
    waited: &mut std::time::Duration,
) -> std::sync::MutexGuard<'static, Guards> {
    use crate::framelog::{T, add};
    use std::sync::atomic::Ordering::Relaxed;
    if !matches!(g.armed.get(&block), Some(Armed::Untouched)) || !g.protected.contains(block) {
        return g;
    }
    // Room made before the submission: the handler allocates nothing.
    let Some(mut bytes) = g.spare.pop() else {
        return g;
    };
    let seen = opened(block).load(Relaxed);
    drop(g);
    // Through the kernel: this runs in the fault handler.
    let read = crate::host::read_into_kernel((block * BLOCK) as *const u8, &mut bytes);
    #[cfg(test)]
    if let Some(change) = WHILE_UNLOCKED.take() {
        change();
    }
    let retaking = std::time::Instant::now();
    let mut g = guards();
    *waited += retaking.elapsed();
    if read
        && g.protected.contains(block)
        && opened(block).load(Relaxed) == seen
        && matches!(g.armed.get(&block), Some(Armed::Untouched))
    {
        g.armed.insert(block, Armed::Saved(bytes));
        add(T::GuardSaves, 1);
    } else {
        if g.spare.len() < SPARE {
            g.spare.push(bytes);
        }
        add(T::GuardSavesAgain, 1);
    }
    g
}

/// Whether a write fault in a read-only view block that no guard knows of
/// opens the block (`VICTORY_GUARD_UNKNOWN=0`: no, the fault goes on to the
/// crash handler, as before). After another fork's `1c7231d`.
fn unknown_open() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_UNKNOWN").is_none_or(|v| v != "0"))
}

/// Whether `at` is committed and read-only now.
fn read_only(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READONLY
}

/// [`install`], for `crate::lazy` before it protects its first page.
pub(crate) fn install_handler() {
    install();
}

/// Registers the handler that takes writes to guarded blocks (and every
/// access to a pending copy-back page, `crate::lazy`), once, ahead of the
/// crash reporter's.
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const WRITE: usize = 1;
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS || r.NumberParameters < 2 {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // A read or a write of a copy-back page left pending
        // (`crate::lazy`): its bytes go in, and the access goes on.
        if crate::lazy::fault(r.ExceptionInformation[1], r.ExceptionInformation[0] == WRITE) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionInformation[0] != WRITE {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // Held across both checks: another thread may have opened the block
        // since this one faulted, and a copy may have guarded it again since
        // (then it is ours again, not read-only for some other reason).
        if handle_write_fault(at, r.ExceptionAddress as usize) {
            EXCEPTION_CONTINUE_EXECUTION
        } else {
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    /// The set of runs answers as a set of block numbers would, and keeps
    /// its runs disjoint and apart (a run never touches the next).
    #[test]
    fn blocks_answer_as_a_set_of_blocks() {
        use std::collections::BTreeSet;
        let mut blocks = BlockSet::new();
        let mut set = BTreeSet::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        for _ in 0..4000 {
            let (a, len) = (next(700), next(150));
            match next(7) {
                0 => {
                    blocks.extend(a..a + len);
                    set.extend(a..a + len);
                }
                1 => {
                    blocks.insert(a);
                    set.insert(a);
                }
                2 => {
                    blocks.remove_range(a, a + len);
                    for b in a..a + len {
                        set.remove(&b);
                    }
                }
                3 => {
                    let taken = blocks.take_range(a, a + len);
                    let want: Vec<usize> = set.range(a..a + len).copied().collect();
                    let got: Vec<usize> = taken.iter().flat_map(|&(from, to)| from..to).collect();
                    assert_eq!(got, want, "take_range({a}, {})", a + len);
                    assert!(taken.windows(2).all(|w| w[0].1 < w[1].0), "taken runs apart");
                    for b in want {
                        set.remove(&b);
                    }
                }
                4 => {
                    assert_eq!(blocks.remove(a), set.remove(&a));
                }
                _ => {
                    blocks.remove(a);
                    set.remove(&a);
                }
            }
            // Disjoint, ordered and apart: touching runs are one.
            let runs: Vec<(usize, usize)> = blocks.runs(0, usize::MAX).collect();
            assert!(runs.iter().all(|&(from, to)| from < to));
            assert!(runs.windows(2).all(|w| w[0].1 < w[1].0), "runs apart: {runs:?}");
            let (from, to) = (next(800), next(800));
            let range = from.min(to)..from.max(to);
            assert_eq!(blocks.holds(range.clone()), set.range(range.clone()).count() == range.len());
            assert_eq!(blocks.range(range.clone()).collect::<Vec<_>>(), set.range(range.clone()).copied().collect::<Vec<_>>());
            assert_eq!(blocks.count_in(range.start, range.end), set.range(range.clone()).count());
            assert_eq!(blocks.any_in(range.start, range.end), set.range(range.clone()).next().is_some());
            assert_eq!(blocks.contains(a), set.contains(&a));
            assert_eq!(blocks.next_from(a), set.range(a..).next().copied());
            let run_end = blocks.run_end_at(a);
            assert_eq!(run_end.is_some(), set.contains(&a));
            if let Some(end) = run_end {
                assert!((a..end).all(|b| set.contains(&b)) && !set.contains(&end));
            }
            assert_eq!(blocks.is_empty(), set.is_empty());
        }
        assert!(blocks.holds(5..5));
        assert_eq!(blocks.range(9..9).count(), 0);
        // No overflow at the end of the numbers.
        let mut high = BlockSet::new();
        high.insert(usize::MAX);
        high.insert_range(usize::MAX - 3, usize::MAX);
        assert!(high.contains(usize::MAX - 3) && high.contains(usize::MAX - 1));
        assert_eq!(high.take_range(usize::MAX - 2, usize::MAX), [(usize::MAX - 2, usize::MAX)]);
    }

    /// Smaller regions say "unchanged" for a range away from a change that
    /// the same 64 MiB region would have held.
    #[test]
    fn a_change_moves_only_the_regions_it_is_in() {
        let shift = region_shift();
        let region = 1usize << shift;
        // Far from anything else the tests touch.
        let base = 0x7a_0000_0000usize;
        let near = guard_changes(base, base + region);
        let far = guard_changes(base + 2 * region, base + 3 * region);
        changed(base / BLOCK, base / BLOCK + 1);
        assert!(guard_changes(base, base + region) > near);
        if shift < 26 {
            assert_eq!(guard_changes(base + 2 * region, base + 3 * region), far);
        }
    }
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        let _one = crate::address_space();
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let (_, before) = writes(start, end, false).expect("watched");
        assert!(before.is_empty());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        assert_eq!(after, [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(again, [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        let _one = crate::address_space();
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
        title_memory_remapped(view, 2 * BLOCK);
    }

    /// A view guarded on another thread before the runtime tells of its
    /// mapping is read-write once told: the title's next write there finds
    /// nothing guarded to open.
    #[test]
    fn a_view_guarded_before_it_is_told_of_is_writable_after() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_BASIC_INFORMATION,
            MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
            VirtualQuery,
        };
        // SAFETY: a pagefile section of one block, mapped read-write.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                BLOCK as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize;
            (section, view)
        };
        assert_ne!(view, 0);
        let protection = || {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery(view as *const _, &mut info, size_of_val(&info)) };
            assert_ne!(n, 0);
            info.Protect
        };
        assert!(guard(view, view + BLOCK).is_some());
        assert_eq!(protection(), PAGE_READONLY);
        title_memory_remapped(view, BLOCK);
        assert_eq!(protection(), PAGE_READWRITE);
        // SAFETY: our view, read-write again.
        unsafe { (view as *mut u8).write_volatile(1) };
        // SAFETY: our view and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(view, BLOCK);
    }

    /// Armed blocks (write marks) tell the copy-back what they held before:
    /// untouched, the bytes from before the title's first write (kept by
    /// the guard's fault, before the write lands), or unknown after a write
    /// told when it is done. A range not all clean is not armed.
    #[test]
    fn armed_blocks_keep_their_bytes_from_before_the_first_write() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of three blocks, mapped read-write.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK).Value as usize;
            (section, view)
        };
        assert_ne!(view, 0);
        // SAFETY: (writes below) bytes of our view.
        unsafe {
            for k in 0..3 {
                ((view + k * BLOCK + 7) as *mut u8).write_volatile(0x40 + k as u8);
            }
        }
        assert!(guard(view, view + 3 * BLOCK).is_some(), "guarded, clean");
        assert!(arm(view, view + 3 * BLOCK));
        // The title writes block 1 (a fault), and the runtime tells of a
        // write into block 2 once it is done.
        // SAFETY: our view; the handler opens the block.
        unsafe { ((view + BLOCK + 7) as *mut u8).write_volatile(0x99) };
        writing(view + 2 * BLOCK + 7, 1);
        assert!(matches!(armed_take(view), Some(Armed::Untouched)));
        match armed_take(view + BLOCK) {
            Some(Armed::Saved(bytes)) => assert_eq!(bytes[7], 0x41, "the byte from before"),
            _ => panic!("block 1 kept"),
        }
        assert!(matches!(armed_take(view + 2 * BLOCK), Some(Armed::Lost)));
        assert!(armed_take(view).is_none(), "taken once");
        assert!(!arm(view, view + 3 * BLOCK), "blocks 1 and 2 are not clean");
        disarm();
        // SAFETY: our view and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: view as *mut _,
            });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(view, 3 * BLOCK);
    }

    /// An asynchronous kernel write's blocks stay open while it may land:
    /// a check meanwhile reports them written and does not guard them
    /// again, so a kernel write into them still succeeds.
    /// An asynchronous kernel write's blocks stay open while it may land:
    /// a check meanwhile reports them written and does not guard them
    /// again, so a kernel write into them still succeeds.
    #[test]
    fn blocks_of_an_asynchronous_write_stay_open() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, UnmapViewOfFile,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a pagefile section of one block, mapped read-write.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            (section, MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize)
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + BLOCK).is_some(), "guarded");
        writing_async(view + 100, 13);
        let pages: Vec<usize> = (view / PAGE..view / PAGE + 1).collect();
        assert_eq!(guard(view, view + BLOCK), Some(pages), "reported written, left open");
        let bytes = *b"from the disk";
        let mut done = 0;
        // SAFETY: 13 bytes of our view; the kernel checks the destination.
        let wrote = unsafe {
            WriteProcessMemory(GetCurrentProcess(), (view + 100) as _, bytes.as_ptr().cast(), 13, &mut done) != 0
        };
        assert!(wrote, "the kernel's late write lands");
        // SAFETY: our view and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(view, BLOCK);
    }

    /// A read-only block of a view the runtime told of, which no guard
    /// knows, is opened by a write to it instead of the write faulting on.
    #[test]
    fn a_read_only_view_block_no_guard_knows_opens_on_a_write() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READONLY,
            UnmapViewOfFile, VirtualProtect,
        };
        if !unknown_open() {
            return;
        }
        install();
        // SAFETY: a pagefile section of one block, mapped read-write, then
        // made read-only behind the guards' back.
        let (section, view) = unsafe {
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK).Value as usize;
            let mut old = 0;
            assert_ne!(VirtualProtect(view as *const _, BLOCK, PAGE_READONLY, &mut old), 0);
            (section, view)
        };
        assert_ne!(view, 0);
        crate::inplace::title_memory_view(view, BLOCK, section as usize, 0);
        // SAFETY: our view; the handler opens it.
        unsafe { ((view + 8) as *mut u8).write_volatile(7) };
        // SAFETY: our view.
        assert_eq!(unsafe { ((view + 8) as *const u8).read_volatile() }, 7);
        title_memory_remapped(view, BLOCK);
        // SAFETY: our view and section.
        unsafe {
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        let _one = crate::address_space();
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_remapped(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Guarded neighbours are opened in one call when they are one view,
    /// and block by block when they are neighbouring views (which Windows
    /// does not change in one call): every block is writable after, and
    /// counts as written.
    #[test]
    fn neighbouring_guarded_blocks_are_opened_in_views_and_across_them() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, UnmapViewOfFile2,
            VirtualAlloc2, VirtualQuery,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let writable = |at: usize| {
            // SAFETY: plain data filled in by the query.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
            n != 0 && info.Protect == PAGE_READWRITE
        };
        let pages = |at: usize, blocks: usize| -> Vec<usize> { (at / PAGE..(at + blocks * BLOCK) / PAGE).collect() };
        // SAFETY: a pagefile section of three blocks.
        let section = unsafe {
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (3 * BLOCK) as u32, std::ptr::null())
        };
        assert!(!section.is_null());
        // One view of the three blocks.
        // SAFETY: our section, read-write.
        let one = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 3 * BLOCK) }.Value as usize;
        assert_ne!(one, 0);
        assert_eq!(guard(one, one + 3 * BLOCK), Some(pages(one, 3)));
        assert!((0..3).all(|b| !writable(one + b * BLOCK)));
        writing(one, 3 * BLOCK);
        assert!((0..3).all(|b| writable(one + b * BLOCK)), "one view");
        assert_eq!(guard(one, one + 3 * BLOCK), Some(pages(one, 3)));
        // Three neighbouring views of a block each, in a placeholder.
        // SAFETY: a fresh placeholder of three blocks.
        let p = unsafe {
            VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(p, 0);
        let views: Vec<MEMORY_MAPPED_VIEW_ADDRESS> = (0..3)
            .map(|block| {
                // SAFETY: splits the placeholder at the block and maps the
                // section's block there.
                let view = unsafe {
                    if block < 2 {
                        VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                    }
                    MapViewOfFile3(
                        section,
                        GetCurrentProcess(),
                        (p + block * BLOCK) as *const _,
                        (block * BLOCK) as u64,
                        BLOCK,
                        MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                };
                assert_eq!(view.Value as usize, p + block * BLOCK);
                view
            })
            .collect();
        title_memory_remapped(p, 3 * BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(p, 3)));
        assert!((0..3).all(|b| !writable(p + b * BLOCK)));
        writing(p, 3 * BLOCK);
        assert!((0..3).all(|b| writable(p + b * BLOCK)), "neighbouring views");
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(p, 3)));
        // A remapping opens them too.
        title_memory_remapped(p, 3 * BLOCK);
        assert!((0..3).all(|b| writable(p + b * BLOCK)), "remapped");
        // SAFETY: our views, placeholder and section.
        unsafe {
            for view in views {
                UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
            }
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ });
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(one, 3 * BLOCK);
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        let _one = crate::address_space();
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
        title_memory_remapped(p, 3 * BLOCK);
    }

    /// Two views of one pagefile section of two blocks, told to the census
    /// as the runtime tells its own; unmapped when dropped.
    struct Shown {
        section: windows_sys::Win32::Foundation::HANDLE,
        views: Vec<usize>,
    }

    impl Shown {
        fn new() -> Shown {
            use windows_sys::Win32::System::Memory::CreateFileMappingW;
            // SAFETY: a new pagefile section of two blocks.
            let section = unsafe {
                CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    (2 * BLOCK) as u32,
                    std::ptr::null(),
                )
            };
            assert!(!section.is_null());
            Shown {
                section,
                views: Vec::new(),
            }
        }

        /// Maps the whole section, as the runtime tells (`told`) or as a
        /// view of its own (not told).
        fn map(&mut self, told: bool) -> usize {
            use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
            // SAFETY: our section, read-write.
            let at = unsafe { MapViewOfFile(self.section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK) }.Value
                as usize;
            assert_ne!(at, 0);
            if told {
                title_memory_remapped(at, 2 * BLOCK);
                crate::inplace::title_memory_view(at, 2 * BLOCK, self.section as usize, 0);
            }
            self.views.push(at);
            at
        }
    }

    impl Drop for Shown {
        fn drop(&mut self) {
            use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
            for &at in &self.views {
                title_memory_remapped(at, 2 * BLOCK);
                // SAFETY: our view.
                unsafe {
                    UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                        Value: at as *mut _,
                    })
                };
            }
            // SAFETY: our handle.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(self.section) };
        }
    }

    /// A guarded texture whose pages the title fills through another view
    /// (its pool, mapped into the tiled heap as well) is seen written, each
    /// time; so is one the other view of which is mapped after the guard.
    #[test]
    fn writes_through_another_view_of_the_pages_are_seen() {
        let mut shown = Shown::new();
        let (texture, pool) = (shown.map(true), shown.map(true));
        let pages = |at: usize, block: usize| -> Vec<usize> {
            ((at + block * BLOCK) / PAGE..(at + (block + 1) * BLOCK) / PAGE).collect()
        };
        let all: Vec<usize> = (0..2).flat_map(|b| pages(texture, b)).collect();
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(all));
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(Vec::new()));
        for round in 0..2 {
            // SAFETY: inside the pool view's second block.
            unsafe { ((pool + BLOCK + 8) as *mut u8).write_volatile(round) };
            assert_eq!(
                guard(texture, texture + 2 * BLOCK),
                Some(pages(texture, 1)),
                "round {round}"
            );
            assert_eq!(guard(texture, texture + 2 * BLOCK), Some(Vec::new()));
        }
        // SAFETY: the byte just written, read through the texture's view.
        let byte = unsafe { ((texture + BLOCK + 8) as *const u8).read_volatile() };
        assert_eq!(byte, 1);
        // A view mapped after the texture was guarded: writable from then
        // on, so the texture's pages count as written at once.
        let late = shown.map(true);
        // SAFETY: inside the late view's first block.
        unsafe { ((late + 8) as *mut u8).write_volatile(7) };
        let all: Vec<usize> = (0..2).flat_map(|b| pages(texture, b)).collect();
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(all));
        // And guarded through it from then on.
        // SAFETY: inside the late view's second block.
        unsafe { ((late + BLOCK + 8) as *mut u8).write_volatile(8) };
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(pages(texture, 1)));
        // The kernel writes into the pool once the runtime opened it.
        writing(pool, 1);
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(pages(texture, 0)));
    }

    /// A range of view memory asked of the guards alone is said all clean
    /// once guarded, and the count of changes of its regions moves with
    /// every way a clean block stops being clean: a write of the title's,
    /// one the runtime tells of, one under way, and a remapping. (Only
    /// growth is checked: other tests may change the same regions.)
    #[test]
    fn guard_changes_move_whenever_a_clean_block_is_written() {
        let mut shown = Shown::new();
        let at = shown.map(false);
        let range = (at, at + 2 * BLOCK);
        let all: Vec<usize> = (at / PAGE..(at + 2 * BLOCK) / PAGE).collect();
        let (_, written, settled) = writes_guarded(range.0, range.1).expect("a view");
        assert_eq!(written.into_iter().map(|(page, _)| page).collect::<Vec<_>>(), all);
        assert!(settled, "all guarded");
        let (_, _, settled) = writes_guarded(range.0, range.1).expect("a view");
        assert!(settled);
        let count = || guard_changes(range.0, range.1);
        // The title writes.
        let before = count();
        // SAFETY: inside the view's second block.
        unsafe { ((at + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert!(count() > before, "a write of the title's");
        assert!(writes_guarded(range.0, range.1).expect("a view").2);
        // The runtime tells of a write.
        let before = count();
        writing(at + 8, 1);
        assert!(count() > before, "a write told");
        assert!(writes_guarded(range.0, range.1).expect("a view").2);
        // A write under way: not clean while it lasts, changed when done.
        let before = count();
        let held = writing_held(at + 8, 1);
        assert!(count() > before, "a write under way");
        let (_, _, settled) = writes_guarded(range.0, range.1).expect("a view");
        assert!(!settled, "a block held open is not clean");
        drop(held);
        assert!(writes_guarded(range.0, range.1).expect("a view").2);
        // A remapping.
        let before = count();
        title_memory_remapped(at, 2 * BLOCK);
        assert!(count() > before, "a remapping");
        // Memory that is no view is not answered for.
        let local = [0u8; 16];
        let mine = local.as_ptr() as usize;
        assert!(writes_guarded(mine, mine + local.len()).is_none());
        // The journal forgets the view's pages before the address is given
        // back: a test that is handed it next starts from nothing written.
        let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        let pages: Vec<usize> = j.written.range(at / PAGE..(at + 2 * BLOCK) / PAGE).map(|(&p, _)| p).collect();
        for page in pages {
            j.written.remove(&page);
        }
    }

    /// A write made beside the guards leaves the block read-only, and the
    /// next asking finds it written (and the count of changes has moved).
    #[test]
    fn a_write_beside_the_guards_counts_as_written_and_opens_nothing() {
        let mut shown = Shown::new();
        let at = shown.map(false);
        let range = (at, at + 2 * BLOCK);
        let (_, first, settled) = writes_guarded(range.0, range.1).expect("a view");
        assert!(settled, "all guarded");
        let asked = |list: &[(usize, u64)], block: usize| {
            list.iter().find(|(page, _)| *page == (at + block * BLOCK) / PAGE).map(|&(_, asking)| asking).expect("a page of the range")
        };
        let count = || guard_changes(range.0, range.1);
        let before = count();
        wrote_beside(at + BLOCK + 8, 16, true);
        assert!(count() > before, "a write beside the guards moves the count");
        let (now, written, settled) = writes_guarded(range.0, range.1).expect("a view");
        assert_eq!(asked(&written, 0), asked(&first, 0), "the first block is as it was");
        assert!(asked(&written, 1) > asked(&first, 1) && now >= asked(&written, 1), "the second block was written since");
        assert!(settled, "still guarded, and clean again once taken");
        assert!(!writable(at + BLOCK), "the block was not opened");
        // The journal forgets the view's pages before the address is given
        // back.
        let mut j = JOURNAL.lock().unwrap_or_else(|e| e.into_inner());
        let pages: Vec<usize> = j.written.range(at / PAGE..(at + 2 * BLOCK) / PAGE).map(|(&p, _)| p).collect();
        for page in pages {
            j.written.remove(&page);
        }
    }

    /// A kernel write into pages another view guards must not fail because
    /// the next look at the texture guards the pages again: they are linked
    /// when the write is done, and the texture counts as written then.
    #[test]
    fn a_write_under_way_is_not_guarded_again_through_another_view() {
        use std::io::{Read, Seek, Write};
        let pages_of = |at: usize, block: usize| -> Vec<usize> {
            ((at + block * BLOCK) / PAGE..(at + (block + 1) * BLOCK) / PAGE).collect()
        };
        let mut shown = Shown::new();
        let (texture, pool) = (shown.map(true), shown.map(true));
        let pages = |block: usize| -> Vec<usize> {
            ((texture + block * BLOCK) / PAGE..(texture + (block + 1) * BLOCK) / PAGE).collect()
        };
        assert!(guard(texture, texture + 2 * BLOCK).is_some_and(|w| !w.is_empty()));
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let held = writing_held(pool + 100, 13);
        // The texture is looked at while the kernel's write is under way.
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(pages(0)));
        // SAFETY: 13 bytes of the pool view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((pool + 100) as *mut u8, 13) };
        assert!(
            file.read(into).is_ok_and(|n| n == 13),
            "the pool stays open"
        );
        drop(held);
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(pages(0)));
        // The written view itself is not guarded again while the write is
        // under way, and is guarded by the first copy after it.
        let held = writing_held(pool + 100, 13);
        assert_eq!(guard(pool, pool + BLOCK), Some(pages_of(pool, 0)));
        assert_eq!(guard(pool, pool + BLOCK), Some(pages_of(pool, 0)));
        // SAFETY: 13 bytes of the pool view, nothing else refers to them.
        unsafe { std::ptr::write_bytes((pool + 100) as *mut u8, 9, 13) };
        drop(held);
        assert_eq!(guard(pool, pool + BLOCK), Some(pages_of(pool, 0)));
        assert_eq!(guard(pool, pool + BLOCK), Some(Vec::new()));
        // Linked again: a store through the pool is seen.
        // SAFETY: inside the pool view's first block.
        unsafe { ((pool + 8) as *mut u8).write_volatile(3) };
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(pages(0)));
    }

    /// The runtime's writes into physical pages through a view of its own
    /// (DirectStorage's page destinations) are seen where the title's views
    /// show them, once told at those addresses (xmem's `pages_written`).
    #[test]
    fn physical_pages_written_by_the_runtime_are_seen() {
        let mut shown = Shown::new();
        let texture = shown.map(true);
        let own = shown.map(false);
        assert!(guard(texture, texture + 2 * BLOCK).is_some_and(|w| !w.is_empty()));
        assert_eq!(guard(texture, texture + 2 * BLOCK), Some(Vec::new()));
        // SAFETY: inside our own view's second block.
        unsafe { ((own + BLOCK + 100) as *mut u8).write_volatile(5) };
        assert_eq!(
            guard(texture, texture + 2 * BLOCK),
            Some(Vec::new()),
            "unseen until told"
        );
        title_memory_written(texture + BLOCK + 100, 13, true);
        assert_eq!(
            guard(texture, texture + 2 * BLOCK),
            Some(((texture + BLOCK) / PAGE..(texture + 2 * BLOCK) / PAGE).collect())
        );
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn disjoint_reader_can_run_while_a_range_is_remapped() {
        let _serial = SERIAL.lock().unwrap();
        let _writer = super::title_memory_remapping_range(0x10000, 0x1000);
        assert!(super::title_memory_reading_range_now(0x20000, 0x1000).is_some());
        assert!(super::title_memory_reading_range_now(0x10800, 1).is_none());
        assert!(super::title_memory_reading_now().is_none());
        assert!(super::title_memory_reading_range_now(usize::MAX, 2).is_none());
    }

    #[test]
    fn nonblocking_read_does_not_wait_for_registry_mutex() {
        let _serial = SERIAL.lock().unwrap();
        let _registry = super::mapping_state();
        assert!(super::title_memory_reading_range_now(0x20000, 0x1000).is_none());
        assert!(super::title_memory_reading_now().is_none());
    }

    #[test]
    fn waiting_overlapping_writer_prevents_new_readers() {
        let _serial = SERIAL.lock().unwrap();
        let reader = super::title_memory_reading_range(0x30000, 0x1000);
        let (started, wait) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            started.send(()).unwrap();
            let _writer = super::title_memory_remapping_range(0x30000, 0x1000);
        });
        wait.recv().unwrap();
        // Wait for the writer to register, rather than relying on scheduling.
        let deadline = std::time::Instant::now() + Duration::from_secs(3);
        while !super::mapping_writer_pending_for_test(0x30000, 0x1000) {
            assert!(std::time::Instant::now() < deadline, "writer failed to register");
            std::thread::yield_now();
        }
        assert!(super::title_memory_reading_range_now(0x30000, 1).is_none());
        assert!(super::title_memory_reading_range_now(0x40000, 1).is_some());
        drop(reader);
        thread.join().unwrap();
    }

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        let _serial = SERIAL.lock().unwrap();
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

/// The fault handler's reads of armed blocks' bytes with the lock released
/// (upstream VIctory #3035; its two concurrency tests, over our guards).
#[cfg(test)]
mod unlocked_save_tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_READWRITE,
        UnmapViewOfFile,
    };

    /// A pagefile section of `blocks` blocks, mapped read-write once: view
    /// memory the guards take, written from several threads.
    struct Pool {
        section: HANDLE,
        at: usize,
        blocks: usize,
    }

    impl Pool {
        fn new(blocks: usize) -> Pool {
            // SAFETY: a fresh pagefile section, mapped read-write.
            let (section, at) = unsafe {
                let section = CreateFileMappingW(
                    -1isize as _,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    (blocks * BLOCK) as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                (section, MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, blocks * BLOCK).Value as usize)
            };
            assert_ne!(at, 0);
            Pool { section, at, blocks }
        }

        fn block(&self, i: usize) -> usize {
            self.at + i * BLOCK
        }

        fn end(&self) -> usize {
            self.block(self.blocks)
        }
    }

    impl Drop for Pool {
        fn drop(&mut self) {
            title_memory_remapped(self.at, self.blocks * BLOCK);
            // SAFETY: our view and section.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at as *mut _ });
                CloseHandle(self.section);
            }
        }
    }

    /// Sets its flag when dropped, also while a failed assertion unwinds:
    /// writer threads looping until the flag stop, and the test fails
    /// instead of keeping `thread::scope` waiting for them.
    struct StopOnDrop<'a>(&'a AtomicBool);

    impl Drop for StopOnDrop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Relaxed);
        }
    }

    /// A writer: dwords at pseudo-random places of the pool until `stop`,
    /// `spin` of work between two; a guarded block faults into the handler,
    /// which opens it.
    fn write_noise(at: usize, blocks: usize, who: u32, spin: std::time::Duration, stop: &AtomicBool) {
        let mut x = 0x2545_f491_u32.wrapping_mul(who + 1);
        while !stop.load(Relaxed) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let to = at + (x as usize % blocks) * BLOCK + (x as usize >> 8 & 0xFFFC);
            // SAFETY: a dword of the pool's view.
            unsafe { (to as *mut u32).write_volatile(x | 1) };
            let until = std::time::Instant::now() + spin;
            while std::time::Instant::now() < until {
                std::hint::spin_loop();
            }
        }
    }

    /// The block's bytes now (read through the kernel: writers are at work).
    fn bytes_of(at: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; BLOCK];
        assert!(crate::host::read_into_kernel(at as *const u8, &mut bytes));
        bytes
    }

    /// The bytes an armed block keeps are read with the lock released, and
    /// kept only if the block stayed guarded meanwhile: not when something
    /// opened it, not even when it was guarded again and armed again before
    /// the lock was taken (a stale read would then pass for the bytes from
    /// before the next write).
    #[test]
    fn bytes_read_without_the_lock_are_kept_only_if_the_block_stayed_guarded() {
        // Another test's `disarm` may take the marks away between two steps:
        // that attempt is made again.
        'attempt: for _ in 0..50 {
            let pool = Pool::new(2);
            let (one, two) = (pool.block(0), pool.block(1));
            // SAFETY: bytes of the pool's view.
            unsafe {
                ((one + 7) as *mut u8).write_volatile(0x41);
                ((two + 7) as *mut u8).write_volatile(0x42);
            }
            assert!(guard(pool.at, pool.end()).is_some());
            assert!(arm(one, one + BLOCK) && arm(two, two + BLOCK));
            // Nothing happens meanwhile: kept.
            let mut waited = std::time::Duration::ZERO;
            let g = keep_before_unlocked(guards(), one / BLOCK, &mut waited);
            match g.armed.get(&(one / BLOCK)) {
                Some(Armed::Saved(bytes)) => assert_eq!(bytes[7], 0x41, "the byte from before"),
                None => continue 'attempt,
                _ => panic!("the bytes read without the lock were not kept"),
            }
            drop(g);
            // The title writes the other block, a copy takes it and guards
            // it again, and it is armed again, all while the read is under way.
            WHILE_UNLOCKED.set(Some(Box::new(move || {
                // SAFETY: the pool's view; the handler opens the block.
                unsafe { ((two + 7) as *mut u8).write_volatile(0x99) };
                armed_take(two);
                assert!(guard(two, two + BLOCK).is_some_and(|written| !written.is_empty()));
                assert!(arm(two, two + BLOCK));
            })));
            let g = keep_before_unlocked(guards(), two / BLOCK, &mut waited);
            let state = g.armed.get(&(two / BLOCK)).map(|a| matches!(a, Armed::Untouched));
            drop(g);
            match state {
                Some(untouched) => assert!(untouched, "the read of the bytes before the write was kept"),
                None => continue 'attempt,
            }
            // The next write that faults keeps the bytes as they are now.
            // SAFETY: the pool's view; the handler opens the block.
            unsafe { ((two + 7) as *mut u8).write_volatile(0x77) };
            match armed_take(two) {
                Some(Armed::Saved(bytes)) => assert_eq!(bytes[7], 0x99, "the byte from before the write"),
                None => continue 'attempt,
                _ => panic!("the second write kept nothing"),
            }
            armed_take(one);
            return;
        }
        panic!("the armed marks were taken away in all 50 attempts");
    }

    /// Writers on several threads and a taker copying what it takes: at the
    /// end, every block the taker's copy disagrees with title memory on is
    /// no longer clean (no write lost between a take's guard and its copy,
    /// with saves of armed blocks going on), and no write faulted past the
    /// handler (the process lives).
    #[test]
    fn concurrent_writes_and_takes_lose_no_write() {
        const BLOCKS: usize = 16;
        let pool = Pool::new(BLOCKS);
        let p = pool.at;
        let mut copy = vec![0u8; BLOCKS * BLOCK];
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let _stop = StopOnDrop(&stop);
            for who in 0..12 {
                let stop = &stop;
                s.spawn(move || write_noise(p, BLOCKS, who, std::time::Duration::ZERO, stop));
            }
            // Enough rounds to catch a lost write or a stray fault in
            // release; fewer in debug.
            for round in 0..if cfg!(debug_assertions) { 200 } else { 3000 } {
                for page in guard(p, p + BLOCKS * BLOCK).expect("view memory") {
                    let at = page * PAGE;
                    copy[at - p..at - p + BLOCK].copy_from_slice(&bytes_of(at));
                }
                for i in 0..BLOCKS {
                    if (round + i) % 3 == 0 {
                        arm(pool.block(i), pool.block(i + 1));
                    }
                    if round % 4 == 0 {
                        armed_take(pool.block(i));
                    }
                }
            }
        });
        for i in 0..BLOCKS {
            let at = pool.block(i);
            let held = &copy[at - p..at - p + BLOCK];
            assert!(
                bytes_of(at) == held || !clean(at / BLOCK),
                "block {i} differs from its copy and is still clean"
            );
            armed_take(at);
        }
    }

    /// Armed blocks and writers faulting on them on several threads:
    /// whatever the guards saved of a block is the block as it was taken
    /// (the copy's bytes then), never bytes a write put there after.
    #[test]
    fn saved_bytes_are_the_block_as_taken_under_concurrent_faults() {
        const BLOCKS: usize = 16;
        let pool = Pool::new(BLOCKS);
        let p = pool.at;
        let mut copy = vec![0u8; BLOCKS * BLOCK];
        let stop = AtomicBool::new(false);
        let (mut armed_blocks, mut saved) = (0usize, 0usize);
        std::thread::scope(|s| {
            let _stop = StopOnDrop(&stop);
            for who in 0..12 {
                let stop = &stop;
                // Work between writes, as a title does: with none every block
                // is written before it can be armed.
                s.spawn(move || write_noise(p, BLOCKS, who, std::time::Duration::from_micros(40), stop));
            }
            for _ in 0..if cfg!(debug_assertions) { 200 } else { 2000 } {
                // The copy takes what was written (guarding it again first),
                // block by block, and arms each block it finds still clean.
                let mut armed = Vec::new();
                for i in 0..BLOCKS {
                    let at = pool.block(i);
                    for page in guard(at, at + BLOCK).expect("view memory") {
                        assert_eq!(page * PAGE, at);
                        copy[at - p..at - p + BLOCK].copy_from_slice(&bytes_of(at));
                    }
                    if arm(at, at + BLOCK) {
                        armed.push(at);
                    }
                }
                // A write of ours too: a block saved each round, however few
                // of the writers' faults land between arming and looking.
                for &at in &armed {
                    // SAFETY: a dword of the pool's view; a guarded block faults.
                    unsafe { ((at + 64) as *mut u32).write_volatile(1) };
                }
                std::thread::yield_now();
                for at in armed {
                    armed_blocks += 1;
                    if let Some(Armed::Saved(bytes)) = armed_take(at) {
                        saved += 1;
                        assert!(
                            *bytes == copy[at - p..at - p + BLOCK],
                            "block {} saved other bytes than taken",
                            (at - p) / BLOCK
                        );
                    }
                }
            }
        });
        assert!(saved > 0, "no block saved of {armed_blocks} armed: nothing was checked");
    }
}

/// `VICTORY_WATCH_INTERVALS=1` finds and guards what the walk of single
/// blocks does, on real placeholders and views, with the calls it makes
/// into Windows counted.
#[cfg(test)]
mod intervals_tests {
    use super::*;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, MEM_COMMIT, MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE,
        MEM_RESERVE_PLACEHOLDER, MEMORY_BASIC_INFORMATION, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile3, PAGE_NOACCESS,
        PAGE_READONLY, PAGE_READWRITE, UnmapViewOfFile2, VirtualAlloc2, VirtualFree, VirtualQuery,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// Runs `body` with the guards working one way or the other on this
    /// thread.
    fn with_intervals<T>(on: bool, body: impl FnOnce() -> T) -> T {
        INTERVALS_TEST.set(Some(on));
        let out = body();
        INTERVALS_TEST.set(None);
        out
    }

    /// The calls into Windows made on this thread since the last look:
    /// protection changes, region queries, placeholder questions.
    fn calls() -> [u64; 3] {
        OS_CALLS.replace([0; 3])
    }

    /// `blocks` blocks of placeholders, each alone, over which views of a
    /// pagefile section come and go as the runtime maps physical pages.
    struct Arena {
        base: usize,
        blocks: usize,
        section: HANDLE,
        views: Vec<Option<MEMORY_MAPPED_VIEW_ADDRESS>>,
    }

    impl Arena {
        fn new(blocks: usize, section_blocks: usize) -> Arena {
            // SAFETY: a fresh placeholder, split into blocks, and a pagefile
            // section.
            unsafe {
                let base = VirtualAlloc2(
                    GetCurrentProcess(),
                    std::ptr::null(),
                    blocks * BLOCK,
                    MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                    PAGE_NOACCESS,
                    std::ptr::null_mut(),
                    0,
                ) as usize;
                assert_ne!(base, 0);
                for block in 0..blocks - 1 {
                    VirtualFree((base + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
                }
                let section = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    0,
                    (section_blocks * BLOCK) as u32,
                    std::ptr::null(),
                );
                assert!(!section.is_null());
                Arena { base, blocks, section, views: (0..blocks).map(|_| None).collect() }
            }
        }

        fn at(&self, block: usize) -> usize {
            self.base + block * BLOCK
        }

        /// The block's page number, relative to the arena's.
        fn first_block(&self) -> usize {
            self.base / BLOCK
        }

        /// Maps block `block` of the section at `offset` in the arena, and
        /// tells the guards as the runtime does.
        fn map(&mut self, block: usize, offset: usize) {
            assert!(self.views[block].is_none());
            // SAFETY: a placeholder of one block of ours and our section.
            let view = unsafe {
                MapViewOfFile3(
                    self.section,
                    GetCurrentProcess(),
                    self.at(block) as *const _,
                    (offset * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, self.at(block));
            title_memory_remapped(self.at(block), BLOCK);
            crate::inplace::title_memory_view(self.at(block), BLOCK, self.section as usize, (offset * BLOCK) as u64);
            self.views[block] = Some(view);
        }

        /// Makes block `block` a placeholder again, as the runtime does.
        fn unmap(&mut self, block: usize) {
            let view = self.views[block].take().expect("mapped");
            title_memory_remapped(self.at(block), BLOCK);
            // SAFETY: our view.
            unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
            title_memory_remapped(self.at(block), BLOCK);
        }

        /// Whether each block is read-only (`Some(true)`), writable, or not
        /// mapped.
        fn protections(&self) -> Vec<Option<bool>> {
            (0..self.blocks)
                .map(|block| {
                    // SAFETY: plain data filled in by the query.
                    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                    // SAFETY: a valid out pointer of the right size.
                    let n = unsafe { VirtualQuery(self.at(block) as *const _, &mut info, size_of_val(&info)) };
                    (n != 0 && info.State == MEM_COMMIT).then_some(info.Protect == PAGE_READONLY)
                })
                .collect()
        }

        /// What the guards hold of the arena's blocks, relative to it: the
        /// guarded, the clean, the absent, those guarded with other views
        /// and those that are not.
        fn held(&self) -> [Vec<usize>; 5] {
            let g = guards();
            let (from, to) = (self.first_block(), self.first_block() + self.blocks);
            let relative = |blocks: Vec<usize>| blocks.into_iter().map(|b| b - from).collect::<Vec<_>>();
            [
                relative(g.protected.range(from..to).collect()),
                relative(g.clean.range(from..to).collect()),
                relative(g.absent.range(from..to).collect()),
                relative(g.aliased.range(from..to).collect()),
                relative(g.exposed.range(from..to).collect()),
            ]
        }
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            for block in 0..self.blocks {
                if let Some(view) = self.views[block].take() {
                    // SAFETY: our view.
                    unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) };
                }
                // SAFETY: our placeholder.
                unsafe { VirtualFree(self.at(block) as *mut _, 0, MEM_RELEASE) };
            }
            title_memory_remapped(self.base, self.blocks * BLOCK);
            // SAFETY: our section.
            unsafe { CloseHandle(self.section) };
        }
    }

    /// One scripted life of an arena of views and holes, some of the views
    /// showing the same pages: what each asking found, what each write or
    /// opening or remapping left of the protection of the blocks and of what
    /// the guards hold.
    fn life(on: bool, seed: u64) -> Vec<(Vec<usize>, Vec<Option<bool>>, [Vec<usize>; 5])> {
        const BLOCKS: usize = 12;
        let _one = crate::address_space();
        with_intervals(on, || {
            let mut arena = Arena::new(BLOCKS, 6);
            let mut seed = seed;
            let mut next = |n: usize| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                (seed % n as u64) as usize
            };
            // Most blocks are views; three sections' blocks are shown twice.
            for block in 0..BLOCKS {
                if next(4) != 0 {
                    let offset = next(6);
                    arena.map(block, offset);
                }
            }
            let mut trace = Vec::new();
            let mut note = |arena: &Arena, written: Vec<usize>| {
                trace.push((
                    written.into_iter().map(|p| p - arena.base / PAGE).collect(),
                    arena.protections(),
                    arena.held(),
                ));
            };
            for step in 0..90 {
                let mapped: Vec<usize> = (0..BLOCKS).filter(|&b| arena.views[b].is_some()).collect();
                let holes: Vec<usize> = (0..BLOCKS).filter(|&b| arena.views[b].is_none()).collect();
                match next(11) {
                    9 if !mapped.is_empty() => {
                        // A kernel write that may land after the call: the
                        // block and its aliases stay open, taken as written.
                        let block = mapped[next(mapped.len())];
                        writing_async(arena.at(block), BLOCK);
                        note(&arena, Vec::new());
                    }
                    10 if !mapped.is_empty() => {
                        // A kernel write under way while the guards are asked.
                        let block = mapped[next(mapped.len())];
                        let held = writing_held(arena.at(block), BLOCK);
                        let written = guard(arena.at(0), arena.at(BLOCKS)).expect("view memory");
                        note(&arena, written);
                        drop(held);
                        note(&arena, Vec::new());
                    }
                    0..=3 => {
                        let from = next(BLOCKS);
                        let to = (from + 1 + next(BLOCKS)).min(BLOCKS);
                        let written = guard(arena.at(from), arena.at(to)).expect("view memory");
                        note(&arena, written);
                    }
                    4 if !mapped.is_empty() => {
                        // The title writes (a guarded block faults, and is opened).
                        let block = mapped[next(mapped.len())];
                        // SAFETY: a byte of a block of ours that is mapped.
                        unsafe { ((arena.at(block) + 8 + step) as *mut u8).write_volatile(step as u8) };
                        note(&arena, Vec::new());
                    }
                    5 if !mapped.is_empty() => {
                        // A kernel write, which opens the block and its aliases.
                        let block = mapped[next(mapped.len())];
                        writing(arena.at(block), BLOCK);
                        note(&arena, Vec::new());
                    }
                    6 if !mapped.is_empty() => {
                        let block = mapped[next(mapped.len())];
                        arena.unmap(block);
                        note(&arena, Vec::new());
                    }
                    7 if !holes.is_empty() => {
                        let block = holes[next(holes.len())];
                        let offset = next(6);
                        arena.map(block, offset);
                        note(&arena, Vec::new());
                    }
                    8 => {
                        let from = next(BLOCKS);
                        let to = (from + 1 + next(4)).min(BLOCKS);
                        title_memory_remapped(arena.at(from), (to - from) * BLOCK);
                        note(&arena, Vec::new());
                    }
                    _ => {}
                }
            }
            trace
        })
    }

    /// Whichever way the guards work, they find the same blocks written,
    /// guard the same blocks, and hold the same of them afterwards.
    #[test]
    fn runs_and_blocks_find_and_guard_the_same_blocks() {
        let mut lcg = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..120 {
            lcg = lcg.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let seed = lcg | 1;
            let blocks = life(false, seed);
            let runs = life(true, seed);
            assert_eq!(blocks.len(), runs.len());
            for (step, (a, b)) in blocks.iter().zip(&runs).enumerate() {
                assert_eq!(a.0, b.0, "seed {seed:#x} step {step}: written pages");
                assert_eq!(a.1, b.1, "seed {seed:#x} step {step}: protection");
                assert_eq!(a.2, b.2, "seed {seed:#x} step {step}: held (guarded, clean, absent, aliased, exposed)");
            }
        }
    }

    /// Two views of one section of eight blocks, guarded at one view: the
    /// other view's blocks are made read-only a run at a time, not block by
    /// block, and a write at the guarded view opens them the same way.
    #[test]
    fn the_other_views_of_a_run_are_guarded_and_opened_by_runs() {
        const SIZE: usize = 8 * BLOCK;
        let _one = crate::address_space();
        let mut counted = Vec::new();
        for on in [false, true] {
            let (section, one, other) = {
                use windows_sys::Win32::System::Memory::{FILE_MAP_WRITE, MapViewOfFile};
                // SAFETY: a fresh pagefile section, mapped twice.
                unsafe {
                    let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
                    assert!(!section.is_null());
                    let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
                    let other = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
                    assert!(one != 0 && other != 0);
                    crate::inplace::title_memory_view(one, SIZE, section as usize, 0);
                    crate::inplace::title_memory_view(other, SIZE, section as usize, 0);
                    (section as usize, one, other)
                }
            };
            let read_only = |at: usize| {
                // SAFETY: plain data filled in by the query.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                // SAFETY: a valid out pointer of the right size.
                unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
                info.Protect == PAGE_READONLY
            };
            let (guarding, opening) = with_intervals(on, || {
                calls();
                assert!(guard(one, one + SIZE).is_some());
                let guarding = calls();
                // Both views are read-only: a write through either is seen.
                assert!((0..8).all(|b| read_only(one + b * BLOCK) && read_only(other + b * BLOCK)), "on {on}");
                // SAFETY: a byte of the guarded view, which faults and is opened.
                unsafe { ((one + 3 * BLOCK + 8) as *mut u8).write_volatile(1) };
                let opening = calls();
                // The other view's block opened with it, whichever way.
                assert!(!read_only(other + 3 * BLOCK) && !read_only(one + 3 * BLOCK), "on {on}");
                (guarding, opening)
            });
            counted.push((guarding[0], opening[0]));
            drop_views(section, &[one, other], SIZE);
        }
        // Calls that change protections: the run of eight and its aliases
        // were one call each, not nine.
        let (blocks, runs) = (counted[0], counted[1]);
        assert!(runs.0 < blocks.0, "guarding: {runs:?} against {blocks:?}");
        assert!(runs.0 <= 2, "guarding: {runs:?}");
    }

    /// The other views of a section are dropped.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::System::Memory::UnmapViewOfFile;
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as HANDLE) };
    }

    /// Holes between views of a placeholder are asked about once; with
    /// `VICTORY_WATCH_INTERVALS=1` never again until the runtime tells that
    /// something is mapped there.
    #[test]
    fn holes_in_a_placeholder_are_not_asked_about_again_until_told() {
        let _one = crate::address_space();
        let mut asked = Vec::new();
        for on in [false, true] {
            with_intervals(on, || {
                // Views at blocks 1 and 4, holes at 0, 2, 3 and 5.
                let mut arena = Arena::new(6, 3);
                arena.map(1, 0);
                arena.map(4, 1);
                let base_page = arena.base / PAGE;
                let written = |pages: &[usize]| pages.iter().map(|p| p - base_page).collect::<Vec<_>>();
                let range = (arena.at(0), arena.at(6));
                calls();
                let first = guard(range.0, range.1).expect("a view");
                // The views, and the holes (reported once, as written: nothing
                // is known of them).
                assert_eq!(written(&first), (0..6).collect::<Vec<_>>());
                let beginning = calls();
                // Nothing written since: only the holes are looked at again,
                // and with the switch not even those.
                for _ in 0..3 {
                    assert_eq!(guard(range.0, range.1), Some(Vec::new()));
                }
                let again = calls();
                asked.push((on, beginning, again));
                if on {
                    assert_eq!(again[1] + again[2], 0, "asked about the holes again: {again:?}");
                } else {
                    assert!(again[1] > 0, "the holes are looked at at each asking, without it: {again:?}");
                }
                // The runtime maps hole 2: it is a view from now, and written.
                arena.map(2, 2);
                assert_eq!(written(&guard(range.0, range.1).expect("a view")), [2]);
                assert_eq!(guard(range.0, range.1), Some(Vec::new()));
                assert_eq!(arena.protections()[2], Some(true), "guarded");
                // Hole 5 is committed in place of its placeholder, and the
                // guards are told: written, and not a hole any more.
                // SAFETY: our placeholder of one block.
                let made = unsafe {
                    VirtualAlloc2(
                        GetCurrentProcess(),
                        arena.at(5) as *const _,
                        BLOCK,
                        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                        PAGE_READWRITE,
                        std::ptr::null_mut(),
                        0,
                    )
                } as usize;
                assert_eq!(made, arena.at(5));
                title_pages_changed(made, BLOCK);
                assert_eq!(written(&guard(range.0, range.1).expect("a view")), [5]);
                assert_eq!(guard(range.0, range.1), Some(Vec::new()));
                assert_eq!(arena.protections()[5], Some(true), "guarded");
                // SAFETY: our allocation, made in the placeholder's place.
                unsafe { VirtualFree(made as *mut _, 0, MEM_RELEASE) };
                title_pages_changed(made, BLOCK);
            });
        }
        // Without the switch the holes cost a question each asking; with it
        // they cost the one that found them.
        assert!(asked[1].2[1] < asked[0].2[1], "{asked:?}");
    }
}
