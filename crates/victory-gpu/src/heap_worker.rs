//! The pass that uploads textures picked by index, on a thread of its own
//! (`VICTORY_HEAP_WORKER=1`; off by default; needs `VICTORY_LATE_WAIT`).
//!
//! [`crate::draw::State::heap_textures`] runs on whichever thread of the
//! title records the frame's first shader that picks textures by index: it
//! asks what of each due texture is mapped, makes the host texture, makes a
//! staging buffer and records the copy, up to 250 ms of every frame while a
//! backlog waits, and the threads waiting for that list wait with it. The
//! detiling of what it recorded then runs on the thread that submits. With
//! the switch the pass runs here, and the recording thread only wakes it.
//!
//! What keeps the picture as it was:
//! - the uploads are recorded into host lists of ours ([`Batch`]), which the
//!   next submission of the title's runs ahead of its own lists
//!   ([`take_ready`]): texture states are settled by submission order, as
//!   between any two lists;
//! - a texture's host slot is given its view at that submission, not before
//!   ([`Publish`]): until then shaders see what the slot showed, never a
//!   texture without its contents. (A host texture may be placed in memory
//!   another texture had: `crate::placed`.) A slot the title wrote again
//!   meanwhile is left to the write's own turn in the queue;
//! - the detiling done here is checked at submission as any texture's is:
//!   memory the title wrote in between is read again;
//! - a title texture the pass works on is held ([`crate::resource::hold`]),
//!   and so is the title's heap;
//! - the uploads before the title's decoration bake, which must be there
//!   for that draw, still run on the recording thread; the worker makes way
//!   for them ([`urgent`]).
// shortcut: what a submission shows for a texture is up to a frame later
// than when the recording thread did it all; with a backlog it is earlier,
// since the pass has the whole frame instead of a slice of it.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release}};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

use crate::descriptor::Heap;
use crate::host::HostList;
use crate::object::This;

/// Whether the pass runs on its own thread now.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAP_WORKER").is_some_and(|v| v == "1"))
        && crate::host::late()
}

/// For the frame line, since the last one: nanoseconds the worker was at
/// work, of them detiling, lists given to submissions, textures published,
/// slots the title had written again, and textures in those lists whose
/// detiling was not done here.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// One upload list holds at most this much texture memory, or this many
/// milliseconds of work, so that its textures show soon.
const LIST_BYTES: u64 = 48 << 20;
const LIST_MS: u128 = 40;
const READY_LIMIT: usize = 4;

/// A copy made by the worker is not ready for the other descriptor paths
/// until its upload joins a submission. In particular, make_waiting runs
/// on every submission, including ones that do not take worker batches.
static PENDING_TEXTURES: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());
static PENDING_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn texture_pending(resource: usize) -> bool {
    PENDING_COUNT.load(Acquire) != 0 && lock(&PENDING_TEXTURES).contains_key(&resource)
}

pub(crate) struct PendingTexture {
    resource: usize,
    active: AtomicBool,
    _held: crate::resource::Held,
}

impl PendingTexture {
    pub(crate) fn new(resource: This, held: crate::resource::Held) -> Self {
        let mut pending = lock(&PENDING_TEXTURES);
        *pending.entry(resource as usize).or_default() += 1;
        PENDING_COUNT.fetch_add(1, Release);
        Self { resource: resource as usize, active: AtomicBool::new(true), _held: held }
    }

    fn release(&self) {
        if !self.active.swap(false, AcqRel) {
            return;
        }
        let last = {
            let mut pending = lock(&PENDING_TEXTURES);
            let count = pending.get_mut(&self.resource).expect("pending worker texture");
            *count -= 1;
            let last = *count == 0;
            if last {
                pending.remove(&self.resource);
            }
            PENDING_COUNT.fetch_sub(1, Release);
            last
        };
        if last {
            crate::descriptor::texture_made(self.resource);
        }
    }
}

impl Drop for PendingTexture {
    fn drop(&mut self) {
        self.release();
    }
}

/// A view to give a host slot once its texture's upload is in the queue:
/// the title's heap, the slot, the record's handle, and the record's key as
/// it was when the upload was recorded.
enum Change {
    Show {
        index: u32,
        handle: u64,
        key: u64,
        texture: Option<PendingTexture>,
    },
    Unmap {
        index: u32,
        write: u64,
    },
    Remake,
}

/// Holds a reference to a title heap.
struct HeldHeap(This);
// SAFETY: a reference counted title object, of which only the count and the
// parts behind locks are touched.
unsafe impl Send for HeldHeap {}

impl HeldHeap {
    fn new(heap: &Heap) -> Self {
        let this = std::ptr::from_ref(heap).cast();
        crate::object::add_ref(this);
        HeldHeap(this)
    }

    fn heap(&self) -> &Heap {
        crate::descriptor::heap(self.0)
    }
}

impl Drop for HeldHeap {
    fn drop(&mut self) {
        crate::object::release_boxed::<Heap>(self.0);
    }
}

/// A closed upload list, and what is published when it is submitted.
pub(crate) struct Ready {
    pub(crate) list: Option<HostList>,
    pub(crate) publication: Publication,
}
// SAFETY: D3D12 objects are free-threaded; the list is closed and touched
// by nobody until it is taken out.
unsafe impl Send for Ready {}

pub(crate) struct Publication {
    heap: HeldHeap,
    changes: Vec<Change>,
}

impl Publication {
    pub(crate) fn pending(&self) -> bool {
        !self.changes.is_empty()
    }

    pub(crate) fn show(&self) {
        let Some(host) = self.heap.heap().host() else {
            return;
        };
        for change in &self.changes {
            match change {
                Change::Show {
                    index, handle, key, texture,
                } => {
                    if let Some(texture) = texture {
                        texture.release();
                    }
                    let shown = host.publish(*index, *handle, *key);
                    STATS[if shown { 3 } else { 4 }].fetch_add(1, Relaxed);
                }
                Change::Unmap { index, write } => {
                    host.texture_slot_gone(*index, *write);
                }
                Change::Remake => {
                    host.texture_views_remade();
                }
            }
        }
    }
}

static READY: Mutex<Vec<Ready>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// What a pass on the worker's thread records into: one upload list after
/// the other, made when first needed.
pub(crate) struct Batch {
    heap: This,
    list: Option<HostList>,
    changes: Vec<Change>,
    bytes: u64,
    began: std::time::Instant,
}

impl Batch {
    fn new(heap: &Heap) -> Self {
        Batch {
            heap: std::ptr::from_ref(heap).cast(),
            list: None,
            changes: Vec::new(),
            bytes: 0,
            began: std::time::Instant::now(),
        }
    }

    /// The open upload list.
    pub(crate) fn list(&mut self) -> Option<&HostList> {
        if self.list.is_none() {
            self.list = crate::list::fresh_list();
            self.began = std::time::Instant::now();
        }
        self.list.as_ref()
    }

    /// Slot `index` (its record at `handle`, then with `key`) shows its
    /// texture when the open list is submitted. `bytes` were uploaded.
    pub(crate) fn publish(
        &mut self,
        index: u32,
        handle: u64,
        key: u64,
        texture: Option<PendingTexture>,
    ) {
        self.changes.push(Change::Show {
            index,
            handle,
            key,
            texture,
        });
    }

    pub(crate) fn unmap(&mut self, index: u32, write: u64) {
        self.changes.push(Change::Unmap { index, write });
    }

    pub(crate) fn remake(&mut self) {
        self.changes.push(Change::Remake);
    }

    /// `bytes` more of texture memory in the open list, which is closed
    /// and handed over when it holds enough.
    pub(crate) fn uploaded(&mut self, bytes: u64) {
        self.bytes += bytes;
        if self.bytes >= LIST_BYTES || self.began.elapsed().as_millis() >= LIST_MS {
            self.flush();
        }
    }

    /// Detiles what the open list uploads, closes it and hands it to the
    /// next submission.
    fn flush(&mut self) {
        self.bytes = 0;
        let changes = std::mem::take(&mut self.changes);
        let list = self.list.take();
        if changes.is_empty() && list.is_none() {
            return;
        }
        if let Some(list) = &list {
            let started = std::time::Instant::now();
            let left = list.refresh_textures_ahead();
            STATS[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
            STATS[5].fetch_add(left, Relaxed);
            list.close();
        }
        let heap = HeldHeap::new(crate::descriptor::heap(self.heap));
        lock(&READY).push(Ready {
            list,
            publication: Publication { heap, changes },
        });
    }
}

impl Drop for Batch {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Takes completed work in upload order, under the host submission lock.
pub(crate) fn take_ready() -> Vec<Ready> {
    let ready = std::mem::take(&mut *lock(&READY));
    STATS[2].fetch_add(
        ready.iter().filter(|r| r.list.is_some()).count() as u64,
        Relaxed,
    );
    ready
}

/// The heap the next pass is over, and what wakes the worker.
struct Job {
    heap: Mutex<Option<HeldHeap>>,
    wake: Condvar,
}

static JOB: OnceLock<Job> = OnceLock::new();
/// Held by whoever runs the pass.
static PASS: Mutex<()> = Mutex::new(());
/// A recording thread waits for [`PASS`].
static URGENT: AtomicUsize = AtomicUsize::new(0);

/// A pass over `heap` is due (once a frame). False if there is no worker:
/// the caller runs the pass itself.
pub(crate) fn kick(heap: &Heap) -> bool {
    if !on() {
        return false;
    }
    static STARTED: OnceLock<bool> = OnceLock::new();
    let started = *STARTED.get_or_init(|| {
        JOB.get_or_init(|| Job { heap: Mutex::new(None), wake: Condvar::new() });
        match std::thread::Builder::new().name("victory-heap".into()).spawn(worker) {
            Ok(_) => {
                tracing::info!("textures picked by index are uploaded by a thread of their own (VICTORY_HEAP_WORKER)");
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread for textures picked by index");
                false
            }
        }
    });
    let Some(job) = JOB.get().filter(|_| started) else {
        return false;
    };
    *lock(&job.heap) = Some(HeldHeap::new(heap));
    job.wake.notify_one();
    true
}

/// Takes the pass from the worker for the caller, which cannot wait for a
/// later submission: what the worker has recorded so far is handed over
/// first, so the caller's list runs behind it.
pub(crate) fn urgent() -> MutexGuard<'static, ()> {
    URGENT.fetch_add(1, Relaxed);
    let pass = lock(&PASS);
    URGENT.fetch_sub(1, Relaxed);
    pass
}

/// Stops at a texture boundary for an urgent bake or while uploads wait
/// for submission. The texture queue retains all unvisited work.
pub(crate) fn pause() -> bool {
    URGENT.load(Relaxed) != 0 || lock(&READY).len() >= READY_LIMIT
}

fn worker() {
    let Some(job) = JOB.get() else {
        return;
    };
    loop {
        let heap = {
            let mut next = lock(&job.heap);
            loop {
                match next.take() {
                    Some(heap) => break heap,
                    None => next = job.wake.wait(next).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        let _pass = lock(&PASS);
        if !pause() {
            let started = std::time::Instant::now();
            record_pass(heap.heap());
            STATS[0].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
        }
    }
}

fn record_pass(heap: &Heap) {
    if let Some(host) = heap.host() {
        let mut batch = Batch::new(heap);
        crate::draw::State::heap_textures(crate::draw::TexturePass::Worker(&mut batch), heap, host);
    }
}

#[cfg(test)]
pub(crate) fn schedule_test_upload(heap: &Heap) {
    use std::time::{Duration, Instant};
    if !on() {
        record_pass(heap);
        return;
    }
    assert!(kick(heap));
    let deadline = Instant::now() + Duration::from_secs(5);
    while lock(&READY).is_empty() {
        assert!(
            Instant::now() < deadline,
            "the texture worker did not finish recording"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
