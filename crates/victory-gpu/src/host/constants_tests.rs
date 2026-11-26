//! Synthetic physical pages only. Enable with VICTORY_PORT_CONSTANTS=1;
//! VICTORY_D3D12_WARP=1 with diagnostics selects the software adapter.

use super::*;
use std::ffi::c_void;
use std::sync::Arc;
use windows_sys::Win32::System::Memory as mem;

const PAGE: usize = 64 << 10;
const SIZE: usize = 64 << 20;

struct Title {
    host: &'static Host,
    section: *mut c_void,
    at: *mut u8,
    registered: Vec<(usize, u64)>,
}

impl Title {
    fn new(host: &'static Host) -> Self {
        // SAFETY: a reserved section and a view owned exclusively by this
        // fixture. MapViewOfFileEx fails if the requested address is taken.
        let section = unsafe {
            mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0, (2 * SIZE) as u32, std::ptr::null(),
            )
        };
        assert!(!section.is_null());
        let at = (0x1000_0000..0xe000_0000usize)
            .step_by(2 * SIZE)
            .find_map(|address| {
                // SAFETY: a view of our section, in free 32-bit space.
                let view = unsafe { mem::MapViewOfFileEx(section, mem::FILE_MAP_WRITE, 0, 0, SIZE, address as *const c_void) };
                (!view.Value.is_null()).then_some(view.Value.cast::<u8>())
            });
        let Some(at) = at else {
            // SAFETY: no view or heap has been made from this handle.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
            panic!("no free 64 MiB view below 4 GiB");
        };
        let _changing = crate::watch::title_memory_remapping_range(at as usize, SIZE);
        crate::watch::title_memory_remapped(at as usize, SIZE);
        crate::inplace::title_memory_section(section as usize, (2 * SIZE) as u64, false);
        crate::inplace::title_memory_view(at as usize, SIZE, section as usize, 0);
        Self { host, section, at, registered: Vec::new() }
    }

    fn commit(&self) {
        // SAFETY: committing pages in this fixture's reserved section view.
        let committed = unsafe { mem::VirtualAlloc(self.at.cast(), SIZE, mem::MEM_COMMIT, mem::PAGE_READWRITE) };
        assert_eq!(committed, self.at.cast());
    }

    fn register(&mut self, offset: usize, len: usize) {
        let start = self.at as u64 + offset as u64;
        let resource = start as usize;
        crate::shadow::register(resource, start, len as u64);
        self.registered.push((resource, start));
    }

    fn remap(&self) {
        self.host.execute(&[]);
        let _changing = crate::watch::title_memory_remapping_range(self.at as usize, SIZE);
        crate::watch::title_memory_remapped(self.at as usize, SIZE);
        // SAFETY: only our title view changes; the layer's alias and any
        // older GPU references keep the old physical pages alive separately.
        unsafe {
            assert_ne!(mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at.cast() }), 0);
            let view = mem::MapViewOfFileEx(self.section, mem::FILE_MAP_WRITE, 0, SIZE as u32, SIZE, self.at.cast());
            assert_eq!(view.Value, self.at.cast());
        }
        self.commit();
        crate::inplace::title_memory_view(self.at as usize, SIZE, self.section as usize, SIZE as u64);
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        self.host.execute(&[]);
        for &(resource, start) in &self.registered {
            crate::shadow::unregister(resource, start);
        }
        let _changing = crate::watch::title_memory_remapping_range(self.at as usize, SIZE);
        crate::watch::title_memory_remapped(self.at as usize, SIZE);
        // SAFETY: all submissions are settled and the tables forgot this
        // fixture. Remaining aliases own their own view of the section.
        unsafe {
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.at.cast() });
            windows_sys::Win32::Foundation::CloseHandle(self.section);
        }
    }
}

fn enabled_host() -> Option<&'static Host> {
    if !crate::inplace::constants_on() {
        eprintln!("shared constants tests: set VICTORY_PORT_CONSTANTS=1 to exercise shared pages");
        return None;
    }
    let host = host().expect("a D3D12 host");
    if host.device.cast::<ID3D12Device13>().is_err() {
        eprintln!("shared constants tests: no ID3D12Device13; shared pages are unavailable");
        return None;
    }
    // SAFETY: a plain query of the device's adapter.
    if let Some(desc) = host.adapter.as_ref().and_then(|adapter| unsafe { adapter.GetDesc1() }.ok()) {
        let end = desc.Description.iter().position(|&ch| ch == 0).unwrap_or(desc.Description.len());
        eprintln!("shared constants adapter: {}", String::from_utf16_lossy(&desc.Description[..end]));
    }
    Some(host)
}

fn fetch(host: &Host, shadow: &Arc<crate::shadow::Shadow>, address: u64) -> Vec<u8> {
    let back = host.read_back_buffer(64).expect("readback memory");
    let list = host.new_list().expect("a readback list");
    // SAFETY: both live buffers cover the range; execute waits for this copy.
    unsafe { list.list.CopyBufferRegion(&back, 0, &shadow.buffer, shadow.offset(address), 64) };
    list.close();
    host.execute(&[&list]);
    let mut data = std::ptr::null_mut();
    // SAFETY: the completed readback holds 64 bytes until unmapped.
    unsafe {
        back.Map(0, None, Some(&mut data)).unwrap();
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), 64).to_vec();
        back.Unmap(0, None);
        bytes
    }
}

#[test]
fn shared_constants_keep_visibility_and_invalidate_large_enclosing_buffers() {
    let Some(host) = enabled_host() else { return };
    let mut title = Title::new(host);
    let start = title.at as u64;
    // An incomplete commitment takes the existing copy path.
    title.register(0, SIZE);
    let fallback = crate::shadow::find(start, 64).expect("the copy fallback");
    assert!(!fallback.in_place_facts().0, "reserved pages must never be pinned");
    crate::shadow::unregister(start as usize, start);
    title.registered.clear();
    drop(fallback);

    title.commit();
    // A mapping writer must not deadlock with the buffer-table lock.
    {
        let _changing = crate::watch::title_memory_remapping_range(start as usize, SIZE);
        assert!(crate::inplace::constants_for(start, SIZE as u64).is_none());
    }
    title.register(0, SIZE);
    let shadow = crate::shadow::find(start, 64).expect("the shared buffer");
    assert_eq!(shadow.in_place_facts(), (true, 0, true, start, SIZE as u64));
    // Changes after the lookup reach both ends of the GPU buffer with no
    // refresh upload. This also checks the offset of a view inside a heap.
    for (offset, byte) in [(0, 0x37), (SIZE - 64, 0x91)] {
        // SAFETY: committed memory owned by this fixture, no GPU work pending.
        unsafe { std::ptr::write_bytes(title.at.add(offset), byte, 64) };
        assert_eq!(shadow.update(start as usize + offset, 64), 0);
        assert_eq!(fetch(host, &shadow, start + offset as u64), vec![byte; 64]);
    }
    // More than the old 256-entry invalidation scan: the enclosing buffer
    // must still be removed, even though these small entries have no copy.
    for i in 1..=300 {
        title.register(i * PAGE, PAGE);
    }
    let generation = crate::shadow::buffer_generation();
    title.remap();
    assert!(crate::shadow::buffer_generation() > generation);
    // SAFETY: the replacement view is committed, and its GPU work is settled.
    unsafe { std::ptr::write_bytes(title.at, 0x68, 64) };
    let replacement = crate::shadow::find(start, 64).expect("the replacement buffer");
    assert!(!Arc::ptr_eq(&shadow, &replacement));
    assert!(replacement.in_place_facts().0);
    assert_eq!(fetch(host, &replacement, start), vec![0x68; 64]);
    assert_eq!(fetch(host, &shadow, start), vec![0x37; 64], "old references keep the old physical pages");
}

#[test]
fn shared_constants_keep_gpu_write_declarations_and_fence_waits() {
    check_shared_gpu_write_fences(true);
}

#[test]
fn cached_shared_regions_keep_gpu_write_fences_and_remap_invalidation() {
    check_shared_gpu_write_fences(false);
}

fn check_shared_gpu_write_fences(registered: bool) {
    let Some(host) = enabled_host() else { return };
    if !late() {
        eprintln!("shared constants fence test: late submissions must be enabled");
        return;
    }
    host.execute(&[]);
    let mut title = Title::new(host);
    title.commit();
    if registered {
        title.register(0, SIZE);
    }
    let start = title.at as u64;
    let find = || {
        if registered {
            crate::shadow::find(start, 64)
        } else {
            crate::shadow::find_root(start, crate::shadow::RootKind::Uav)
        }.expect("the shared buffer or cached region window")
    };
    let shadow = find();
    assert!(shadow.in_place_facts().0);
    assert_eq!(shadow.in_place_facts().2, registered, "the cached region owns its alias separately");
    let producer = host.new_list().expect("a producer list");
    let (up, data) = producer.upload(host, 64).expect("upload memory");
    // SAFETY: mapped upload memory; a live placed destination of 64 bytes.
    unsafe {
        std::ptr::write_bytes(data, 0xa5, 64);
        producer.list.CopyBufferRegion(&shadow.buffer, shadow.offset(start), &up, 0, 64);
    }
    shadow.gpu_writes(&producer, start, 64);
    assert!(producer.shaders_wrote(start as usize, 64));
    producer.close();
    // Hold the GPU behind a fence to ensure the consumer really waits.
    // The signal thread releases it after two seconds even if a regression
    // makes the producer's submission wait unexpectedly.
    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let signal = gate.clone();
    let (release, released) = std::sync::mpsc::channel();
    let signaler = std::thread::spawn(move || {
        let _ = released.recv_timeout(std::time::Duration::from_secs(2));
        // SAFETY: our own fence, releasing the queue's one wait.
        unsafe { signal.Signal(1) }.unwrap();
    });
    // SAFETY: an owned, live fence; the signal thread always releases it.
    unsafe { host.queue.Wait(&gate, 1) }.unwrap();
    host.execute_late(vec![crate::list::Detached::ours(producer)], vec![0]);
    let (ready, waiting) = std::sync::mpsc::channel();
    let (done, completed) = std::sync::mpsc::channel();
    let consumer = std::thread::spawn(move || {
        let mut got = [0u8; 64];
        let list = host.new_list().expect("a consumer list");
        list.defer_fill(got.as_mut_ptr(), start as *const u8, got.len());
        list.close();
        ready.send(()).unwrap();
        host.execute_late(vec![crate::list::Detached::ours(list)], vec![0]);
        done.send(got).unwrap();
    });
    waiting.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
    let early = completed.recv_timeout(std::time::Duration::from_millis(50));
    release.send(()).ok();
    signaler.join().unwrap();
    let got = early.as_ref().copied().unwrap_or_else(|_| completed.recv_timeout(std::time::Duration::from_secs(5)).unwrap());
    consumer.join().unwrap();
    host.execute(&[]);
    assert!(matches!(early, Err(std::sync::mpsc::RecvTimeoutError::Timeout)), "a CPU read must wait for the GPU fence");
    assert_eq!(got, [0xa5; 64]);
    // SAFETY: the completed GPU store is visible in the title's own view.
    assert_eq!(unsafe { std::slice::from_raw_parts(title.at, 64) }, &[0xa5; 64]);
    if !registered {
        title.remap();
        // SAFETY: the replacement view is committed and no work is pending.
        unsafe { std::ptr::write_bytes(title.at, 0x68, 64) };
        let replacement = find();
        assert!(!Arc::ptr_eq(&shadow, &replacement));
        assert!(replacement.in_place_facts().0);
        assert_eq!(fetch(host, &replacement, start), vec![0x68; 64]);
        assert_eq!(fetch(host, &shadow, start), vec![0xa5; 64], "old references keep the old section pages");
    }
}
