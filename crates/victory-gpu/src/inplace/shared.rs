//! Bounded registered-buffer sharing and ownership of physical-page aliases.

use std::sync::{Arc, Mutex};
use super::*;

const CONSTANTS_MOST: u64 = 512 << 20;

pub(crate) fn constants_on() -> bool { crate::port::on() }

pub(crate) fn shared_room(bytes: u64) -> bool {
    match crate::host::host().and_then(|host| host.video_memory_groups()) {
        Some([_, shared]) => shared[0] == 0 || shared[1].saturating_add(bytes).saturating_add(64 << 20) <= shared[0],
        None => true,
    }
}

pub(crate) fn constants_for(start: u64, len: u64) -> Option<(Placed, crate::watch::Reading)> {
    if !constants_on() || start < K64 as u64 || !start.is_multiple_of(K64 as u64)
        || !((64 << 20)..=CONSTANTS_MOST).contains(&len) || !len.is_multiple_of(K64 as u64)
        || !start.checked_add(len).is_some_and(|end| end <= 1 << 32)
    { return None; }
    // Nonblocking: the caller holds the buffer table, which remapping also needs.
    let reading = crate::watch::title_memory_reading_now()?;
    let Cover::Run(section, offset) = cover(start as usize, len as usize) else { return None };
    if !shared_room(len) { return None; }
    let host = crate::host::host()?;
    STATS[3].fetch_update(Ordering::AcqRel, Ordering::Acquire, |bytes| {
        bytes.checked_add(len).filter(|&next| next <= CONSTANTS_MOST
            && next.saturating_add(STATS[1].load(Ordering::Relaxed)) <= most())
    }).ok()?;
    let placed = open_stretch(&host.device, section, offset, len).and_then(|(heap, view)| {
        let buffer = place(&host.device, &heap, 0, len)?;
        // SAFETY: a live placed buffer covering the registered range.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        Ok(Placed { buffer, heap, gpu, bias: 0, view: Some(view) })
    });
    match placed {
        Ok(placed) => {
            STATS[2].fetch_add(1, Ordering::Relaxed);
            Some((placed, reading))
        }
        Err(error) => {
            STATS[3].fetch_sub(len, Ordering::Relaxed);
            tracing::debug!(%error, start, len, "shared graphics buffer refused; using a copy");
            None
        }
    }
}

/// A section alias. The buffer and heap go first; a COM reference held
/// elsewhere may still pin it, in which case a later sweep retries unmapping.
pub(crate) struct OwnView(usize);
static LEFT_VIEWS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

impl Drop for OwnView {
    fn drop(&mut self) {
        LEFT_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).push(self.0);
        retry_views();
    }
}

pub(crate) fn retry_views() {
    LEFT_VIEWS.lock().unwrap_or_else(|e| e.into_inner()).retain(|&at| {
        // SAFETY: an owned alias no CPU user can access any more. Windows
        // refuses unmapping while a remaining host heap still pins it.
        unsafe { mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }) == 0 }
    });
}

pub(crate) fn open_stretch(device: &ID3D12Device, section: usize, offset: u64, bytes: u64)
    -> windows::core::Result<(ID3D12Heap, Arc<OwnView>)>
{
    // SAFETY: the mapping read guard keeps the runtime's section and its
    // committed pages unchanged until the caller publishes the buffer.
    let view = unsafe {
        mem::MapViewOfFile(section as _, mem::FILE_MAP_WRITE, (offset >> 32) as u32, offset as u32, bytes as usize)
    };
    if view.Value.is_null() { return Err(windows::core::Error::from_thread()); }
    let view = Arc::new(OwnView(view.Value as usize));
    let mut here = view.0;
    let end = here + bytes as usize;
    while here < end {
        // SAFETY: a plain query, which validates commitment before opening a heap.
        let mut info: mem::MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { mem::VirtualQuery(here as _, &mut info, size_of_val(&info)) } == 0
            || info.State != mem::MEM_COMMIT
        { return Err(windows::Win32::Foundation::E_INVALIDARG.into()); }
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= here { return Err(windows::Win32::Foundation::E_INVALIDARG.into()); }
        here = next;
    }
    let heap = open(device, From::Part(view.0, bytes as usize))?;
    Ok((heap, view))
}
