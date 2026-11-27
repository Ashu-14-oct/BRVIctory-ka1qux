//! Keep the Series X scene at native 1080p, but lay out the interface at its
//! 3840x2160 design size on the title's second display plane. The existing
//! presenter scales that plane to the scene, including fixed-pixel menus.
//!
//! Adapted for 1080p from UwUCammie/VIctory-7900XTX e55673a0 (PR #295),
//! whose separate interface mode was tested at 720p. Opt-in with
//! `VICTORY_UI_PLANE=1`, `VICTORY_OUTPUT=1920x1080`, and the plane compositor.

use std::ffi::OsStr;

use super::{OUTPUT, Site};

pub(super) fn requested(
    output: (u32, u32),
    setting: Option<&OsStr>,
    planes: Option<&OsStr>,
) -> bool {
    output == (1920, 1080) && setting == Some(OsStr::new("1")) && planes != Some(OsStr::new("0"))
}

// The title's display initializer already has a larger pool for a 1080p scene
// and 4K interface (the Series S display configuration). Keep the Series X
// renderer, using that pool size for its two pairs of SDR display buffers.
const SINGLE_POOL: [u8; 4] = (64u32 << 20).to_le_bytes();
const SPLIT_POOL: [u8; 4] = (82u32 << 20).to_le_bytes();
const POOL: Site = Site {
    at: 0x247ad4b,
    what: "separate interface plane display pool",
    bytes: &SINGLE_POOL,
};

fn output_code() -> Vec<u8> {
    // RSI holds the video settings. Write the two sizes and enable the
    // existing uiOverlay path before the title initializes its display.
    let mut prefix = vec![0x48, 0x8d, 0x8e]; // lea rcx, [rsi + uiOverlay]
    prefix.extend(0x1e8u32.to_le_bytes());
    prefix.extend([0x48, 0xb8]); // mov rax, packed scene size
    prefix.extend(1920u32.to_le_bytes());
    prefix.extend(1080u32.to_le_bytes());
    prefix.extend([0x48, 0x89, 0x41, 0x1c]); // resolutionFullscreen = rax
    prefix.extend([0x48, 0x8d, 0x14, 0x00]); // lea rdx, [rax + rax]: 3840x2160
    prefix.extend([0x48, 0x89, 0x51, 0x04]); // uiResolution = rdx
    prefix.extend([0xc6, 0x01, 0x01]); // uiOverlay = true
    prefix.extend([0x8b, 0x79, 0x20]); // edi = scene height; eax is its width
    // Keep the original height comparison, screen setter and renderer
    // notification, including the old height load, at their original addresses.
    let mut code = OUTPUT.bytes.to_vec();
    code[..prefix.len()].copy_from_slice(&prefix);
    code
}

#[cfg(windows)]
pub(super) unsafe fn apply(base: usize, size: usize) -> super::Patched {
    let output = output_code();
    let pool_check = super::pool_check_code();
    // The output, larger pool, and unused-pool check are one dependent change.
    // SAFETY: the caller supplies a mapped image before title execution.
    unsafe {
        super::write_group(
            base,
            size,
            &[
                (&super::POOL_CHECK, &pool_check),
                (&POOL, &SPLIT_POOL),
                (&OUTPUT, &output),
            ],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_an_explicit_1080p_override_and_the_compositor() {
        let on = Some(OsStr::new("1"));
        let off = Some(OsStr::new("0"));
        assert!(requested((1920, 1080), on, None));
        assert!(requested((1920, 1080), on, on));
        assert!(!requested((1920, 1080), on, off));
        assert!(!requested((1920, 1080), None, on));
        assert!(!requested((1920, 1080), off, on));
        for output in [(1280, 720), (2560, 1440), (3840, 2160)] {
            assert!(!requested(output, on, on));
        }
    }

    #[test]
    fn separates_interface_size_without_moving_the_titles_control_flow() {
        let code = output_code();
        let scene = u64::from_le_bytes(code[9..17].try_into().unwrap());
        let unpack = |s: u64| (s as u32, (s >> 32) as u32);
        assert_eq!(unpack(scene), (1920, 1080));
        assert_eq!(unpack(2 * scene), (3840, 2160));
        assert_eq!(
            &code[21..25],
            &[0x48, 0x8d, 0x14, 0x00],
            "double the packed size"
        );
        assert_eq!(code.len(), OUTPUT.bytes.len());
        assert_eq!(
            code[35..],
            OUTPUT.bytes[35..],
            "keep the height load and both original calls"
        );
        let pairs_bytes = 2 * (1920u32 * 1080 + 3840 * 2160) * 4;
        assert_eq!(POOL.bytes, &SINGLE_POOL);
        assert!(pairs_bytes + (2 << 20) <= u32::from_le_bytes(SPLIT_POOL));
        assert!(pairs_bytes > u32::from_le_bytes(SINGLE_POOL));
    }

    #[cfg(windows)]
    #[test]
    fn native_code_writes_both_sizes_and_notifies_only_on_a_height_change() {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
            VirtualFree, VirtualProtect,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;

        // Replace the two title calls with small local stubs that record their
        // arguments. Execute the emitted code with the Windows x64 calling
        // convention, retaining its real conditional branches and register use.
        fn rip(code: &mut [u8], next: usize, target: usize) {
            let relative = (target as i32 - next as i32).to_le_bytes();
            code[next - 4..next].copy_from_slice(&relative);
        }
        const BODY: usize = 10;
        const SETTER: usize = 0x100;
        const NOTIFY: usize = 0x140;
        const DATA: usize = 0x1000;
        // SAFETY: private memory holds our code and writable counters. All
        // indirect calls finish before it is freed; no title code is executed.
        unsafe {
            let memory = VirtualAlloc(
                std::ptr::null(),
                0x2000,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            ) as *mut u8;
            assert!(!memory.is_null());
            let mut code = vec![0; 0x1000];
            // Save nonvolatile RSI/RDI/RBP, set RSI to the settings argument,
            // and provide aligned shadow space for the original two calls.
            code[..BODY]
                .copy_from_slice(&[0x56, 0x57, 0x55, 0x48, 0x89, 0xce, 0x48, 0x83, 0xec, 0x20]);
            let body = output_code();
            code[BODY..BODY + body.len()].copy_from_slice(&body);
            rip(&mut code, BODY + 41, DATA); // previous screen height
            rip(&mut code, BODY + 50, SETTER);
            rip(&mut code, BODY + 61, NOTIFY);
            code[BODY + 61..BODY + 69]
                .copy_from_slice(&[0x48, 0x83, 0xc4, 0x20, 0x5d, 0x5f, 0x5e, 0xc3]);
            // Capture ECX/EDX (width/height), increment the setter's count.
            let setter = [
                0x89, 0x0d, 0, 0, 0, 0, 0x89, 0x15, 0, 0, 0, 0, 0xff, 0x05, 0, 0, 0, 0, 0xc3,
            ];
            code[SETTER..SETTER + setter.len()].copy_from_slice(&setter);
            rip(&mut code, SETTER + 6, DATA + 4);
            rip(&mut code, SETTER + 12, DATA + 8);
            rip(&mut code, SETTER + 18, DATA + 12);
            // Capture CL (height-change flag), increment the notify count.
            let notify = [0x88, 0x0d, 0, 0, 0, 0, 0xff, 0x05, 0, 0, 0, 0, 0xc3];
            code[NOTIFY..NOTIFY + notify.len()].copy_from_slice(&notify);
            rip(&mut code, NOTIFY + 6, DATA + 16);
            rip(&mut code, NOTIFY + 12, DATA + 20);
            std::ptr::copy_nonoverlapping(code.as_ptr(), memory, code.len());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(memory.cast(), 0x1000, PAGE_EXECUTE_READ, &mut old),
                0
            );
            assert_ne!(
                FlushInstructionCache(GetCurrentProcess(), memory.cast(), code.len()),
                0
            );
            let run: unsafe extern "system" fn(*mut u8) = std::mem::transmute(memory);
            for (height, notifications) in [(1080u32, 0u32), (2160, 1)] {
                std::ptr::write_bytes(memory.add(DATA), 0, 24);
                memory.add(DATA).cast::<u32>().write(height);
                let mut video = [0xaa; 0x220];
                run(video.as_mut_ptr());
                let mut expected = [0xaa; 0x220];
                expected[0x1e8] = 1;
                for (at, value) in [
                    (0x1ec, 3840u32),
                    (0x1f0, 2160),
                    (0x204, 1920),
                    (0x208, 1080),
                ] {
                    expected[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
                assert_eq!(
                    video, expected,
                    "only the output and interface settings change"
                );
                let read = |at| memory.add(DATA + at).cast::<u32>().read();
                assert_eq!((read(4), read(8), read(12)), (1920, 1080, 1));
                assert_eq!(read(20), notifications);
                assert_eq!(
                    read(16),
                    notifications,
                    "the notify flag is true when called"
                );
            }
            VirtualFree(memory.cast(), 0, MEM_RELEASE);
        }
    }
}
