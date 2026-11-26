//! Native synthetic benchmark, isolated from ordinary tests. The runner in
//! tools/benchmark-shared-memory.ps1 builds once and starts fresh processes
//! in alternating off/on order. No title files or shaders are used.

use super::*;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;
use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows_sys::Win32::System::Memory as mem;

const MIB: usize = 1 << 20;
const BYTES: usize = 174 * MIB;
const INITIAL: u32 = 0x1111_1111;
const PREFIX: &str = "SHARED_BENCH\t";

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    read: usize,
    update: usize,
    passes: u32,
    gpu_write: usize,
    declared_write: usize,
    buffers: usize,
}

const CASES: [Case; 11] = [
    Case {
        name: "unchanged_full_read",
        read: BYTES,
        update: 0,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_64k_update_64k",
        read: 64 << 10,
        update: 64 << 10,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_4m_update_64k",
        read: 4 * MIB,
        update: 64 << 10,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_all_update_64k",
        read: BYTES,
        update: 64 << 10,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_all_update_4m",
        read: BYTES,
        update: 4 * MIB,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_all_update_192k",
        read: BYTES,
        update: 192 << 10,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "read_all_update_all",
        read: BYTES,
        update: BYTES,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "reuse_4m_32_passes",
        read: 4 * MIB,
        update: 64 << 10,
        passes: 32,
        gpu_write: 0,
        declared_write: 0,
        buffers: 1,
    },
    Case {
        name: "gpu_write_64k",
        read: 4 * MIB,
        update: 64 << 10,
        passes: 1,
        gpu_write: 64 << 10,
        declared_write: 64 << 10,
        buffers: 1,
    },
    Case {
        name: "gpu_write_64k_declared_all",
        read: 4 * MIB,
        update: 64 << 10,
        passes: 1,
        gpu_write: 64 << 10,
        declared_write: BYTES,
        buffers: 1,
    },
    Case {
        name: "three_buffers_update_64k",
        read: BYTES,
        update: 64 << 10,
        passes: 1,
        gpu_write: 0,
        declared_write: 0,
        buffers: 3,
    },
];

struct Title {
    section: *mut c_void,
    at: *mut u32,
    bytes: usize,
    shadow: Arc<crate::shadow::Shadow>,
}

impl Title {
    fn new(bytes: usize) -> Self {
        // SAFETY: a page-file section owned by this benchmark. Explicit
        // low addresses are needed to exercise the real 32-bit eligibility.
        let section = unsafe {
            mem::CreateFileMappingW(
                windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE,
                std::ptr::null(),
                mem::PAGE_READWRITE | mem::SEC_RESERVE,
                0,
                bytes as u32,
                std::ptr::null(),
            )
        };
        assert!(!section.is_null(), "create synthetic physical memory");
        let at = (0x1000_0000..0xd000_0000usize)
            .step_by(256 * MIB)
            .find_map(|address| {
                // SAFETY: Windows refuses a view if the address is already used.
                let view = unsafe {
                    mem::MapViewOfFileEx(
                        section,
                        mem::FILE_MAP_WRITE,
                        0,
                        0,
                        bytes,
                        address as *const c_void,
                    )
                };
                (!view.Value.is_null()).then_some(view.Value.cast::<u32>())
            });
        let Some(at) = at else {
            // SAFETY: our handle, with no view made from it.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
            panic!("no free low-address space for the synthetic buffer");
        };
        let start = at as usize;
        {
            let _mapping = crate::watch::title_memory_remapping();
            crate::watch::title_memory_remapped(start, bytes);
            // SAFETY: commit and initialize this view before any GPU use.
            unsafe {
                assert_eq!(
                    mem::VirtualAlloc(at.cast(), bytes, mem::MEM_COMMIT, mem::PAGE_READWRITE),
                    at.cast()
                );
                std::slice::from_raw_parts_mut(at, bytes / 4).fill(INITIAL);
            }
            crate::inplace::title_memory_section(section as usize, bytes as u64, false);
            crate::inplace::title_memory_view(start, bytes, section as usize, 0);
        }
        crate::shadow::register(start, start as u64, bytes as u64);
        let shadow =
            crate::shadow::find(start as u64, bytes as u64).expect("registered benchmark buffer");
        Self {
            section,
            at,
            bytes,
            shadow,
        }
    }

    fn word(&self, offset: usize) -> u32 {
        // SAFETY: the caller uses word-aligned offsets inside committed
        // synthetic memory, only before submission or after its fence.
        unsafe { self.at.add(offset / 4).read_volatile() }
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        settle_now(WHY_SYNC);
        crate::shadow::unregister(self.at as usize, self.at as u64);
        let _mapping = crate::watch::title_memory_remapping();
        crate::watch::title_memory_remapped(self.at as usize, self.bytes);
        // SAFETY: all uses are finished; a shared Shadow owns a separate
        // view, which is released when the final reference is dropped.
        unsafe {
            mem::UnmapViewOfFile(mem::MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.at.cast(),
            });
            windows_sys::Win32::Foundation::CloseHandle(self.section);
        }
    }
}

struct Workload {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    output: ID3D12Resource,
    queries: ID3D12QueryHeap,
    back: ID3D12Resource,
    list: HostList,
    frequency: u64,
}

impl Workload {
    fn new(host: &Host) -> Self {
        const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=4,b0),UAV(u0),UAV(u1)"
cbuffer Config : register(b0) { uint chunks; uint salt; uint writeChunks; uint pad; }
RWByteAddressBuffer source : register(u0);
RWByteAddressBuffer output : register(u1);
[RootSignature(RS)] [numthreads(256,1,1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= chunks) return;
    uint4 v = source.Load4(id.x * 16);
    output.Store(id.x * 4, (v.x + v.y + v.z + v.w) ^ salt);
    if (id.x < writeChunks) source.Store4(id.x * 16, v + uint4(1,1,1,1));
}
"#;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        // SAFETY: the source and entry names live through compilation; the
        // resulting blob contains its root signature as well.
        let (root, pso, output) = unsafe {
            let result = D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                windows::core::s!("synthetic-shared-memory"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            );
            if let Err(error) = result {
                let message = errors.as_ref().map(|e| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        e.GetBufferPointer().cast::<u8>(),
                        e.GetBufferSize(),
                    ))
                });
                panic!("synthetic shader: {error}; {message:?}");
            }
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(
                code.GetBufferPointer().cast::<u8>(),
                code.GetBufferSize(),
            );
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, bytes).unwrap();
            let pso = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })
                .unwrap();
            let mut output: Option<ID3D12Resource> = None;
            host.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_DEFAULT,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: (BYTES / 4) as u64,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut output,
                )
                .unwrap();
            (root, pso, output.unwrap())
        };
        let mut queries: Option<ID3D12QueryHeap> = None;
        // SAFETY: a timestamp pair owned by this workload, reused only
        // after the preceding submission has completed.
        unsafe {
            host.device
                .CreateQueryHeap(
                    &D3D12_QUERY_HEAP_DESC {
                        Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                        Count: 2,
                        NodeMask: 0,
                    },
                    &mut queries,
                )
                .unwrap();
        }
        // SAFETY: the benchmark owns a live direct queue.
        let frequency = unsafe { host.queue.GetTimestampFrequency() }.expect("GPU timestamp frequency");
        assert_ne!(frequency, 0, "GPU timestamps are required");
        let list = host.new_list().unwrap();
        list.close();
        Self {
            root,
            pso,
            output,
            queries: queries.unwrap(),
            back: host.read_back_buffer(64).unwrap(),
            list,
            frequency,
        }
    }

    fn iteration(&self, host: &Host, titles: &[Title], case: Case, iteration: usize) -> [f64; 8] {
        let started = Instant::now();
        self.list.reset();
        let update = Instant::now();
        for (i, title) in titles.iter().enumerate() {
            if case.update > 0 {
                let value = INITIAL.wrapping_add((iteration + 1 + i * 4096) as u32);
                // SAFETY: the preceding iteration is settled. Real write
                // guards, if the copy path armed them, see these CPU stores.
                unsafe { std::slice::from_raw_parts_mut(title.at, case.update / 4).fill(value) };
            }
        }
        let update_ms = update.elapsed().as_secs_f64() * 1000.0;
        let expected: Vec<_> = titles
            .iter()
            .map(|t| {
                (
                    t.word(0),
                    t.word(case.read - 4),
                    (case.gpu_write > 0).then(|| t.word(case.gpu_write - 4)),
                )
            })
            .collect();
        let recording = Instant::now();
        for title in titles {
            title
                .shadow
                .refresh(&self.list, title.at as u64, case.read as u64);
            if case.declared_write > 0 {
                title
                    .shadow
                    .gpu_writes(&self.list, title.at as u64, case.declared_write as u64);
            }
        }
        let chunks = case.read / 16;
        // SAFETY: open list, live buffers, and all shader/copy ranges are
        // bounded by the case. The output returns to COMMON every iteration.
        unsafe {
            let list = &self.list.list;
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.ResourceBarrier(&[transition(
                &self.output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            for (i, title) in titles.iter().enumerate() {
                list.SetComputeRootUnorderedAccessView(1, title.shadow.gpu(title.at as u64));
                list.SetComputeRootUnorderedAccessView(2, self.output.GetGPUVirtualAddress());
                for pass in 0..case.passes {
                    let constants = [chunks as u32, pass, (case.gpu_write / 16) as u32, 0];
                    list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                    list.Dispatch(chunks.div_ceil(256) as u32, 1, 1);
                    if pass + 1 < case.passes {
                        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                    pResource: std::mem::transmute_copy(&self.output),
                                }),
                            },
                            ..Default::default()
                        }]);
                    }
                }
                list.ResourceBarrier(&[transition(
                    &self.output,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                list.CopyBufferRegion(&self.back, (i * 8) as u64, &self.output, 0, 4);
                list.CopyBufferRegion(
                    &self.back,
                    (i * 8 + 4) as u64,
                    &self.output,
                    ((chunks - 1) * 4) as u64,
                    4,
                );
                let next = if i + 1 == titles.len() {
                    D3D12_RESOURCE_STATE_COMMON
                } else {
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS
                };
                list.ResourceBarrier(&[transition(
                    &self.output,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                    next,
                )]);
            }
            list.EndQuery(&self.queries, D3D12_QUERY_TYPE_TIMESTAMP, 1);
            list.ResolveQueryData(
                &self.queries,
                D3D12_QUERY_TYPE_TIMESTAMP,
                0,
                2,
                &self.back,
                32,
            );
        }
        self.list.close();
        let recording_ms = recording.elapsed().as_secs_f64() * 1000.0;
        let before_cycles = thread_cycles();
        let preparing = Instant::now();
        let number = host.execute_own(&self.list);
        let preparing_ms = preparing.elapsed().as_secs_f64() * 1000.0;
        let preparing_cycles = thread_cycles() - before_cycles;
        assert_ne!(number, 0, "the benchmark requires late submissions");
        let waiting = Instant::now();
        settle_now(WHY_SYNC);
        let wait_ms = waiting.elapsed().as_secs_f64() * 1000.0;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the fence and copy-back are complete. The mapping is
        // read only inside this scope and then unmapped.
        let gpu_ms = unsafe {
            self.back.Map(0, None, Some(&mut mapped)).unwrap();
            let words = std::slice::from_raw_parts(mapped.cast::<u32>(), 16);
            for (i, title) in titles.iter().enumerate() {
                let (first, last, written_end) = expected[i];
                let sum = |value: u32| value.wrapping_mul(4) ^ (case.passes - 1);
                assert_eq!(
                    words[i * 2],
                    sum(first),
                    "{}: GPU read at buffer {i} start",
                    case.name
                );
                assert_eq!(
                    words[i * 2 + 1],
                    sum(last),
                    "{}: GPU read at buffer {i} end",
                    case.name
                );
                assert_eq!(
                    title.word(0),
                    first.wrapping_add(u32::from(case.gpu_write > 0)),
                    "GPU write-back at start"
                );
                if let Some(value) = written_end {
                    assert_eq!(
                        title.word(case.gpu_write - 4),
                        value.wrapping_add(1),
                        "GPU write-back at range end"
                    );
                }
            }
            let times = std::slice::from_raw_parts(mapped.add(32).cast::<u64>(), 2);
            assert!(times[0] > 0 && times[1] >= times[0], "valid GPU timestamps");
            let ms = (times[1] - times[0]) as f64 * 1000.0 / self.frequency as f64;
            self.back.Unmap(0, None);
            ms
        };
        [
            update_ms,
            recording_ms,
            preparing_ms,
            wait_ms,
            total_ms,
            gpu_ms,
            preparing_cycles as f64,
            number as f64,
        ]
    }
}

fn thread_cycles() -> u64 {
    let mut cycles = 0;
    // SAFETY: the pseudo-handle names this thread; the output is sized.
    assert_ne!(
        unsafe {
            windows_sys::Win32::System::WindowsProgramming::QueryThreadCycleTime(
                windows_sys::Win32::System::Threading::GetCurrentThread(),
                &mut cycles,
            )
        },
        0
    );
    cycles
}

fn memory(host: &Host) -> [u64; 8] {
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX,
    };
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: these Windows structures permit zero initialization.
    let (mut process, mut system): (PROCESS_MEMORY_COUNTERS_EX, MEMORYSTATUSEX) =
        unsafe { std::mem::zeroed() };
    process.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    system.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: our own process, with sized output structures.
    unsafe {
        assert_ne!(
            K32GetProcessMemoryInfo(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                (&mut process as *mut PROCESS_MEMORY_COUNTERS_EX).cast(),
                process.cb
            ),
            0
        );
        assert_ne!(GlobalMemoryStatusEx(&mut system), 0);
    }
    let [local, shared] = host.video_memory_groups().expect("DXGI memory accounting");
    [
        process.WorkingSetSize as u64,
        process.PrivateUsage as u64,
        local[1],
        shared[1],
        local[0],
        shared[0],
        system.ullAvailPhys,
        system.ullAvailPageFile,
    ]
}

fn say_memory(case: &str, phase: &str, values: [u64; 8]) {
    println!(
        "{PREFIX}memory\t{case}\t{phase}\t{}",
        values.map(|v| v.to_string()).join("\t")
    );
}

fn count(name: &str, default: usize, most: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| v.parse::<usize>().expect("numeric benchmark setting"))
        .unwrap_or(default)
        .min(most)
}

#[test]
#[ignore = "native timing; use tools/benchmark-shared-memory.ps1 in an MSVC developer shell"]
fn shared_constants_native_benchmark() {
    if cfg!(debug_assertions) {
        panic!("use the optimized --profile diag build");
    }
    let host = host().expect("native D3D12 device");
    assert!(
        host.adapter.as_ref().is_some_and(|adapter| {
            // SAFETY: a plain query of the live host adapter.
            unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0)
        }),
        "this benchmark requires a hardware adapter"
    );
    assert!(
        late() && !relay(),
        "set VICTORY_LATE_WAIT=3 and VICTORY_RELAY=0"
    );
    assert!(
        crate::shadow::cards() && host.card_ready(),
        "the copy baseline must use VRAM"
    );
    let samples = count("VICTORY_BENCH_SAMPLES", 21, 1000);
    let warmup = count("VICTORY_BENCH_WARMUP", 5, 200);
    assert!(samples >= 3);
    let filter = std::env::var("VICTORY_BENCH_CASE").ok();
    let workload = Workload::new(host);
    // Warm the same card-copy machinery in both modes before the baseline
    // memory snapshot. This buffer is below the shared-path size threshold.
    let prime = Title::new(2 * MIB);
    assert!(prime.shadow.carded());
    let prime_case = Case {
        read: 2 * MIB,
        update: 64 << 10,
        ..CASES[1]
    };
    for i in 0..3 {
        workload.iteration(host, std::slice::from_ref(&prime), prime_case, i);
    }
    workload.list.reset();
    workload.list.close();
    drop(prime);
    let desc = unsafe { host.adapter.as_ref().unwrap().GetDesc1() }.unwrap();
    let end = desc
        .Description
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(desc.Description.len());
    let adapter =
        String::from_utf16_lossy(&desc.Description[..end]).replace(['\t', '\r', '\n'], " ");
    println!(
        "{PREFIX}meta\t1\t{adapter}\t{}\t{BYTES}\t{samples}\t{warmup}\t{}\t{}\t{}",
        u8::from(crate::inplace::constants_on()),
        workload.frequency,
        u8::from(crate::shadow::refresh::on()),
        u8::from(crate::watch::streaming::on())
    );
    say_memory("process", "baseline", memory(host));
    let mut titles = vec![Title::new(BYTES)];
    let mut ran = 0;
    for case in CASES {
        if filter.as_ref().is_some_and(|wanted| wanted != case.name) {
            continue;
        }
        ran += 1;
        while titles.len() < case.buffers {
            titles.push(Title::new(BYTES));
        }
        let titles = &titles[..case.buffers];
        let shared = titles
            .iter()
            .filter(|t| t.shadow.in_place_facts().0)
            .count();
        let carded = titles.iter().filter(|t| t.shadow.carded()).count();
        let expected_shared = if crate::inplace::constants_on() {
            case.buffers.min(2)
        } else {
            0
        };
        assert_eq!(
            shared, expected_shared,
            "the configured shared path must really be selected"
        );
        assert_eq!(
            carded,
            case.buffers - expected_shared,
            "all fallbacks must really use VRAM"
        );
        println!(
            "{PREFIX}case\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{shared}\t{carded}",
            case.name,
            case.read,
            case.update,
            case.passes,
            case.gpu_write,
            case.declared_write,
            case.buffers
        );
        for i in 0..warmup {
            workload.iteration(host, titles, case, i);
        }
        crate::shadow::refresh::COPIES.store(0, Ordering::Relaxed);
        crate::shadow::refresh::BYTES.store(0, Ordering::Relaxed);
        crate::watch::streaming::BATCHES.store(0, Ordering::Relaxed);
        crate::watch::streaming::EXTRA_BLOCKS.store(0, Ordering::Relaxed);
        let mut peak = memory(host);
        say_memory(case.name, "steady", peak);
        for i in 0..samples {
            let sample = workload.iteration(host, titles, case, warmup + i);
            println!(
                "{PREFIX}sample\t{}\t{i}\t{}",
                case.name,
                sample.map(|v| format!("{v:.6}")).join("\t")
            );
            let now = memory(host);
            for j in 0..4 {
                peak[j] = peak[j].max(now[j]);
            }
            for j in 6..8 {
                peak[j] = peak[j].min(now[j]);
            }
        }
        say_memory(case.name, "sampled_peak", peak);
        println!(
            "{PREFIX}parallel\t{}\t{}\t{}",
            case.name,
            crate::shadow::refresh::COPIES.load(Ordering::Relaxed),
            crate::shadow::refresh::BYTES.load(Ordering::Relaxed)
        );
        println!(
            "{PREFIX}guard\t{}\t{}\t{}",
            case.name,
            crate::watch::streaming::BATCHES.load(Ordering::Relaxed),
            crate::watch::streaming::EXTRA_BLOCKS.load(Ordering::Relaxed)
        );
    }
    assert!(ran > 0, "unknown benchmark case filter");
    workload.list.reset();
    drop(titles);
    say_memory("process", "after_release", memory(host));
    if let Some(error) = host.log_messages() {
        panic!("D3D12 validation: {error}");
    }
}
