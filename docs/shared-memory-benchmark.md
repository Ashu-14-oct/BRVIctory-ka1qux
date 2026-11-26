# Shared constant-buffer benchmark

Measured on 2026-11-26 on the user's RX 7800 XT, Ryzen 5 7600 and 32 GB
Windows PC. The result supports keeping `VICTORY_PORT_CONSTANTS` **off by
default**. Sharing avoids substantial copying and private commit, but
buffers the GPU reads heavily can become much slower.

The benchmark uses generated physical pages and a small compute shader
written in this repository. It requires no game files. These timings are
not game frame times or a prediction of game FPS.

These measurements precede the parent merge through `5940d00`, which adds
cached section windows, more write-watch changes and an AVX2 build target.
They describe the registered-buffer path at the time of measurement.
Re-run the comparison before treating these timings as a baseline for
the merged code.

The parent then changed renderer bases in `9d7416e` (merged locally through
`05e4d50` on 2026-11-27). The benchmark harness and bounded sharing path
were adapted to that architecture, but the timing tables below still come
from the earlier renderer. The new copy-queue uploader replaces our older
texture worker; the launcher's current settings are in `scripts/play.ps1`.

## Method

The optimized `diag` test binary runs ten workloads with the option off
and on. Each workload uses a 174 MiB buffer; the final workload has three
of them alive. Both modes use the same buffer sizes, input pattern,
shader and output buffer. The off mode must select the existing VRAM copy
path. The on mode must select shared physical pages. Selection is asserted,
including the cap fallback: two buffers share 348 MiB, and the third stays
a VRAM copy because another 174 MiB would exceed the 512 MiB limit.

Three repetitions start six fresh processes in the order off/on, on/off,
off/on. Every workload has five warmup iterations followed by 21 measured
iterations per process: **63 samples per mode and workload, 1,260 measured
iterations in all**. Every iteration checks the first and last GPU output
words, plus both ends of any GPU-written range after its fence. All checks
passed. The repeated-read workload has 32 ordered dispatches; other cases
have one dispatch per buffer. The benchmark writes a result for each
16-byte source chunk so the reads cannot be optimized away.

The title's CPU writes actual mapped memory. The normal refresh, write
guard, VRAM upload, GPU write declaration and copy-back paths remain in
use. Each iteration settles before the CPU changes the next input. Late
submissions are enabled with `VICTORY_LATE_WAIT=3`; the relay, housekeeping
sweep, texture worker, card-awake shader and general card meter are disabled
to isolate this workload. The same small copied buffer primes the upload
machinery in both modes before the baseline memory snapshot.

- **Total** measures the CPU update, list recording, preparation/submission,
  GPU execution, waiting and copy-back. Correctness readback inspection and
  memory sampling happen after the total timer stops.
- **Prepare/submit** measures the call that prepares and submits the work
  without waiting for its completion. It includes normal driver submission
  overhead. Thread CPU cycle counts are recorded alongside wall time.
- **GPU workload** uses queue timestamps around the synthetic dispatches,
  output barriers and the small result copies. It excludes the copy path's
  separate upload/hash lists and copy-back. Those costs are in Total.
- Memory snapshots record process working set and private commit, DXGI
  local and nonlocal use/budgets, available RAM and available system commit.
  They are samples, not a continuous trace of the peak.

## Results

Times below are pooled medians in milliseconds. Each source buffer is
174 MiB; KiB/MiB denote binary units. Lower is faster.

| Workload | Total, off | Total, on | GPU workload, off | GPU workload, on |
|---|---:|---:|---:|---:|
| Read whole buffer, no CPU update | 0.520 | 6.520 | 0.402 | 6.370 |
| Read 64 KiB, update 64 KiB | 0.137 | 0.071 | 0.002 | 0.004 |
| Read 4 MiB, update 64 KiB | 0.141 | 0.230 | 0.005 | 0.148 |
| Read whole buffer, update 64 KiB | 0.589 | 6.521 | 0.403 | 6.370 |
| Read whole buffer, update 4 MiB | 1.647 | 6.601 | 0.398 | 6.377 |
| Read whole buffer, update whole buffer | 58.533 | 14.376 | 0.405 | 6.374 |
| Read 4 MiB 32 times, update 64 KiB | 0.315 | 4.187 | 0.141 | 4.020 |
| Read 4 MiB, update and GPU-write 64 KiB | 0.314 | 0.277 | 0.005 | 0.148 |
| Same writes, declare the entire buffer GPU-writable | 0.644 | 0.285 | 0.010 | 0.149 |
| Read all three buffers, update 64 KiB in each | 1.512 | 13.431 | 1.207 | 13.165 |

For the whole-buffer CPU update, median preparation/submission fell from
14.585 to 0.071 ms. The CPU update itself fell from 36.698 to 7.593 ms:
the copy path's write guards also have a cost. The total's 95th percentile
fell from 64.930 to 15.362 ms. For the 64 KiB update followed by a full
read, the total's 95th percentile rose from 0.924 to 6.686 ms.

The difference held across repetitions. The three per-process medians for
the whole-buffer update were 58.64/58.00/59.38 ms off and
14.11/14.34/14.75 ms on. For the small update/full read they were
0.590/0.572/0.601 ms off and 6.521/6.510/6.600 ms on.

For one buffer in the first workload, steady private commit was about
446.5 MiB off and 97.6 MiB on, a reduction of about **349 MiB**. Local GPU
use was 224.3 MiB off and 50.3 MiB on, a reduction of **174 MiB**. Nonlocal
GPU use was about 179.3 MiB in both modes. Process working set was about
399 MiB in both: the shared path maps an alias of the same physical pages,
so this counter must not be treated as unique physical memory used.
Private commit, working set and DXGI counters overlap; do not add them to
claim a total RAM saving. Later workloads include resources and driver
allocations retained from earlier workloads; raw snapshots preserve that
history.

## What to do with this result

The present size/address eligibility rule does not establish that sharing
a buffer will be faster. Prefer profiling the game's actual read, update
and write-back workload before enabling it. Large reads with small updates
favor a VRAM copy here. Broad CPU updates and broad write declarations
can favor sharing. A later optimization could use that measured behavior
to select which buffers to share; these synthetic results alone do not
justify changing the default or adding a universal threshold.

This is a serialized compute workload with contiguous reads. It does not
model the game's scattered constant loads, draw count, asynchronous CPU/GPU
overlap, streaming or near-full RAM and VRAM. The three-buffer workload
checks repeated work and fallback accounting; its 522 MiB of title pages
does not recreate the game's memory pressure. Clocks were not fixed, and
short cases include normal Windows scheduling and driver variation.

## CPU-copy optimization

A follow-up keeps shaders reading the existing VRAM copies and reduces
CPU preparation costs. Both new options are off by default:

- `VICTORY_GUARD_BATCH=1` recognizes three consecutive write faults from
  instructions within a 128-byte code window on one thread. It opens at
  most 16 consecutive guarded blocks (1 MiB) through the existing dirty
  journal and alias handling. It stops at gaps and armed snapshots, also
  checking snapshots at other aliases. Opened neighbours are conservatively
  marked dirty; their contents are never changed by the batching itself.
- `VICTORY_REFRESH_WORKERS=1` splits staging copies of at least 16 MiB
  across the existing worker pool and caller. Each disjoint chunk retains
  the usual sparse-page and copy-fault recovery. Every job finishes before
  the refresh marks dirty ranges or returns. Copies already running in a
  parallel batch decline the split, avoiding nested waits on a shadow's
  copied-page lock. The GPU buffer and its binding stay the same.

The source now includes an additional 192 KiB update workload, which ends
just after guard batching begins, to check the cost of opening neighbours
that are not subsequently written. The original sharing results above
remain the ten-workload run; the follow-up uses eleven workloads.

The combined `CpuMemory` comparison ran three alternating repetitions,
five warmups and 21 samples: **1,386 measured iterations**, all with the
output and write-back checks passing. Sharing was off in both modes; every
buffer was confirmed to use VRAM. Pooled median times in milliseconds:

| Workload | Total, baseline | Total, optimized | GPU, baseline | GPU, optimized |
|---|---:|---:|---:|---:|
| Read whole buffer, update whole buffer | 58.284 | 50.671 | 0.403 | 0.402 |
| Read whole buffer, update 4 MiB | 1.623 | 1.537 | 0.396 | 0.396 |
| Read whole buffer, update 64 KiB | 0.582 | 0.581 | 0.400 | 0.400 |
| Read whole buffer, update 192 KiB | 0.601 | 0.677 | 0.400 | 0.399 |
| Read 4 MiB 32 times, update 64 KiB | 0.299 | 0.299 | 0.139 | 0.139 |

For the full-buffer update, median CPU update time fell from 36.571 to
30.722 ms, and preparation/submission from 14.503 to 13.040 ms. Total
latency improved by about **13%**, with its 95th percentile falling from
61.826 to 54.603 ms. This preserves the VRAM read performance that direct
sharing gave up. It does not remove the staging or GPU allocations:
private commit stayed around 446.5 to 446.8 MiB and local GPU use around
224.3 MiB in the first workload.

There is a measured regression for the 192 KiB update: about 0.08 ms,
because the coarser dirty tracking refreshes and uploads extra blocks.
The small cases also include Windows scheduling variation. These options
therefore remain opt-in pending a game workload comparison. This is a
CPU-copy improvement, with no measured game FPS claim.

The follow-up data is in
`target/shared-memory-benchmark/20261126T135809Z/`. Its `activity.csv`
confirms that each optimized process performed 21 parallel full-buffer
refreshes and 3,654 guard batches during that measured workload. The raw
logs retain the counters as well as individual timings.

Reproduce the combined comparison, or isolate either option:

```powershell
tools\benchmark-shared-memory.ps1 -Comparison CpuMemory
tools\benchmark-shared-memory.ps1 -Comparison GuardBatch
tools\benchmark-shared-memory.ps1 -Comparison RefreshWorkers
```

For a future game comparison, keep `VICTORY_PORT_CONSTANTS=0` and set
`VICTORY_GUARD_BATCH=1` and `VICTORY_REFRESH_WORKERS=1`. Compare the same
save and scene with both new options at 0, checking frame times and the
picture. Game files are not required for the synthetic commands above.

## Reproduce

From an x64 MSVC developer PowerShell with the existing E: Rust toolchain
on PATH, run:

```powershell
tools\benchmark-shared-memory.ps1
```

The runner builds the optimized GPU test binary offline, clears inherited
`VICTORY_*` settings for its child processes, alternates the modes, restores
the caller's settings, and writes timestamped results under
`target/shared-memory-benchmark/`. It installs nothing. For a shorter run:

```powershell
tools\benchmark-shared-memory.ps1 -Repetitions 1 -Samples 5 -Warmup 2 `
    -Case read_all_update_all
```

`-TestExecutable <path>` reuses an already-built optimized test binary.
The benchmark is ignored by normal `cargo test` runs. Its source is
[constants_bench.rs](../crates/victory-gpu/src/host/constants_bench.rs), and
the runner is [benchmark-shared-memory.ps1](../tools/benchmark-shared-memory.ps1).

The reported run is in the local, ignored directory
`target/shared-memory-benchmark/20261126T132911Z/`: `samples.csv` contains
individual timings; `summary.csv` contains pooled medians and 95th
percentiles; `runs.csv` contains per-process medians; `memory.csv` contains
snapshots; `cases.csv` confirms path selection; and `metadata.json` plus
the six logs record the adapter, settings and workload. Its base revision
was `6a7e871d433b7af3836666ebb0c935dbb1f3cf62` with the ongoing local changes.
