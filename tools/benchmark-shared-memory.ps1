# Run from an x64 MSVC developer shell with cargo on PATH. All workloads use
# generated memory and a small shader compiled from source in this repository.
[CmdletBinding()]
param(
    [ValidateRange(1, 10)][int]$Repetitions = 3,
    [ValidateRange(3, 1000)][int]$Samples = 21,
    [ValidateRange(0, 200)][int]$Warmup = 5,
    [ValidateSet('SharedMemory', 'RefreshWorkers', 'GuardBatch', 'CpuMemory')][string]$Comparison = 'SharedMemory',
    [string]$Case = '',
    [string]$TestExecutable = ''
)

$ErrorActionPreference = 'Stop'
$victoryRoot = Split-Path -Parent $PSScriptRoot
$victoryOutput = Join-Path $victoryRoot ('target\shared-memory-benchmark\' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'))
New-Item -ItemType Directory -Path $victoryOutput -Force | Out-Null
$victoryCulture = [Globalization.CultureInfo]::InvariantCulture
$victoryTestName = 'host::constants_bench::shared_constants_native_benchmark'

function Get-Number([string]$Value) {
    [double]::Parse($Value, $victoryCulture)
}

function Get-Quantile([double[]]$Values, [double]$Fraction) {
    $ordered = @($Values | Sort-Object)
    if ($ordered.Count -eq 0) { throw 'An empty benchmark distribution cannot be summarized.' }
    $index = ($ordered.Count - 1) * $Fraction
    $low = [int][Math]::Floor($index)
    $high = [int][Math]::Ceiling($index)
    [double]$ordered[$low] + ([double]$ordered[$high] - [double]$ordered[$low]) * ($index - $low)
}

Push-Location $victoryRoot
try {
    if ([string]::IsNullOrEmpty($TestExecutable)) {
        Write-Host 'Building the optimized synthetic benchmark...'
        $buildArguments = @('test', '-p', 'victory-gpu', '--profile', 'diag', '--locked', '--offline',
            '--all-features', '--jobs', '4', '--no-run', '--message-format=json')
        # Windows PowerShell represents native stderr as ErrorRecords even
        # when the program succeeds. Use its exit code as the failure test.
        try {
            $ErrorActionPreference = 'Continue'
            $buildLines = @(& cargo @buildArguments 2> (Join-Path $victoryOutput 'build.log'))
            $buildExit = $LASTEXITCODE
        }
        finally { $ErrorActionPreference = 'Stop' }
        if ($buildExit -ne 0) {
            Get-Content -LiteralPath (Join-Path $victoryOutput 'build.log')
            throw 'The optimized benchmark did not build.'
        }
        foreach ($line in $buildLines) {
            $artifact = $line | ConvertFrom-Json
            if ($artifact.reason -eq 'compiler-artifact' -and $artifact.target.name -eq 'victory_gpu' -and
                $artifact.profile.test -and $artifact.executable) {
                $TestExecutable = $artifact.executable
            }
        }
        if ([string]::IsNullOrEmpty($TestExecutable)) { throw 'Cargo did not report a GPU test executable.' }
    }
    $TestExecutable = (Resolve-Path -LiteralPath $TestExecutable).ProviderPath
    $executableHash = (Get-FileHash -LiteralPath $TestExecutable -Algorithm SHA256).Hash
    $savedEnvironment = @{}
    foreach ($entry in Get-ChildItem Env:VICTORY_*) { $savedEnvironment[$entry.Name] = $entry.Value }
    $rows = [Collections.Generic.List[object]]::new()
    $memoryRows = [Collections.Generic.List[object]]::new()
    $caseRows = [Collections.Generic.List[object]]::new()
    $activityRows = [Collections.Generic.List[object]]::new()
    $metadata = [Collections.Generic.List[object]]::new()
    try {
        # OnceLock settings are fixed for a process, so each mode gets a
        # fresh process with an explicit environment and the same workload.
        foreach ($entry in @(Get-ChildItem Env:VICTORY_*)) {
            [Environment]::SetEnvironmentVariable($entry.Name, $null, 'Process')
        }
        $settings = @{
            VICTORY_LATE_WAIT = '3'; VICTORY_RELAY = '0'; VICTORY_SWEEP = '0'
            VICTORY_HEAP_WORKER = '0'; VICTORY_CARD_AWAKE = '0'; VICTORY_CARD_METER = '0'
            VICTORY_BENCH_SAMPLES = [string]$Samples; VICTORY_BENCH_WARMUP = [string]$Warmup
        }
        if ($Case) { $settings.VICTORY_BENCH_CASE = $Case }
        foreach ($key in $settings.Keys) { [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process') }
        for ($repetition = 1; $repetition -le $Repetitions; $repetition++) {
            $modes = if ($repetition % 2 -eq 1) { @('off', 'on') } else { @('on', 'off') }
            foreach ($mode in $modes) {
                $enabled = if ($mode -eq 'on') { '1' } else { '0' }
                $shared = if ($Comparison -eq 'SharedMemory') { $enabled } else { '0' }
                $refresh = if ($Comparison -in @('RefreshWorkers', 'CpuMemory')) { $enabled } else { '0' }
                $guard = if ($Comparison -in @('GuardBatch', 'CpuMemory')) { $enabled } else { '0' }
                [Environment]::SetEnvironmentVariable('VICTORY_PORT_CONSTANTS', $shared, 'Process')
                [Environment]::SetEnvironmentVariable('VICTORY_REFRESH_WORKERS', $refresh, 'Process')
                [Environment]::SetEnvironmentVariable('VICTORY_GUARD_BATCH', $guard, 'Process')
                Write-Host "Run $repetition of $Repetitions, $Comparison $mode..."
                $log = Join-Path $victoryOutput ("run-{0}-{1}.log" -f $repetition, $mode)
                try {
                    $ErrorActionPreference = 'Continue'
                    & $TestExecutable --ignored --exact $victoryTestName --nocapture --test-threads=1 > $log 2>&1
                    $runExit = $LASTEXITCODE
                }
                finally { $ErrorActionPreference = 'Stop' }
                if ($runExit -ne 0) {
                    Get-Content -LiteralPath $log | Select-Object -Last 40
                    throw "Benchmark $mode failed; see $log"
                }
                $before = $rows.Count
                foreach ($line in Get-Content -LiteralPath $log) {
                    $start = $line.IndexOf("SHARED_BENCH`t", [StringComparison]::Ordinal)
                    if ($start -lt 0) { continue }
                    $fields = $line.Substring($start).Split("`t")
                    switch ($fields[1]) {
                        'meta' {
                            if ($fields[2] -ne '1') { throw 'Unsupported benchmark output version.' }
                            if ([int]$fields[4] -ne [int]$shared) { throw 'The requested shared-memory mode was not applied.' }
                            if ($Comparison -ne 'SharedMemory' -and $fields.Length -lt 10) { throw 'This test binary predates the refresh-worker benchmark.' }
                            if ($Comparison -in @('GuardBatch', 'CpuMemory') -and $fields.Length -lt 11) { throw 'This test binary predates the guard-batch benchmark.' }
                            $observedRefresh = if ($fields.Length -ge 10) { [int]$fields[9] } else { 0 }
                            if ($observedRefresh -ne [int]$refresh) { throw 'The requested refresh-worker mode was not applied.' }
                            $observedGuard = if ($fields.Length -ge 11) { [int]$fields[10] } else { 0 }
                            if ($observedGuard -ne [int]$guard) { throw 'The requested guard-batch mode was not applied.' }
                            $metadata.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Adapter = $fields[3]
                                BufferBytes = [long]$fields[5]; Samples = [int]$fields[6]
                                Warmup = [int]$fields[7]; TimestampFrequency = [long]$fields[8]
                                RefreshWorkers = $observedRefresh
                                GuardBatch = $observedGuard
                            })
                        }
                        'case' {
                            $caseRows.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Case = $fields[2]
                                ReadBytes = [long]$fields[3]; UpdateBytes = [long]$fields[4]
                                ReadPasses = [int]$fields[5]; GpuWriteBytes = [long]$fields[6]
                                DeclaredWriteBytes = [long]$fields[7]; Buffers = [int]$fields[8]
                                SharedBuffers = [int]$fields[9]; VramBuffers = [int]$fields[10]
                            })
                        }
                        'sample' {
                            $rows.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Case = $fields[2]; Iteration = [int]$fields[3]
                                UpdateMs = Get-Number $fields[4]; RecordMs = Get-Number $fields[5]
                                PrepareSubmitMs = Get-Number $fields[6]; WaitLandMs = Get-Number $fields[7]
                                TotalMs = Get-Number $fields[8]; GpuWorkMs = Get-Number $fields[9]
                                PrepareThreadCycles = Get-Number $fields[10]
                            })
                        }
                        'memory' {
                            $memoryRows.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Case = $fields[2]; Phase = $fields[3]
                                WorkingSetBytes = [long]$fields[4]; PrivateBytes = [long]$fields[5]
                                LocalGpuBytes = [long]$fields[6]; SharedGpuBytes = [long]$fields[7]
                                LocalBudgetBytes = [long]$fields[8]; SharedBudgetBytes = [long]$fields[9]
                                AvailableRamBytes = [long]$fields[10]; AvailableCommitBytes = [long]$fields[11]
                            })
                        }
                        'parallel' {
                            $activityRows.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Case = $fields[2]
                                Kind = 'ParallelRefresh'; Count = [long]$fields[3]
                                Amount = [long]$fields[4]; Unit = 'bytes'
                            })
                        }
                        'guard' {
                            $activityRows.Add([pscustomobject]@{
                                Repetition = $repetition; Mode = $mode; Case = $fields[2]
                                Kind = 'GuardBatch'; Count = [long]$fields[3]
                                Amount = [long]$fields[4]; Unit = 'extra_blocks'
                            })
                        }
                    }
                }
                if ($rows.Count -eq $before) { throw 'The benchmark ran without producing samples.' }
                # Save completed runs immediately, including if a later run fails.
                $rows | Export-Csv -LiteralPath (Join-Path $victoryOutput 'samples.csv') -NoTypeInformation
                $memoryRows | Export-Csv -LiteralPath (Join-Path $victoryOutput 'memory.csv') -NoTypeInformation
                $caseRows | Export-Csv -LiteralPath (Join-Path $victoryOutput 'cases.csv') -NoTypeInformation
                if ($activityRows.Count -gt 0) { $activityRows | Export-Csv -LiteralPath (Join-Path $victoryOutput 'activity.csv') -NoTypeInformation }
            }
        }
    }
    finally {
        foreach ($entry in @(Get-ChildItem Env:VICTORY_*)) { [Environment]::SetEnvironmentVariable($entry.Name, $null, 'Process') }
        foreach ($key in $savedEnvironment.Keys) { [Environment]::SetEnvironmentVariable($key, $savedEnvironment[$key], 'Process') }
    }
    $summary = foreach ($group in $rows | Group-Object Case, Mode) {
        $first = $group.Group[0]
        [pscustomobject]@{
            Case = $first.Case; Mode = $first.Mode; Samples = $group.Count
            TotalMedianMs = Get-Quantile @($group.Group.TotalMs) 0.5
            TotalP95Ms = Get-Quantile @($group.Group.TotalMs) 0.95
            PrepareMedianMs = Get-Quantile @($group.Group.PrepareSubmitMs) 0.5
            RecordMedianMs = Get-Quantile @($group.Group.RecordMs) 0.5
            UpdateMedianMs = Get-Quantile @($group.Group.UpdateMs) 0.5
            WaitLandMedianMs = Get-Quantile @($group.Group.WaitLandMs) 0.5
            GpuMedianMs = Get-Quantile @($group.Group.GpuWorkMs) 0.5
            GpuP95Ms = Get-Quantile @($group.Group.GpuWorkMs) 0.95
            PrepareMedianThreadCycles = Get-Quantile @($group.Group.PrepareThreadCycles) 0.5
        }
    }
    $summary | Export-Csv -LiteralPath (Join-Path $victoryOutput 'summary.csv') -NoTypeInformation
    $runSummary = foreach ($group in $rows | Group-Object Repetition, Case, Mode) {
        $first = $group.Group[0]
        [pscustomobject]@{
            Repetition = $first.Repetition; Case = $first.Case; Mode = $first.Mode
            TotalMedianMs = Get-Quantile @($group.Group.TotalMs) 0.5
            GpuMedianMs = Get-Quantile @($group.Group.GpuWorkMs) 0.5
            PrepareMedianMs = Get-Quantile @($group.Group.PrepareSubmitMs) 0.5
        }
    }
    $runSummary | Export-Csv -LiteralPath (Join-Path $victoryOutput 'runs.csv') -NoTypeInformation
    $revision = (& git rev-parse HEAD).Trim()
    [pscustomobject]@{
        StartedUtc = Split-Path -Leaf $victoryOutput; Revision = $revision
        WorkingTreeChanged = [bool](& git status --porcelain)
        Processor = $env:PROCESSOR_IDENTIFIER; LogicalProcessors = $env:NUMBER_OF_PROCESSORS
        PowerShell = $PSVersionTable.PSVersion.ToString(); TestExecutable = $TestExecutable
        TestExecutableSha256 = $executableHash
        Repetitions = $Repetitions; Comparison = $Comparison; Settings = $settings; Runs = @($metadata.ToArray())
    } | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $victoryOutput 'metadata.json') -Encoding UTF8
    $summary | Format-Table Case, Mode, TotalMedianMs, PrepareMedianMs, GpuMedianMs -AutoSize
    Write-Host "Results: $victoryOutput"
}
finally {
    Pop-Location
}
