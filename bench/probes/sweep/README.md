# Seeded sampler sweep

Run the same studies against two Core builds on one machine. The 43 cases cover the 32 concrete Core samplers,
including separate runs for mixed spaces, wide spaces, single and multi-objective TPE, and scrambled QMC.
Every run starts with a new sampler and study. Arguments after `--` select individual cases.

The sweep uses seed 0 and in-memory storage. Most cases suggest six floats, and the wide cases suggest 40.
The two exhaustive samplers traverse a 10 × 10 × 10 integer grid. The SAASBO case uses a reduced budget of
16 warm-up iterations, 32 samples and 128 candidates. See [Program.cs](Program.cs) for each trial budget,
objective and sampler option.

```powershell
dotnet run -c Release -f net10.0 --project bench/probes/sweep
dotnet run -c Release -f net8.0 --project bench/probes/sweep -- grid brute tpe-mixed
```

The default run prints one SHA-256 fingerprint per case. It covers each trial's number, state, ordered parameter
names, typed values and objective values. Doubles keep their IEEE-754 bits. Timestamps, attributes, distributions
and serialized optimizer state are outside this comparison. Use the live Optuna tests for full-state checks.

Use `--stress` for 15 additional seed-97 cases. These maximize the last objective, include TPE with eight
and 40 coordinates, exercise LM-CMA with pruning, and keep a whole SMS-EMOA population on the Pareto front.
The stress fingerprint also covers stored optimizer chunks, generation numbers, indices and candidate slots.

```powershell
dotnet run -c Release -f net10.0 --project bench/probes/sweep -- --stress
```

## Compare with v1.2.0

Run from the repository root. This example builds the tag in a separate directory and copies just the probe
source into it. Use the release's default settings and the same runtime and OpenBLAS configuration for both
builds. The comparison covers the 43 standard studies and 15 stress studies.

```powershell
$scratch = New-Item -ItemType Directory -Path (Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString()))
$archive = Join-Path $scratch 'source.tar'
git archive -o $archive v1.2.0 -- src/OptunaSharp.Core Directory.Build.props global.json Open.snk NuGet.Config bench/common docs/website-src/images/optunasharp-icon.png
tar -xf $archive -C $scratch
$project = 'bench/probes/sweep'
$old = Join-Path $scratch $project
New-Item -ItemType Directory -Path $old | Out-Null
Copy-Item "$project/Program.cs","$project/sweep.csproj" -Destination $old

function Get-SamplerFingerprints($path) {
    dotnet build $path -f net10.0 -c Release -v:q | Out-Host
    if ($LASTEXITCODE) { throw "Could not build $path" }
    $rows = @(
        dotnet "$path/bin/Release/net10.0/sweep.dll"
        if ($LASTEXITCODE) { throw "Standard sweep failed for $path" }
        dotnet "$path/bin/Release/net10.0/sweep.dll" --stress
        if ($LASTEXITCODE) { throw "Stress sweep failed for $path" }
    ) | Where-Object { $_ -match ' trials=' } | ForEach-Object { ($_ -split ' opt_bytes=')[0] }
    if ($rows.Count -ne 58) { throw "Incomplete sweep for $path" }
    return $rows
}
$before = Get-SamplerFingerprints $old
$after = Get-SamplerFingerprints $project
Compare-Object $before $after -SyncWindow 0
```

An empty comparison means all trial fingerprints and counts matched. Repeat with
`$env:DOTNET_EnableHWIntrinsic='0'` in a fresh shell for the scalar paths.

## Measure performance

```powershell
dotnet run -c Release -f net10.0 --project bench/probes/sweep -- --bench random grid brute tpe nsga2 gp
```

`--bench` uses the [shared warm-up and measurement settings](../../README.md#protocol). Compare the medians of
the `measure` lines, verifying the same `fp` on every run. The timer and `opt_bytes` cover only `Study.Optimize`.
The shared harness's `alloc` also includes setup and fingerprinting. Alternate builds on the same CPUs and keep
other workloads off the benchmark cores when comparing elapsed times.
