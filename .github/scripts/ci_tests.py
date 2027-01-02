"""Build or run one Build and Release test job from the repository root."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET


UNIT = "OptunaSharp.Tests"
INTEROP = UNIT + ".Interop"
STORAGE = UNIT + ".Storage"


def projects(suite):
    if suite == "satellite":
        # Keep discovering new satellites. PackageParity owns a separate workflow
        # and Interop builds its own child process.
        excluded = {INTEROP, INTEROP + ".ChildProcess", UNIT + ".PackageParity"}
        paths = [p for p in Path("test").glob(f"{UNIT}.*/*.csproj")
                 if p.parent.name not in excluded]
        priority = {STORAGE: 0, UNIT + ".Artifacts": 1, UNIT + ".Cli": 2}
        return sorted(paths, key=lambda p: (priority.get(p.stem, 3), p.name))
    name = UNIT if suite == "unit" else INTEROP
    return [Path("test") / name / f"{name}.csproj"]


def build(suite, frameworks):
    paths = projects(suite)
    args = ["dotnet", "build", "-c", "Release", "-p:NoWarn=" + os.environ["DOTNET_NOWARN"]]
    if len(frameworks) == 1:
        args += ["--framework", frameworks[0]]
    if suite != "satellite":
        subprocess.run([*args, paths[0]], check=True)
        return

    # One MSBuild graph so shared dependencies are restored and compiled once,
    # without concurrent builds writing the same obj/ directory.
    solution = ET.Element("Solution")
    for path in paths:
        ET.SubElement(solution, "Project", Path=path.resolve().as_posix())
    with tempfile.TemporaryDirectory() as directory:
        slnx = Path(directory) / "satellites.slnx"
        ET.ElementTree(solution).write(slnx, encoding="utf-8")
        # Referenced libraries outside this solution must inherit Release.
        subprocess.run([*args, slnx, "-p:ShouldUnsetParentConfigurationAndPlatform=false"],
                       check=True)


def partition(category, **groups):
    """First match wins. Each group excludes all prior matches, including for new tests."""
    remaining = f"({category})"
    parts = []
    for name, patterns in groups.items():
        include = "|".join(f"FullyQualifiedName~{p}" for p in patterns)
        parts.append((name, f"{remaining}&({include})"))
        remaining += "".join(f"&FullyQualifiedName!~{p}" for p in patterns)
    return [*parts, ("rest", remaining)]


def filters(suite, project, runner):
    if suite == "slow":
        # A single constrained hypervolume knowledge-gradient comparison
        # can take longer than all the integration cases together.
        return partition("TestCategory=Slow",
                         constrained=["Qhvkg_Constrained"],
                         knowledge=["Qhvkg_", "Qkg_"],
                         trajectories=["TpeSamplerParityTests"],
                         hypervolume=["BoTorchApiParityTests.Qehvi_", "BoTorchApiParityTests.Qnehvi_"],
                         integration=["BoTorchIntegrationParityTests"],
                         defaults=["DefaultQehvi_", "DefaultLogEi_", "ExplicitQnehvi_", "DefaultEhvi_"],
                         sampler=["BoTorchSamplerParityTests"],
                         api=["BoTorchApiParityTests"])
    if suite == "interop":
        if runner == "macOS":
            return [("main", "TestCategory!=Slow")]
        # Windows spends much longer flushing journals. Linux also runs
        # the database containers, BoTorch and the Python gRPC server.
        if runner == "Windows":
            return partition("TestCategory!=Slow", journal=["JournalStateParityTests.LargeJournal"],
                             storage=["Journal", "MixedFleet"],
                             sampling=["Pymoo", "AgeMoea2", "Gp"],
                             python=["PythonProcess", "FaqDocs", "Fanova", "GilAware", "Sqlite"])
        return partition("TestCategory!=Slow",
                         storage=["RdbInterop", "Grpc", "Sqlite", "StorageUrl", "Journal"],
                         sampling=["Pymoo", "AgeMoea2", "Fanova"],
                         gp=["Gp", "Hypervolume", "Qmc"],
                         bridge=["BoTorch", "BridgeSampler", "GilAware", "Cma"])

    ordinary = "TestCategory!=OpenBugs&TestCategory!=HighMemory&TestCategory!=Slow"
    if runner != "Windows":
        ordinary += "&TestCategory!=WindowsOnly"
    if suite == "unit":
        ordinary += "&TestCategory!=RequiresPython"
        if runner == "macOS":
            return [("main", ordinary)]
        storage = [".Storages.Journal", "Heartbeat"] if runner == "Windows" else [".Storages."]
        return partition(ordinary, storage=storage,
                         samplers=[".Samplers.", ".Gp.", "SamplerParallelRead"])
    if project.stem == STORAGE:
        # Linux runs live services. On Windows the time goes to SQLite and
        # the in-process gRPC and Redis simulation tests instead.
        if runner == "Linux":
            # Keep the simulated fleets separate from the live Redis cases.
            # Each relational provider gets a private Testcontainers session.
            # Outage tests create private servers and never touch the shared Redis.
            return partition(ordinary, simulation=["RedisSimulation", "Grpc"],
                             mysql=[".MySql"], outages=["RedisOutageTests"],
                             redis=["Redis", "StackExchangeBackendTests",
                                    "ServiceStackBackendTests", "CrossLibraryParityTests"])
        return partition(ordinary, concurrency=["SqliteStorageConcurrencyTests"],
                         grpc=["Grpc"], sqlite=["Sqlite"])
    if project.stem == UNIT + ".Artifacts":
        return partition(ordinary, transfers=["S3TransferTests"])
    return [("main", ordinary)]


@dataclass(frozen=True)
class Run:
    project: Path
    framework: str
    simd: str
    part: str
    expression: str

    @property
    def name(self):
        return f"{self.project.stem}-{self.framework}-simd-{self.simd}-{self.part}"


def plan(suite, frameworks, runner, simd, slow_unit):
    # A single macOS runner per suite serves both modes. Each process has
    # its own runtime settings, interpreter, TRX and crash diagnostics.
    modes = ("1", "0") if simd == "both" else (simd,)
    for project in projects(suite):
        parts = filters(suite, project, runner)
        if suite == "unit" and runner == "Linux" and slow_unit:
            parts.insert(0, ("slow", "TestCategory=Slow&TestCategory!=OpenBugs&TestCategory!=HighMemory"))
        for part, expression in parts:
            if suite == "slow":
                part = "slow-" + part
            for framework in frameworks:
                for mode in modes:
                    yield Run(project, framework, mode, part, expression)


def test(run, runner):
    results = Path("TestResults") / f"simd-{run.simd}" / run.name
    args = ["dotnet", "test", run.project, "-c", "Release", "--no-build", "-f", run.framework,
            "--environment", f"DOTNET_EnableHWIntrinsic={run.simd}",
            "--filter", run.expression, "--results-directory", results.resolve(), "--logger", "trx"]
    if runner == "Windows" and run.project.stem == UNIT:
        args += ["--blame-crash", "--blame-crash-dump-type", "mini"]
    args += ["--", "RunConfiguration.TreatNoTestsAsError=true"]
    print(f"Starting {run.name} ({run.expression})", flush=True)
    start = time.monotonic()
    env = os.environ.copy()
    if run.project.stem == INTEROP:
        # Avoid multiplying native thread pools by the number of interpreters.
        env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    result = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return result, time.monotonic() - start


def summarize(timings, elapsed):
    """Show elapsed time and the longest processes first in the Actions job summary."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary:
        return
    with open(summary, "a", encoding="utf-8") as out:
        print(f"### Tests completed in {elapsed:.1f} seconds\n", file=out)
        if "CI_BUILD_STARTED" in os.environ:
            total = time.time() - float(os.environ["CI_BUILD_STARTED"])
            print(f"Build and tests took **{total:.1f}s** (target < 300s).\n", file=out)
            if total >= 300:
                print(f"::warning::Build and tests took {total:.1f}s, over the five-minute budget")
        print("| Test host | Seconds | Result |\n|---|---:|---|", file=out)
        for seconds, name, status in sorted(timings, reverse=True):
            print(f"| `{name}` | {seconds:.1f} | {status} |", file=out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "test"])
    parser.add_argument("suite", choices=["unit", "satellite", "interop", "slow"])
    parser.add_argument("frameworks", nargs="+")
    parser.add_argument("--simd", choices=["0", "1", "both"])
    parser.add_argument("--slow-unit", action="store_true")
    args = parser.parse_args()
    # The Slow interop gate has always been net10.0 only.
    frameworks = ["net10.0"] if args.suite == "slow" else args.frameworks
    if args.action == "build":
        # Measure across the two Actions steps, including dependency setup.
        # A budget miss should still produce every result and diagnostic.
        if "GITHUB_ENV" in os.environ:
            with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as out:
                print(f"CI_BUILD_STARTED={time.time()}", file=out)
        build(args.suite, frameworks)
        return
    if args.simd is None:
        parser.error("test requires --simd")
    runner = os.environ["RUNNER_OS"]
    runs = list(plan(args.suite, frameworks, runner, args.simd, args.slow_unit))
    if not runs:
        parser.error("no test projects found")

    # Start the longest suites first. Wait for every exit status even if a
    # sibling failed, and keep the output of each dotnet invocation together.
    start = time.monotonic()
    timings = []
    failed = []
    # Each interop framework has five groups with independent interpreters
    # and private database containers. Let both frameworks start together.
    workers = {"unit": 4, "interop": 10, "satellite": 7, "slow": 9}
    with ThreadPoolExecutor(max_workers=workers[args.suite]) as pool:
        pending = {pool.submit(test, run, runner): run for run in runs}
        for future in as_completed(pending):
            run = pending[future]
            result, seconds = future.result()
            timings.append((seconds, run.name, "failed" if result.returncode else "passed"))
            print(f"::group::{run.name} ({seconds:.1f}s)", flush=True)
            sys.stdout.buffer.write(result.stdout + b"\n")
            print("::endgroup::", flush=True)
            if result.returncode:
                failed.append(run.name)
                print(f"::error::{run.name} failed (exit {result.returncode})")
    summarize(timings, time.monotonic() - start)
    if failed:
        raise SystemExit("Failed tests in " + ", ".join(failed))


if __name__ == "__main__":
    main()
