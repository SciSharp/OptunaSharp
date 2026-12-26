# Command-line tool

**`OptunaSharp.Cli`** exposes the `optunasharp` command for creating and inspecting studies and
coordinating ask/tell optimization from scripts or another process. It is a .NET global tool,
not a Python wrapper. The tool targets .NET 8 and .NET 10 and opens SQLite, PostgreSQL, MySQL, Redis and
journal files.

```bash
dotnet tool install --global OptunaSharp.Cli
optunasharp --help
```

A machine without the .NET SDK can run the [portable binary](#portable-binary) instead: the same
tool as one self-contained file.

From a source checkout, the equivalent development entry point is:

```bash
dotnet run --project src/OptunaSharp.Cli/OptunaSharp.Cli.csproj -f net8.0 -- --help
```

## Portable binary

Releases after 1.0.0 carry one self-contained executable per platform on their
[GitHub release](https://github.com/SciSharp/OptunaSharp/releases/latest). It holds the .NET runtime
and everything else the tool uses, so the machine needs no .NET installation: extract it into a
folder on your `PATH` and run it. Its commands and output are those of the .NET tool.

Linux and macOS:

```bash
rid="$(uname -s | sed 's/Linux/linux/; s/Darwin/osx/')-$(uname -m | sed 's/x86_64/x64/; s/aarch64/arm64/')"
mkdir -p ~/.local/bin
curl -fsSL "https://github.com/SciSharp/OptunaSharp/releases/latest/download/optunasharp-$rid.tar.gz" | tar -xz -C ~/.local/bin
optunasharp --version
```

On Alpine, set `rid` to `linux-musl-x64` or `linux-musl-arm64`. If `~/.local/bin` is not on your `PATH`,
add it, or extract into `/usr/local/bin` with `sudo`.

Windows (PowerShell):

```powershell
$arch = if ($env:PROCESSOR_ARCHITECTURE -eq 'ARM64') { 'arm64' } else { 'x64' }
$dir = "$env:LOCALAPPDATA\Programs\optunasharp"
curl.exe -fsSL -o "$env:TEMP\optunasharp.zip" "https://github.com/SciSharp/OptunaSharp/releases/latest/download/optunasharp-win-$arch.zip"
Expand-Archive "$env:TEMP\optunasharp.zip" -DestinationPath $dir -Force
[Environment]::SetEnvironmentVariable('Path', [Environment]::GetEnvironmentVariable('Path', 'User') + ";$dir", 'User')
```

Open a new terminal for the changed `PATH`, then run `optunasharp --version`.

| Platform | Release asset |
|---|---|
| Linux x64, arm64 (glibc) | `optunasharp-linux-x64.tar.gz`, `optunasharp-linux-arm64.tar.gz` |
| Linux x64, arm64 (musl: Alpine) | `optunasharp-linux-musl-x64.tar.gz`, `optunasharp-linux-musl-arm64.tar.gz` |
| macOS Apple silicon, Intel | `optunasharp-osx-arm64.tar.gz`, `optunasharp-osx-x64.tar.gz` |
| Windows x64, arm64 | `optunasharp-win-x64.zip`, `optunasharp-win-arm64.zip` |

Each archive holds the one executable, and has its SHA-256 beside it in the release as `<asset>.sha256`.
The asset names carry no version, so the `latest/download` address above always serves the newest
release; for a specific one, use `download/v<version>` instead. Before a release is created, each
binary is run on a machine of its own platform: it must report the release's version and complete a
CMA-ES study in a SQLite file.

What to know about it:

- **Size.** About 72 to 83 MB to download and 189 to 220 MB on disk, depending on the platform. The archive is the compressed form; the
  executable itself is not compressed, because a compressed one is unpacked into memory on every start.
- **Start-up.** The binary is compiled ahead of time (ReadyToRun), which matters for a tool that starts a
  process per command: an `ask` and a `tell` on a SQLite study driven by TPE took 0.78 s, against 1.06 s
  for the .NET tool on the same machine. Results are the same, bit for bit, as the .NET tool's
  ([start-up time](../docs/performance.md#start-up-time) has the measurements).
- **First run.** The tool uses two native libraries, OpenBLAS and SQLite. The first run writes them
  (22 MB on Windows x64, 28 MB on Linux x64) to `~/.net/optunasharp/` on Linux and macOS, or `%TEMP%\.net\optunasharp\` on Windows.
  Set `DOTNET_BUNDLE_EXTRACT_BASE_DIR` to put them elsewhere, for example when the home folder is
  read-only. Each version writes a folder of its own; the folders of older versions can be deleted.
  The folder's file system must allow programs. Docker's `--tmpfs /tmp` does not; write `--tmpfs /tmp:exec`.
- **Linux: glibc.** The `linux-x64` and `linux-arm64` binaries need glibc 2.28 or newer: RHEL 8, Debian 10,
  Ubuntu 20.04 and their successors.
- **Linux: OpenSSL.** .NET takes its random numbers from it, so `ask` needs it, and so do PostgreSQL, MySQL and Redis
  storages. Servers have it. Debian 12's container images do not (`apt-get install libssl3`), and the tool then stops with
  "No usable version of libssl was found".
- **Linux: ICU.** .NET looks for the ICU libraries at start. Desktop and server installations have them;
  minimal container images do not, and the tool then stops with "Couldn't find a valid ICU package".
  Install ICU (`libicu` on RHEL, a versioned package such as `libicu76` on Debian and Ubuntu, `icu-libs`
  on Alpine), or set `DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1` to run without it.
- **Alpine.** The `linux-musl` binaries need `apk add libstdc++ libgcc`, plus `icu-libs` or the variable
  above.
- **macOS.** The binaries are not notarized. `curl`, as above, downloads them without the quarantine
  flag; a file downloaded with a browser is blocked until you clear it with
  `xattr -d com.apple.quarantine optunasharp`.
- **Uninstall.** Delete the executable and the `.net/optunasharp` folder.

## Storage selection

Pass `--storage` to each invocation, or set `OPTUNA_STORAGE`. An explicit argument takes
precedence over the environment variable.

| Input | Resolved backend |
|---|---|
| URL beginning with `redis` (including `rediss`) | `JournalStorage` with `StackExchangeJournalRedisBackend` |
| Existing file path | `JournalStorage` with `JournalFileBackend` |
| `sqlite:///study.db` | SQLite `RDBStorage` |
| `postgresql://user:password@host/db`, `mysql://…`, `mariadb://…` | [EF Core](storage/ef-core.md) `RDBStorage` |
| Anything else | A usage error; `oracle://` and `mssql://` fail with Optuna's `ImportError` text |

The URLs are Python Optuna's, so one URL serves both commands. Characters such as `/`, `@` and `:` in a password
must be percent-encoded. Prefer `OPTUNA_STORAGE` for a URL with a password: other users of the machine can read a
command line.

An existing SQLite file should be supplied as `sqlite:///study.db`, not just `study.db`, because
the plain existing-file path selects the journal backend. To create a new journal file, explicitly
choose `--storage-class JournalFileBackend`. The file backend's default uses symlink locking;
see [journal locking](../docs/storage.md#file-locking) for Windows permissions and the library's
alternative lock implementation.

`--storage-class` accepts `RDBStorage`, `JournalFileBackend`, `JournalRedisBackend`, and the
deprecated `JournalFileStorage` / `JournalRedisStorage` aliases. Redis class names select the
StackExchange adapter. The CLI does not resolve gRPC or the other Redis client adapters;
use their [.NET APIs](storage/index.md) for those integrations. Its URL resolution is also separate
from Core's `StorageFunctions.GetStorage(string)`.

## In scripts and containers

- **Exit status.** 0 for success, 1 when a command has failed, 2 when it was called wrongly, as with Optuna's command.
- **Numbers** are read as Python reads them, whatever the machine's locale: `0.25`, `1e-3`, `inf`. Until 1.2.0 a
  German locale made 25 out of `0.25`.
- **A storage that is away.** `ask` and `tell` fail at once when they cannot open the storage. When it goes away in
  between, they wait for it, up to five minutes ([outages](../docs/production.md#when-the-server-is-away)).
- **Containers.** The portable binary needs a folder that it can write to and run programs from; see
  [First run](#portable-binary).

## Ask/tell from an external training process

This Bash example creates a study and obtains a trial's sampled parameters as JSON:

```bash
optunasharp create-study --study-name quadratic --storage sqlite:///study.db

optunasharp ask --study-name quadratic --storage sqlite:///study.db \
  --sampler RandomSampler --sampler-kwargs '{"seed": 0}' \
  --search-space '{"x": {"name": "FloatDistribution", "attributes": {"low": -10.0, "high": 10.0, "log": false, "step": null}}}'
```

Read the returned trial `number` and `params`, evaluate those parameters in your training process,
then report that trial's result:

```bash
# Replace 0 with the number from ask, and 4.0 with the measured objective value.
optunasharp tell --study-name quadratic --storage sqlite:///study.db --trial-number 0 --values 4.0
optunasharp trials --study-name quadratic --storage sqlite:///study.db -f json --flatten
optunasharp best-trial --study-name quadratic --storage sqlite:///study.db
```

In PowerShell, put each command on one line or use PowerShell continuation syntax instead of Bash
backslashes. `ask` allocates a trial; it does not launch a training program. A worker that exits
before `tell` leaves its trial unfinished, so the orchestrating application must decide how to
handle failures. For multi-objective studies, use `--directions` at creation and supply the
corresponding objective values to `tell`; inspect the front with `best-trials`.

The sampler factory resolves public sampler types in **Core** by reflection. It matches keyword
names after removing underscores and ignoring case. It does not load BoTorch, PyCma, pymoo, or
OptunaHub samplers as command-line plugins. Reconstructing a seeded sampler per CLI invocation
also is not the same as keeping a stateful sampler alive in a .NET process.

Keyword binding supports scalar values; arbitrary nested objects or collection constructor
arguments, such as a `GridSampler` search-space dictionary, are not generally constructible
through `--sampler-kwargs`. This is separate from `ask`'s distribution-based `--search-space`.

## Commands and output

| Command | Purpose |
|---|---|
| `create-study` | Create a named or generated-name study; `--skip-if-exists` permits reuse |
| `delete-study` | Delete a study and its trial records |
| `study set-user-attr` | Set a study attribute using `--key` and `--value` |
| `study-names` | List study names |
| `studies` | List study summaries |
| `trials` | List trial details |
| `best-trial` | Inspect the single-objective best trial |
| `best-trials` | Inspect the multi-objective Pareto front |
| `ask` | Allocate a trial and suggest from an explicit search space |
| `tell` | Record trial values or a terminal state |
| `storage upgrade` | Upgrade an older SQLite schema; check a PostgreSQL or MySQL one |

Common options include `--storage`, `--storage-class`, `-v` / `--verbose`, `-q` / `--quiet`,
`--log-file`, and `--debug`. Use subcommand help for accepted state names and argument cardinality.

`--log-file` behaves exactly as Optuna's: it creates the file and writes nothing to it. Optuna attaches its file
handler to Python's root logger, which the `optuna` logger does not propagate to, so the log records still go only to
stderr; OptunaSharp copies that on purpose, for byte-for-byte CLI parity. Redirect stderr to keep a log
(`optunasharp ... 2>> run.log`).

`-f value|json|table|yaml` selects a format. `study-names` defaults to `value`, listing commands to
`table`, and `ask` to `json`. `--flatten` expands structured columns such as parameters, attributes,
and multi-objective values. The differential tests compare `value`, `json`, and `table` output
against Python Optuna. YAML is byte-identical to PyYAML's `safe_dump` too (floats keep a decimal point, strings YAML 1.1
would read as another type are quoted, keys are sorted); command help and argument
validation come from System.CommandLine rather than Python's argparse.

## SQLite upgrades and cross-language use

The CLI uses the same [SQLite schema](storage/sqlite.md) as the library. Python Optuna can open
compatible database files created through either entry point. `storage upgrade` invokes the
SQLite backend's migration chain. It changes the database, so plan upgrades as part of your database
lifecycle. A PostgreSQL or MySQL database with an older schema has to be upgraded once with Python's
`optuna storage upgrade`; for those the command only says whether that is needed.

For Redis, [journal log compatibility and snapshot limitations](storage/redis/index.md) apply to
the CLI too. The command-line interface does not broaden a backend's compatibility contract.

## Implementation and verification

The [command definitions](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Cli/CliProgram.cs),
[storage resolver](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Cli/StorageResolver.cs),
and [sampler factory](https://github.com/SciSharp/OptunaSharp/blob/main/src/OptunaSharp.Cli/SamplerFactory.cs)
define the supported surface. The
[CLI tests](https://github.com/SciSharp/OptunaSharp/tree/main/test/OptunaSharp.Tests.Cli)
cover command-output parity, storage resolution, sampler argument binding, and SQLite upgrades.
