# OptunaSharp.Cli

The **`optunasharp` command-line tool** — a faithful port of the [Optuna](https://github.com/optuna/optuna)
CLI (`optuna/cli.py`) for [OptunaSharp](https://github.com/SciSharp/OptunaSharp), built on
[System.CommandLine](https://learn.microsoft.com/dotnet/standard/commandline/).

Create and inspect studies and drive ask/tell trials from the shell, against **SQLite**, **PostgreSQL**,
**MySQL**, **Redis** and **journal-file** storages — with **byte-identical `value`/`json`/`table`/`yaml`
output** to the `optuna` command (verified live against Optuna 5.0.0; `yaml` is a port of PyYAML's `safe_dump`,
pinned by a 763-case corpus).

Part of the [SciSharp STACK](https://github.com/SciSharp).

## Install

The tool comes in two forms. Both have the same commands and print the same output.

| Form | The machine needs | Install |
|---|---|---|
| [Portable binary](#portable-binary) | nothing: no .NET installation | extract one file from the GitHub release into a folder on `PATH` |
| .NET tool | the .NET SDK, 8 or 10 | `dotnet tool install --global OptunaSharp.Cli` |

Either way the command is `optunasharp` (the name `optuna` belongs to the Python package; this is the
drop-in .NET port). `sqlite:///`, `postgresql://`, `mysql://` and `redis://` URLs work out of the box, and so
does a journal file.

### Portable binary

Releases after 1.0.0 carry one self-contained executable per platform. It holds the .NET runtime and
everything else the tool uses, so the machine needs no .NET installation: extract it into a folder on
your `PATH` and run it.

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
  for the .NET tool on the same machine. Results are the same, bit for bit, as the .NET tool's.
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

## Commands

Every command mirrors its Optuna counterpart, including the shared options
`--storage` / `--storage-class` / `-v` / `-q` / `--log-file` / `--debug`. Like Optuna's, `--log-file` creates the
file but writes nothing to it (Optuna's handler sits on Python's root logger, which the `optuna` logger does not
propagate to); redirect stderr to keep a log.

| Command | What it does |
|---|---|
| `create-study` | Create a new study (`--direction` / `--directions` / `--skip-if-exists`); prints the name |
| `delete-study` | Delete a study by name |
| `study set-user-attr` | Set a study user attribute (`--key`, `--value`) |
| `study-names` | List all study names in a storage |
| `studies` | List studies (name, direction(s), trial count, start time, user attrs) |
| `trials` | List a study's trials *(experimental)* |
| `best-trial` | Show the best trial *(experimental)* |
| `best-trials` | Show the Pareto-front trials *(experimental)* |
| `storage upgrade` | Report an RDB storage's schema state (see the note below) |
| `ask` | Create a trial and suggest parameters *(experimental)* |
| `tell` | Finish a trial created by `ask` *(experimental)* |

The `--storage` URL is resolved exactly as Optuna resolves it: a `redis…` URL → a Redis journal
backend; an existing file → a journal-file backend; otherwise → `RDBStorage`, where only SQLAlchemy's
`ArgumentError` (a string that is not a URL, an unknown dialect) becomes Optuna's
`Failed to guess storage class from storage_url` usage error and every other error propagates.
The URL's dialect picks the database: SQLite, PostgreSQL (`postgresql://`) or MySQL and MariaDB (`mysql://`,
`mariadb://`); `oracle://` and `mssql://` fail with Optuna's `ImportError` text. `--storage-class` forces the
class (`RDBStorage`, `JournalFileBackend`, `JournalRedisBackend`, and the deprecated `JournalFileStorage` /
`JournalRedisStorage` aliases). The `OPTUNA_STORAGE` environment variable is honored as a fallback, like
Optuna's; use it for a URL with a password, which other users of the machine can read from a command line.

The exit status is Optuna's: 0 for success, 1 when the command has failed, 2 when it was called wrongly.
Numbers are read as Python reads them, whatever the machine's locale: `0.25`, `1e-3`, `inf`.

## Examples

```bash
# Create a study in a SQLite DB (Python Optuna can open the very same file).
optunasharp create-study --study-name quadratic --storage sqlite:///study.db

# Ask a trial with a seeded RandomSampler over an explicit search space, then tell its value.
optunasharp ask  --study-name quadratic --storage sqlite:///study.db \
    --sampler RandomSampler --sampler-kwargs '{"seed": 0}' \
    --search-space '{"x": {"name": "FloatDistribution", "attributes": {"low": -10.0, "high": 10.0, "log": false, "step": null}}}'
optunasharp tell --study-name quadratic --storage sqlite:///study.db --trial-number 0 --values 4.0

# Inspect it in any format.
optunasharp studies    --storage sqlite:///study.db                # table (default)
optunasharp trials     --study-name quadratic --storage sqlite:///study.db -f json --flatten
optunasharp best-trial --study-name quadratic --storage sqlite:///study.db -f value
```

Because the `--sampler RandomSampler --sampler-kwargs '{"seed": 0}'` path runs the same MT19937 stream
as NumPy, the suggested parameters are **bit-identical** to what the `optuna` command would produce.

## Output formats

`-f value|json|table|yaml` (defaults per command follow Optuna: `study-names` → `value`, `studies`
/ `trials` / `best-trial` / `best-trials` → `table`, `ask` → `json`). `--flatten` flattens nested
columns (`params`, `user_attrs`, multi-objective `values`, `direction`).

The `value`, `json` and `table` formats are **byte-identical** to Optuna's — the same Python float
`repr`, dict/tuple `repr`, `json.dumps` spacing, timedelta strings and box-drawn table. `yaml` is
valid YAML but **not** byte-identical to PyYAML's `safe_dump` (which quotes timestamp/duration scalars
its implicit resolver would reinterpret); YAML byte-parity is not a goal.

## Notes / divergences

- **`storage upgrade`** replays Optuna's alembic migration chain to migrate an older SQLite database
  to the head schema — the same behavior as Python's `optuna storage upgrade`, producing a
  byte-for-byte identical file. For PostgreSQL and MySQL it only checks: an older schema has to be upgraded
  with Python's `optuna storage upgrade` once, and the command says so and exits with 1.
- **Redis** is wired to the `StackExchange.Redis` backend (the SciSharp-canonical .NET Redis client).
- Help text and validation-error wording are System.CommandLine's, not argparse's; command **output**
  (stdout) is what matches Optuna.

## License

MIT, as part of the SciSharp STACK.
