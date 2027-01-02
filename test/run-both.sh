#!/usr/bin/env bash
# Pass dotnet test arguments through unchanged. A new test host is required
# for each mode because the runtime reads its intrinsic settings at startup.
set -uo pipefail

if (( $# == 0 )); then
    filter='TestCategory!=OpenBugs&TestCategory!=HighMemory&TestCategory!=RequiresPython&TestCategory!=Slow'
    if [[ "${OS:-}" != Windows_NT ]]; then
        filter+='&TestCategory!=WindowsOnly'
    fi
    set -- "$(dirname "$0")/OptunaSharp.Tests/OptunaSharp.Tests.csproj" -c Release --filter "$filter"
fi

status=0
build_options=()
for mode in 1 0; do
    echo "Running tests with DOTNET_EnableHWIntrinsic=$mode"
    if dotnet test --environment "DOTNET_EnableHWIntrinsic=$mode" "${build_options[@]}" "$@"; then
        # Reuse the tested binaries even if the working tree changes mid-run.
        if [[ " $* " != *" --no-build "* ]]; then
            build_options=(--no-build)
        fi
    else
        echo "Tests failed with DOTNET_EnableHWIntrinsic=$mode" >&2
        status=1
    fi
done
exit "$status"
