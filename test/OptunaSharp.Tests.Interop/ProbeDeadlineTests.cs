using System;
using System.Diagnostics;
using System.IO;
using OptunaSharp.Interop.PythonNet;

namespace OptunaSharp.Tests.Interop;

[TestClass]
public sealed class ProbeDeadlineTests
{
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void DiscoveryDrainsBothPipesAndIgnoresFailedOutput(bool hangs)
    {
        if (OperatingSystem.IsWindows())
            Assert.Inconclusive("This child process fixture uses a POSIX shell.");
        string exe = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        try
        {
            File.WriteAllText(exe, "#!/bin/sh\nprintf 'partial\\nwrong\\n'\n" +
                (hangs ? "sleep 4\n" : "exit 9\n"));
            File.SetUnixFileMode(exe, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            var clock = Stopwatch.StartNew();
            var probe = PythonRuntime.ProbeEnvironment(exe, 350);
            Assert.IsTrue(clock.Elapsed < TimeSpan.FromSeconds(2), "stdout outlived the deadline.");
            Assert.IsNull(probe.Dll);
            Assert.IsNull(probe.SitePackages);
        }
        finally { File.Delete(exe); }
    }

    [TestMethod]
    public void DiscoveryReadsCompleteOutputDespiteFullStderr()
    {
        if (OperatingSystem.IsWindows())
            Assert.Inconclusive("This child process fixture uses a POSIX shell.");
        string exe = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        try
        {
            File.WriteAllText(exe, "#!/bin/sh\ntimeout 3 head -c 250000 /dev/zero >&2 || exit 9\nprintf 'python.so\\nmodules\\n'\n");
            File.SetUnixFileMode(exe, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            Assert.AreEqual(("python.so", "modules"), PythonRuntime.ProbeEnvironment(exe, 2000));
        }
        finally { File.Delete(exe); }
    }
}
