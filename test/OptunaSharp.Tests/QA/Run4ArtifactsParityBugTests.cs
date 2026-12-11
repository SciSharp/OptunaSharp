using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using AwesomeAssertions;
using OptunaSharp.Artifacts;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Artifact-store parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected
///     behavior is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each test fails today and passes once fixed, at
///     which point its <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4ArtifactsParityBugTests
{
    /// <summary>
    ///     QA-109: <see cref="Backoff" /> must reject invalid arguments when it is constructed, as Optuna's
    ///     <c>Backoff.__init__</c> does with <c>assert max_retries &gt; 0</c>, <c>assert multiplier &gt; 0</c>,
    ///     <c>assert min_delay &gt; 0</c> and <c>assert max_delay &gt; min_delay</c> (bare asserts, so
    ///     <c>AssertionError('')</c>). The port writes the four checks as <see cref="Debug.Assert(bool)" />, which the
    ///     compiler removes from Release builds, the configuration that ships, so every argument is accepted.
    /// </summary>
    /// <remarks>
    ///     <para>The port maps Python's <c>AssertionError</c> to <see cref="ArgumentException" />, as for QA-80's cmaes
    ///     asserts in <c>Cma.cs</c>. Optuna's asserts carry no message, so this test checks only the type. The worst
    ///     consequence is <c>maxRetries: 0</c>; see
    ///     <see cref="Backoff_ZeroRetries_NeverReportsAnUploadItDidNotWrite" />.</para>
    ///     <para>Against a Debug build of Core, the failing <see cref="Debug.Assert(bool)" /> would fail-fast the test
    ///     host, so the test reports Inconclusive there instead of running.</para>
    /// </remarks>
    /// <param name="maxRetries">The <c>max_retries</c> argument.</param>
    /// <param name="multiplier">The <c>multiplier</c> argument.</param>
    /// <param name="minDelay">The <c>min_delay</c> argument.</param>
    /// <param name="maxDelay">The <c>max_delay</c> argument.</param>
    [TestMethod]
    [OpenBugs]
    [DataRow(0, 2.0, 0.1, 30.0)]
    [DataRow(10, 0.0, 0.1, 30.0)]
    [DataRow(10, 2.0, 0.0, 30.0)]
    [DataRow(10, 2.0, 1.0, 1.0)]
    public void Backoff_InvalidArguments_RejectedAtConstructionLikeOptuna(int maxRetries, double multiplier, double minDelay, double maxDelay)
    {
        SkipOnDebugCore();
        string dir = Path.Combine(Path.GetTempPath(), "qa109-" + Guid.NewGuid().ToString("N"));
        try
        {
            Action act = () => _ = new Backoff(new FileSystemArtifactStore(dir), maxRetries, multiplier, minDelay, maxDelay);

            act.Should().Throw<ArgumentException>();
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    ///     QA-109, the data-loss form: with <c>maxRetries: 0</c>, <see cref="Backoff" />'s retry loop runs zero times.
    ///     <c>Write</c> then returns as if it had succeeded, without calling the backend.
    ///     <see cref="ArtifactFunctions.UploadArtifact" /> records the artifact on the trial and returns its id, but no
    ///     blob exists; a later download fails with <c>ArtifactNotFound</c>. Optuna can never get there, because its
    ///     constructor rejects <c>max_retries=0</c>. A caller could plausibly pass 0 meaning "no retries", but Optuna's
    ///     <c>max_retries</c> counts every attempt, the first included.
    /// </summary>
    /// <remarks>
    ///     Observed 2026-12-11 with the Release port and a <see cref="FileSystemArtifactStore" />: the upload returned an
    ///     id and the store's directory held no file under it. With the other invalid arguments the first attempt still
    ///     writes, so only the retry delays are affected. The test accepts either fix: rejecting the arguments (Optuna's
    ///     behavior), or a <c>Write</c> that actually writes. It fails only when an upload is reported without its blob.
    /// </remarks>
    [TestMethod]
    [OpenBugs]
    public void Backoff_ZeroRetries_NeverReportsAnUploadItDidNotWrite()
    {
        SkipOnDebugCore();
        string dir = Path.Combine(Path.GetTempPath(), "qa109-" + Guid.NewGuid().ToString("N"));
        string payload = Path.Combine(dir, "payload.txt");
        string storeDir = Path.Combine(dir, "store");
        Directory.CreateDirectory(storeDir);
        File.WriteAllText(payload, "hello artifact");
        try
        {
            string? artifactId = null;
            try
            {
                var backoff = new Backoff(new FileSystemArtifactStore(storeDir), maxRetries: 0);
                var trial = Optuna.CreateStudy().Ask();
                artifactId = ArtifactFunctions.UploadArtifact(backoff, payload, trial);
            }
            catch (ArgumentException)
            {
                // Optuna's behavior: the invalid Backoff is rejected before anything is recorded.
                return;
            }

            File.Exists(Path.Combine(storeDir, artifactId)).Should().BeTrue(
                "an upload that returned artifact id {0} must have written its blob", artifactId);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    ///     Reports Inconclusive when Core is a Debug build, whose <see cref="Debug.Assert(bool)" /> calls terminate the
    ///     process on failure instead of throwing, so these tests would take the whole test host down.
    /// </summary>
    private static void SkipOnDebugCore()
    {
        var debuggable = typeof(Backoff).Assembly.GetCustomAttribute<DebuggableAttribute>();
        if (debuggable is { IsJITOptimizerDisabled: true })
            Assert.Inconclusive("Core is a Debug build: its Debug.Assert would fail-fast the test host.");
    }
}
