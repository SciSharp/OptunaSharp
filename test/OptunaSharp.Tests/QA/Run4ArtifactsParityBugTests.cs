using System;
using System.IO;
using AwesomeAssertions;
using OptunaSharp.Artifacts;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Artifact-store parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected
///     behavior is Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each was fixed on 2026-12-12 and its test kept as a
///     regression guard.
/// </summary>
[TestClass]
public class Run4ArtifactsParityBugTests
{
    /// <summary>
    ///     QA-109 (fixed 2026-12-12): <see cref="Backoff" /> must reject invalid arguments when it is constructed, as
    ///     Optuna's <c>Backoff.__init__</c> does with <c>assert max_retries &gt; 0</c>, <c>assert multiplier &gt; 0</c>,
    ///     <c>assert min_delay &gt; 0</c> and <c>assert max_delay &gt; min_delay</c> (bare asserts, so
    ///     <c>AssertionError('')</c>). The port wrote the four checks as <c>Debug.Assert</c>, which the compiler removes
    ///     from Release builds, the configuration that ships, so every argument was accepted.
    /// </summary>
    /// <remarks>
    ///     The port maps Python's <c>AssertionError</c> to <see cref="ArgumentException" />, as for QA-80's cmaes asserts in
    ///     <c>Cma.cs</c>. Optuna's asserts carry no message, so the port's message is the asserted condition as Optuna's
    ///     source writes it (what its traceback shows), followed by .NET's parameter note. A NaN fails the comparisons in
    ///     both, so the NaN rows are rejected too. The worst consequence of the old behavior was <c>maxRetries: 0</c>; see
    ///     <see cref="Backoff_ZeroRetries_NeverReportsAnUploadItDidNotWrite" />.
    /// </remarks>
    /// <param name="maxRetries">The <c>max_retries</c> argument.</param>
    /// <param name="multiplier">The <c>multiplier</c> argument.</param>
    /// <param name="minDelay">The <c>min_delay</c> argument.</param>
    /// <param name="maxDelay">The <c>max_delay</c> argument.</param>
    /// <param name="condition">The asserted condition the arguments violate, which starts the message.</param>
    [TestMethod]
    [DataRow(0, 2.0, 0.1, 30.0, "max_retries > 0")]
    [DataRow(10, 0.0, 0.1, 30.0, "multiplier > 0")]
    [DataRow(10, double.NaN, 0.1, 30.0, "multiplier > 0")]
    [DataRow(10, 2.0, 0.0, 30.0, "min_delay > 0")]
    [DataRow(10, 2.0, 1.0, 1.0, "max_delay > min_delay")]
    [DataRow(10, 2.0, 0.1, double.NaN, "max_delay > min_delay")]
    public void Backoff_InvalidArguments_RejectedAtConstructionLikeOptuna(
        int maxRetries, double multiplier, double minDelay, double maxDelay, string condition)
    {
        string dir = Path.Combine(Path.GetTempPath(), "qa109-" + Guid.NewGuid().ToString("N"));
        try
        {
            Action act = () => _ = new Backoff(new FileSystemArtifactStore(dir), maxRetries, multiplier, minDelay, maxDelay);

            act.Should().Throw<ArgumentException>().Which.Message.Should().StartWith(condition);
        }
        finally
        {
            if (Directory.Exists(dir))
                Directory.Delete(dir, recursive: true);
        }
    }

    /// <summary>
    ///     QA-109 (fixed 2026-12-12), the data-loss form: with <c>maxRetries: 0</c>, <see cref="Backoff" />'s retry loop
    ///     ran zero times. <c>Write</c> then returned as if it had succeeded, without calling the backend, and
    ///     <see cref="ArtifactFunctions.UploadArtifact" /> recorded the artifact on the trial and returned its id with no
    ///     blob behind it; a later download failed with <c>ArtifactNotFound</c>. Optuna can never get there, because its
    ///     constructor rejects <c>max_retries=0</c>. A caller could plausibly pass 0 meaning "no retries", but Optuna's
    ///     <c>max_retries</c> counts every attempt, the first included.
    /// </summary>
    /// <remarks>
    ///     Observed 2026-12-11 with the Release port and a <see cref="FileSystemArtifactStore" />: the upload returned an
    ///     id and the store's directory held no file under it. The test accepts either fix: rejecting the arguments
    ///     (Optuna's behavior, the one made), or a <c>Write</c> that actually writes. It fails only when an upload is
    ///     reported without its blob.
    /// </remarks>
    [TestMethod]
    public void Backoff_ZeroRetries_NeverReportsAnUploadItDidNotWrite()
    {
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
}
