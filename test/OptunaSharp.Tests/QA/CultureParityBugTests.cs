using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using AwesomeAssertions;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Pruners;
using OptunaSharp.Samplers.CmaEs;
using OptunaSharp.Visualization;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Parity checks that depend on the current culture, from the 2026-11-02 parity QA run
///     (<c>docs/qa/PARITY_QA_2026-11-02.md</c>, D33: every probe re-run under tr-TR, de-DE, ar-SA, he-IL, sv-SE and
///     fa-IR). Python's messages never depend on the locale, so each expected text is Optuna's (or cmaes') on any
///     machine, and each test runs it under the cultures that used to change it. The bugs they pinned (QA-33, and
///     QA-32's datetimes) were fixed by the 1.2.0 culture sweep (2026-12-16), so the tests run in CI; a test added here
///     for a newly found culture bug carries <c>[OpenBugs]</c> until its fix lands.
/// </summary>
[TestClass]
public class CultureParityBugTests
{
    /// <summary>
    ///     Runs <paramref name="action" /> with the current thread's culture set to <paramref name="cultureName" /> and
    ///     restores the previous cultures afterwards, so one test cannot leak its culture into another.
    /// </summary>
    /// <typeparam name="T">The result type of the action.</typeparam>
    /// <param name="cultureName">An ICU culture name such as <c>sv-SE</c>.</param>
    /// <param name="action">The code to run under that culture.</param>
    /// <returns>Whatever <paramref name="action" /> returns.</returns>
    /// <exception cref="CultureNotFoundException">The culture is unknown (for example under invariant globalization).</exception>
    private static T WithCulture<T>(string cultureName, Func<T> action)
    {
        var saved = CultureInfo.CurrentCulture;
        var savedUi = CultureInfo.CurrentUICulture;
        var culture = CultureInfo.GetCultureInfo(cultureName);
        CultureInfo.CurrentCulture = culture;
        CultureInfo.CurrentUICulture = culture;
        try
        {
            return action();
        }
        finally
        {
            CultureInfo.CurrentCulture = saved;
            CultureInfo.CurrentUICulture = savedUi;
        }
    }

    /// <summary>
    ///     QA-33 (fixed 2026-12-16 by the 1.2.0 culture sweep): integers in Core messages print with an ASCII minus sign,
    ///     as Python's f-strings do, under every culture. The port used to interpolate <see cref="long" /> and
    ///     <see cref="int" /> values with the current culture, whose negative sign is <c>U+2212</c> under sv-SE, nb-NO
    ///     and fi-FI, <c>U+200E</c> + <c>-</c> under he-IL, <c>U+061C</c> + <c>-</c> under ar-SA and <c>U+200E U+2212</c>
    ///     under fa-IR.
    /// </summary>
    /// <param name="cultureName">The culture the messages are produced under; de-DE and tr-TR were always clean.</param>
    /// <remarks>
    ///     Found by re-running the probes of the 2026-11-02 run under six cultures: floats went through
    ///     <c>PythonRepr</c> and stayed invariant, but plain <c>$"{low}"</c> interpolations of integers did not. Examples:
    ///     the int-step adjustment warning (<c>[−3, 4]</c> under sv-SE), every "cannot be negative, but got ...=-1"
    ///     validation message, and <c>FrozenTrial</c>'s repr (<c>number=؜-1</c> under ar-SA). The sweep found 389 such
    ///     sites across the packages with a Roslyn scan (interpolation holes, concatenation, provider-less
    ///     <c>ToString</c>/<c>Parse</c>/<c>Format</c>) and made every one invariant; this test keeps two of them honest under
    ///     each hostile culture.
    /// </remarks>
    [TestMethod]
    [DataRow("sv-SE")]
    [DataRow("nb-NO")]
    [DataRow("fi-FI")]
    [DataRow("he-IL")]
    [DataRow("ar-SA")]
    [DataRow("fa-IR")]
    [DataRow("de-DE")]
    [DataRow("tr-TR")]
    public void NegativeIntegersInMessages_UseAsciiMinusUnderAnyCulture(string cultureName)
    {
        var warnings = new List<string>();
        void Handler(string message, WarningCategory category) => warnings.Add(message);
        OptunaWarnings.WarningRaised += Handler;
        try
        {
            WithCulture(cultureName, () => new IntDistribution(-3, 4, step: 2));
        }
        finally
        {
            OptunaWarnings.WarningRaised -= Handler;
        }
        warnings.Should().ContainSingle().Which.Should().Be(
            "The distribution is specified by [-3, 4] and step=2, but the range is not divisible by `step`. "
            + "It will be replaced with [-3, 3].");

        var error = WithCulture(cultureName, () => MessageOf<ValueError>(() => _ = new MedianPruner(nStartupTrials: -1)));
        error.Should().Be("Number of startup trials cannot be negative, but got n_startup_trials=-1.");
    }

    /// <summary>
    ///     Floats and datetimes in messages ported from Python print as Python prints them, under every culture: the
    ///     CMA-ES overflow guards say <c>1e+32</c> (cmaes 0.13.1's text, read from Python), where .NET's default
    ///     formatting says <c>1E+32</c>, and the timeline's reversed-times warning prints <c>str(datetime)</c> (QA-32),
    ///     where .NET's default formatting followed the culture (<c>16.12.2026 10:22:33</c>) and dropped the fraction.
    /// </summary>
    /// <param name="cultureName">The culture the messages are produced under.</param>
    /// <remarks>
    ///     The expected texts come from running cmaes 0.13.1 and Optuna 5.0.0 (2026-12-16):
    ///     <c>CMA(mean=np.array([1e40, 0.0]), sigma=1.0)</c>, a full-population <c>tell</c> of <c>[1e40, 0.0]</c>, and
    ///     <c>_get_timeline_info</c> over a trial whose start (10:22:33.123456) follows its completion (10:22:30).
    /// </remarks>
    [TestMethod]
    [DataRow("sv-SE")]
    [DataRow("ar-SA")]
    [DataRow("fa-IR")]
    [DataRow("de-DE")]
    [DataRow("fr-FR")]
    public void PortedFloatsAndDatetimes_PrintLikePythonUnderAnyCulture(string cultureName)
    {
        WithCulture(cultureName, () => MessageOf<ArgumentException>(() => _ = new Cma(new[] { 1e40, 0.0 }, sigma: 1.0)))
            .Should().Be("Abs of all elements of mean vector must be less than 1e+32");

        var cma = new Cma(new[] { 0.0, 0.0 }, sigma: 1.0, seed: 1);
        var huge = Enumerable.Range(0, cma.PopulationSize).Select(_ => (new[] { 1e40, 0.0 }, 1.0)).ToList();
        WithCulture(cultureName, () => MessageOf<ArgumentException>(() => cma.Tell(huge)))
            .Should().Be("Abs of all param values must be less than 1e+32 to avoid overflow errors");

        var study = Optuna.CreateStudy();
        study.AddTrial(new FrozenTrial(0, TrialState.Complete, 1.0,
            new DateTime(2026, 12, 16, 10, 22, 33).AddTicks(1_234_560), new DateTime(2026, 12, 16, 10, 22, 30),
            new OrderedDict<string, object?>(), new OrderedDict<string, BaseDistribution>(),
            new OrderedDict<string, object?>(), new OrderedDict<string, object?>(), new OrderedDict<long, double>(), 0));
        var messages = new List<string>();
        var handler = new CollectingHandler(messages);
        // The verbosity is process-wide: make sure WARNING records reach the handler whatever an earlier test left.
        int verbosity = Logging.OptunaLogging.GetVerbosity();
        Logging.OptunaLogging.SetVerbosity(Logging.LogLevel.Warning);
        Logging.OptunaLogging.AddHandler(handler);
        try
        {
            WithCulture(cultureName, () => Timeline.GetInfo(study));
        }
        finally
        {
            Logging.OptunaLogging.RemoveHandler(handler);
            Logging.OptunaLogging.SetVerbosity(verbosity);
        }
        messages.Should().Contain(
            "The start and end times for Trial 0 seem to be reversed. "
            + "The start time is 2026-12-16 10:22:33.123456 and the end time is 2026-12-16 10:22:30.");
    }

    /// <summary>Runs <paramref name="action" /> and returns the message of the exception it must throw.</summary>
    /// <typeparam name="TException">The exception type the action is expected to throw.</typeparam>
    /// <param name="action">The code under test.</param>
    /// <returns>The thrown exception's message.</returns>
    /// <exception cref="AssertFailedException">The action returned normally or threw another exception type.</exception>
    private static string MessageOf<TException>(Action action) where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException e)
        {
            return e.Message;
        }
        throw new AssertFailedException($"expected {typeof(TException).Name}, but nothing was thrown");
    }

    /// <summary>Collects the messages of every log record, so a test can assert on Optuna's warning text.</summary>
    /// <param name="messages">The list receiving each record's message, oldest first.</param>
    private sealed class CollectingHandler(List<string> messages) : Logging.ILogHandler
    {
        /// <summary>Stores the record's message; never throws, so it cannot disturb the code under test.</summary>
        /// <param name="record">The log record delivered by <see cref="Logging.OptunaLogging" />.</param>
        public void Emit(in Logging.LogRecord record)
        {
            lock (messages)
                messages.Add(record.Message);
        }
    }
}
