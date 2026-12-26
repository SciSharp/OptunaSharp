using System;
using System.Globalization;
using System.Linq;
using System.Threading;
using OptunaSharp;
using OptunaSharp.Logging;
using OptunaSharp.Samplers;

OptunaLogging.SetVerbosity(LogLevel.Error);
if (args.Single() == "interrupt")
{
    var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
    Thread? worker = null;
    study.Optimize(_ =>
    {
        worker = Thread.CurrentThread;
        return 1.0;
    }, nTrials: 1, nJobs: 2);
    if (worker is null || !SpinWait.SpinUntil(
            () => (worker.ThreadState & ThreadState.WaitSleepJoin) != 0, TimeSpan.FromSeconds(10)))
        throw new TimeoutException("The first worker did not reach its idle wait.");
    worker.Interrupt();
    study.Optimize(_ => 2.0, nTrials: 1, nJobs: 2);
    if (study.Trials.Count != 2 || study.Trials.Any(t => t.State != TrialState.Complete))
        throw new InvalidOperationException("A dedicated worker failed to take its next trial.");
    return 0;
}

if (args.Single() is "partial" or "outside")
{
    // Leave a single free pool slot for two cooperating trials. In one case
    // Optimize occupies the other slot, in the other the caller is the main thread.
    bool onPool = args.Single() == "partial";
    int maximum = onPool ? 2 : 1;
    ThreadPool.GetMaxThreads(out _, out int ioMax);
    ThreadPool.GetMinThreads(out _, out int ioMin);
    if (!ThreadPool.SetMinThreads(maximum, ioMin) || !ThreadPool.SetMaxThreads(maximum, ioMax))
        return 77;

    using var running = new CountdownEvent(2);
    using var done = new ManualResetEventSlim();
    int starved = 0;
    var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
    void Run()
    {
        study.Optimize(_ =>
        {
            running.Signal();
            if (!running.Wait(TimeSpan.FromSeconds(4)))
                Interlocked.Increment(ref starved);
            return 1.0;
        }, nTrials: 2, nJobs: 2, executorOptions: new TrialExecutorOptions { Executor = TrialExecutorKind.ThreadPool });
        done.Set();
    }

    if (onPool)
        ThreadPool.QueueUserWorkItem(_ => Run());
    else
        Run();
    if (!done.Wait(TimeSpan.FromSeconds(12)) || starved > 0 || study.Trials.Count != 2)
        throw new InvalidOperationException("The first trial starved waiting for a second trial that could never start.");
    ThreadPool.GetMaxThreads(out int current, out _);
    if (current != maximum)
        throw new InvalidOperationException("The optimizer changed the host's pool limit.");
    return 0;
}

// Occupy every allowed pool worker with a synchronous Optimize caller.
// All waiting and timeout checks on the main thread are independent of the pool.
int callers = int.Parse(args.Single(), CultureInfo.InvariantCulture);
ThreadPool.GetMaxThreads(out _, out int maxIo);
ThreadPool.GetMinThreads(out _, out int minIo);
if (!ThreadPool.SetMinThreads(callers, minIo) || !ThreadPool.SetMaxThreads(callers, maxIo))
    return 77;

using var ready = new CountdownEvent(callers);
using var start = new ManualResetEventSlim();
using var finished = new CountdownEvent(callers);
for (int i = 0; i < callers; i++)
{
    ThreadPool.QueueUserWorkItem(_ =>
    {
        var study = Optuna.CreateStudy(sampler: new RandomSampler(17));
        ready.Signal();
        start.Wait();
        study.Optimize(t => t.SuggestFloat("x", -1, 1), nTrials: 5, nJobs: 2,
            executorOptions: new TrialExecutorOptions { Executor = TrialExecutorKind.ThreadPool });
        if (study.Trials.Count != 5 || study.Trials.Any(t => t.State != TrialState.Complete))
            throw new InvalidOperationException("An optimization did not commit all five trials.");
        finished.Signal();
    });
}
if (!ready.Wait(TimeSpan.FromSeconds(15)))
    throw new TimeoutException("The pool callers failed to start.");
start.Set();
if (!finished.Wait(TimeSpan.FromSeconds(10)))
{
    Console.Error.WriteLine($"{finished.CurrentCount} of {callers} callers starved waiting for the pool.");
    return 1;
}
ThreadPool.GetMaxThreads(out int after, out _);
if (after != callers)
    throw new InvalidOperationException("The optimizer changed the host's pool limit.");
return 0;
