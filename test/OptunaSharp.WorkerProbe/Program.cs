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
