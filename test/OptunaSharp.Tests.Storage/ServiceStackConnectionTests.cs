using System;
using System.Collections.Concurrent;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using OptunaSharp.Storages.Journal;
using ServiceStack.Redis;

namespace OptunaSharp.Tests.Storage;

[TestClass]
[TestCategory("Integration")]
public sealed class ServiceStackConnectionTests
{
    // A synchronously completed socket operation can share Task.CompletedTask's wait
    // handle with other callers. Only borrow it here, just as another connection would.
    private static WaitHandle SharedHandle => ((IAsyncResult)Task.CompletedTask).AsyncWaitHandle;

    [TestMethod]
    public void ColdConnections_LeaveTheSharedWaitHandleUsable()
    {
        RedisSession.EnsureReachable();
        var ep = RedisUrl.Parse(RedisSession.Url);
        var handle = SharedHandle;
        var errors = new ConcurrentQueue<Exception>();
        using var start = new Barrier(4);
        var workers = Enumerable.Range(0, start.ParticipantCount).Select(_ => new Thread(() =>
        {
            try
            {
                Assert.IsTrue(start.SignalAndWait(TimeSpan.FromSeconds(10)));
                for (int j = 0; j < 4; j++)
                {
                    using var manager = ServiceStackJournalRedisBackend.CreateManager(ep);
                    using IRedisClient client = manager.GetClient();
                    Assert.IsTrue(client.Ping());
                    Assert.IsTrue(handle.WaitOne(0));
                }
            }
            catch (Exception e)
            {
                errors.Enqueue(e);
            }
        }) { IsBackground = true }).ToArray();
        foreach (var worker in workers)
            worker.Start();
        foreach (var worker in workers)
            Assert.IsTrue(worker.Join(TimeSpan.FromSeconds(30)));
        Assert.AreEqual(0, errors.Count, string.Join(Environment.NewLine, errors));
    }

    [TestMethod]
    public void Reconnects_LeaveTheSharedWaitHandleUsable()
    {
        RedisSession.EnsureReachable();
        var server = RedisUrl.Parse(RedisSession.Url);
        using var proxy = new OutageProxy(server.Host, server.Port);
        using var backend = new ServiceStackJournalRedisBackend(RedisSession.Url, ep =>
        {
            ep.Host = "127.0.0.1";
            ep.Port = proxy.Port;
        }, prefix: RedisSession.UniquePrefix());
        var handle = SharedHandle;
        byte[] payload = [1, 2, 3];
        backend.SaveSnapshot(payload);
        for (int i = 0; i < 6; i++)
        {
            proxy.Disconnect();
            CollectionAssert.AreEqual(payload, backend.LoadSnapshot());
            Assert.IsTrue(handle.WaitOne(0));
        }
    }

    // Hold a connection continuation the way a saturated thread pool does.
    // A synchronous caller still needs an independent deadline to free its slot.
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void AbandonedOpen_ClosesTheLateClient(bool interrupt)
    {
        RedisSession.EnsureReachable();
        using var manager = (RedisManagerPool)ServiceStackJournalRedisBackend.CreateManager(
            RedisUrl.Parse(RedisSession.Url), endpoint =>
            {
                endpoint.ConnectTimeout = interrupt ? 10_000 : 800;
                endpoint.RetryTimeout = 200;
            });
        var resolver = (RedisResolver)manager.RedisResolver;
        var factory = resolver.ClientFactory;
        var resume = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var entered = new ManualResetEventSlim();
        RedisClient? borrowed = null;
        resolver.ClientFactory = endpoint =>
        {
            var client = factory(endpoint);
            borrowed = client;
            client.ConnectionFilterAsync = (_, _) =>
            {
                entered.Set();
                return new ValueTask(resume.Task);
            };
            return client;
        };
        Exception? error = null;
        var caller = new Thread(() =>
        {
            try { using var client = manager.GetClient(); }
            catch (Exception e) { error = e; }
        }) { IsBackground = true };
        caller.Start();
        try
        {
            Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(8)));
            if (interrupt)
                caller.Interrupt();
            Assert.IsTrue(caller.Join(TimeSpan.FromSeconds(3)), "The blocked caller could not respect its connection deadline.");
        }
        finally
        {
            resume.TrySetResult();
            Assert.IsTrue(caller.Join(TimeSpan.FromSeconds(10)));
        }
        if (interrupt)
            Assert.IsInstanceOfType<ThreadInterruptedException>(error);
        else
            Assert.IsInstanceOfType<TimeoutException>(error);
        Assert.IsTrue(SpinWait.SpinUntil(() => !borrowed!.HasConnected, TimeSpan.FromSeconds(3)),
            "The abandoned client still has a socket, and no pool owns it.");
    }
}
