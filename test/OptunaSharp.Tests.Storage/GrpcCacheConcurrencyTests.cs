using System;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Grpc.Core;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;
using ProtoApi = OptunaSharp.Storages.Grpc.Protobuf;

namespace OptunaSharp.Tests.Storage;

[TestClass]
public sealed class GrpcCacheConcurrencyTests
{
    [TestMethod]
    public void LaterCompletion_DoesNotHideAnEarlierTrialFromFutureRefreshes()
    {
        var backend = new InMemoryStorage();
        int study = backend.CreateNewStudy(new[] { StudyDirection.Minimize });
        int first = backend.CreateNewTrial(study, FrozenTrial.CreateTrial(value: Math.BitIncrement(0.5)));
        int second = backend.CreateNewTrial(study, FrozenTrial.CreateTrial(value: -0.0));
        bool visible = false;
        var cache = new GrpcClientCache(request =>
        {
            var reply = new ProtoApi.GetTrialsReply();
            foreach (var trial in backend.GetAllTrials(study))
                if ((visible || trial.TrialId != first) && trial.TrialId > request.TrialIdGreaterThan)
                    reply.Trials.Add(GrpcProto.ToProtoTrial(trial));
            return reply;
        });

        Assert.AreEqual(second, cache.GetAllTrials(study, null).Single().TrialId);
        visible = true;
        var all = cache.GetAllTrials(study, null);
        CollectionAssert.AreEqual(new[] { first, second }, all.Select(t => t.TrialId).ToArray());
        CollectionAssert.AreEqual(backend.GetAllTrials(study).Select(t => BitConverter.DoubleToInt64Bits(t.Value!.Value)).ToArray(),
            all.Select(t => BitConverter.DoubleToInt64Bits(t.Value!.Value)).ToArray());
    }

    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void PausedResponse_DoesNotBlockAnotherStudyOrEvictItsReplacement(bool delete)
    {
        var backend = new InMemoryStorage();
        int study = backend.CreateNewStudy(new[] { StudyDirection.Minimize });
        int id = backend.CreateNewTrial(study, FrozenTrial.CreateTrial(value: 7.0));
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        int first = 1;
        var cache = new GrpcClientCache(request =>
        {
            if (Interlocked.Exchange(ref first, 0) == 1)
            {
                entered.Set();
                if (!release.Wait(TimeSpan.FromSeconds(12)))
                    throw new TimeoutException();
                if (delete)
                    throw new RpcException(new Status(StatusCode.NotFound, "old study"));
            }
            var reply = new ProtoApi.GetTrialsReply();
            if (request.StudyId == study)
                reply.Trials.Add(GrpcProto.ToProtoTrial(backend.GetTrial(id)));
            return reply;
        });
        var pending = Task.Factory.StartNew(() =>
        {
            if (delete)
                Assert.ThrowsExactly<NumSharp.KeyError>(() => cache.GetAllTrials(study, null));
            else
                _ = cache.GetAllTrials(study, null);
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        Assert.IsTrue(entered.Wait(TimeSpan.FromSeconds(10)));
        var other = Task.Factory.StartNew(() =>
        {
            if (delete)
                cache.DeleteStudyCache(study);
            return cache.GetAllTrials(delete ? study : study + 1, null);
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        bool progressed;
        try
        {
            progressed = other.Wait(TimeSpan.FromSeconds(3));
        }
        finally
        {
            release.Set();
            Assert.IsTrue(Task.WaitAll(new Task[] { pending, other }, TimeSpan.FromSeconds(10)));
        }
        Assert.IsTrue(progressed, "The stalled RPC blocked an independent cache entry.");
        Assert.AreEqual(id, cache.GreatestTrialId(study));
    }

    [TestMethod]
    public void CallerFilter_DoesNotHoldTheLockNeededToReadTheCursor()
    {
        var backend = new InMemoryStorage();
        int study = backend.CreateNewStudy(new[] { StudyDirection.Minimize });
        int id = backend.CreateNewTrial(study, FrozenTrial.CreateTrial(value: 3.0));
        var cache = new GrpcClientCache(_ =>
        {
            var reply = new ProtoApi.GetTrialsReply();
            reply.Trials.Add(GrpcProto.ToProtoTrial(backend.GetTrial(id)));
            return reply;
        });
        var filter = new Filter(() =>
        {
            var read = Task.Factory.StartNew(() => cache.GreatestTrialId(study),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(read.Wait(TimeSpan.FromSeconds(3)), "Caller code held the cache lock.");
            Assert.AreEqual(id, read.Result);
        });
        Assert.AreEqual(id, cache.GetAllTrials(study, filter).Single().TrialId);
    }

    [TestMethod]
    public void TemplateCreation_DoesNotNeedAStalledHistoryReply()
    {
        using var entered = new ManualResetEventSlim();
        using var resume = new ManualResetEventSlim();
        var storage = new PausedHistory(entered, resume);
        int id = storage.CreateNewStudy(new[] { StudyDirection.Minimize });
        int original = storage.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 0.25));
        int port = TestServer.FreePort();
        using var server = TestServer.Over(storage, port);
        using var client = new GrpcStorageProxy("127.0.0.1", port);
        Assert.AreEqual(original, client.GetAllTrials(id).Single().TrialId);
        storage.Pause = true;
        var read = Task.Factory.StartNew(() => client.GetAllTrials(id),
            CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        Task<int>? write = null;
        var limit = TimeSpan.FromSeconds(15);
        try
        {
            Assert.IsTrue(entered.Wait(limit));
            write = Task.Factory.StartNew(() => client.CreateNewTrial(id, FrozenTrial.CreateTrial(value: 1.25)),
                CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
            Assert.IsTrue(write.Wait(TimeSpan.FromSeconds(2)), "A cache hint held up a write behind a remote read.");
        }
        finally
        {
            resume.Set();
            read.WaitAsync(limit).GetAwaiter().GetResult();
            write?.WaitAsync(limit).GetAwaiter().GetResult();
        }
        Assert.AreEqual(original, read.Result.Single().TrialId);
        CollectionAssert.AreEqual(new[] { original, write!.Result }, client.GetAllTrials(id).Select(t => t.TrialId).ToArray());
    }

    private sealed class PausedHistory(ManualResetEventSlim entered, ManualResetEventSlim resume) : InMemoryStorage
    {
        public volatile bool Pause;

        public override System.Collections.Generic.List<FrozenTrial> GetAllTrials(int studyId,
            bool deepcopy = true, System.Collections.Generic.IReadOnlyCollection<TrialState>? states = null)
        {
            var result = base.GetAllTrials(studyId, deepcopy, states);
            if (Pause)
            {
                Pause = false;
                entered.Set();
                if (!resume.Wait(TimeSpan.FromSeconds(15)))
                    throw new TimeoutException();
            }
            return result;
        }
    }

    private sealed class Filter(Action check) : System.Collections.Generic.IReadOnlyCollection<TrialState>
    {
        public int Count => 1;
        public System.Collections.Generic.IEnumerator<TrialState> GetEnumerator()
        {
            check();
            yield return TrialState.Complete;
        }
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
