using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Sockets;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using Grpc.Core;
using Grpc.Core.Interceptors;
using Grpc.Net.Client;
using Grpc.Net.Client.Configuration;
using Grpc.Net.Compression;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using NumSharp;
using OptunaSharp.Collections;
using OptunaSharp.Distributions;
using OptunaSharp.Internal;
using OptunaSharp.Samplers;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;
using OptunaSharp.Tests.Storages;

namespace OptunaSharp.Tests.Storage;

/// <summary>A storage server on a port of its own, which a test can stop and start again over the same storage, as a rolling update does.</summary>
internal sealed class TestServer : IDisposable
{
    private readonly Func<WebApplication> _make;
    private WebApplication? _app;

    private TestServer(Func<WebApplication> make)
    {
        _make = make;
        Start();
    }

    /// <summary>An OptunaSharp server.</summary>
    /// <param name="storage">The storage; stays the test's.</param>
    /// <param name="port">The port on the loopback.</param>
    /// <param name="change">Changes to the settings, or null.</param>
    /// <returns>The running server.</returns>
    public static TestServer Over(BaseStorage storage, int port, Action<GrpcProxyServerOptions>? change = null)
        => new(() =>
        {
            var settings = new GrpcProxyServerOptions { Host = "127.0.0.1", Port = port };
            change?.Invoke(settings);
            return GrpcProxyServer.MakeServer(storage, settings);
        });

    /// <summary>
    ///     The service without anything that OptunaSharp's server adds: it does not recognize a repeated call, just as Python's
    ///     server and a server that was started a moment ago.
    /// </summary>
    /// <param name="storage">The storage; stays the test's.</param>
    /// <param name="port">The port on the loopback.</param>
    /// <returns>The running server.</returns>
    public static TestServer Forgetful(BaseStorage storage, int port)
        => new(() =>
        {
            var builder = WebApplication.CreateSlimBuilder();
            builder.Logging.ClearProviders();
            builder.WebHost.ConfigureKestrel(o => o.Listen(IPAddress.Loopback, port, l => l.Protocols = HttpProtocols.Http2));
            builder.Services.AddGrpc();
            builder.Services.AddSingleton(storage);
            var app = builder.Build();
            app.MapGrpcService<OptunaStorageProxyService>();
            return app;
        });

    /// <summary>A free port of the loopback.</summary>
    /// <returns>The port; nothing listens on it.</returns>
    public static int FreePort()
    {
        var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;
        listener.Stop();
        return port;
    }

    /// <summary>Starts a new server with the same settings.</summary>
    public void Start()
    {
        _app = _make();
        _app.StartAsync().GetAwaiter().GetResult();
    }

    /// <summary>Stops the server in the orderly way: it finishes the calls it is working on and closes its connections.</summary>
    public void Stop()
    {
        if (_app is null)
            return;
        _app.StopAsync().GetAwaiter().GetResult();
        _app.DisposeAsync().AsTask().GetAwaiter().GetResult();
        _app = null;
    }

    /// <summary>Stops the server.</summary>
    public void Dispose() => Stop();
}

/// <summary>
///     What a worker behind <see cref="GrpcStorageProxy" /> does when its server is replaced, dies, loses an answer or objects to
///     its pings, and how its connection is set up (production review 2026-12-25: NET-4, NET-8, NET-12, NET-21).
/// </summary>
[TestClass]
public class GrpcOutageTests
{
    [TestMethod]
    [DataRow(false)]
    [DataRow(true)]
    public void LostReport_VerifiesTheExactObjectiveBits(bool replaced)
    {
        int port = TestServer.FreePort();
        using var relay = new OutageProxy(Host, port);
        var storage = new LossyStorage(relay.Disconnect) { ReplaceReport = replaced };
        using var server = TestServer.Forgetful(storage, port);
        using var client = new GrpcStorageProxy(Host, relay.Port);
        int trial = client.CreateNewTrial(client.CreateNewStudy([StudyDirection.Minimize], "report"));
        storage.LoseTheNextAnswer();
        if (replaced)
            Assert.AreEqual(StatusCode.Aborted,
                Assert.ThrowsExactly<RpcException>(() => client.SetTrialIntermediateValue(trial, 3, 0.5)).StatusCode);
        else
            client.SetTrialIntermediateValue(trial, 3, 0.5);
        Assert.AreEqual(1, storage.Reports);
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(replaced ? Math.BitIncrement(0.5) : 0.5),
            BitConverter.DoubleToInt64Bits(storage.GetTrial(trial).IntermediateValues[3]));
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void TransientCancellation_AnAdmittedTrialCanStillFinish(bool grpc)
    {
        int port = TestServer.FreePort();
        using var server = grpc ? TestServer.Over(new InMemoryStorage(), port) : null;
        using var proxy = grpc ? new GrpcStorageProxy(Host, port) : null;
        using var sqlite = grpc ? null : new RDBStorage("sqlite:///:memory:");
        using var source = new CancellationTokenSource();
        var study = Optuna.CreateStudy(storage: (BaseStorage?)proxy ?? sqlite!, sampler: new RandomSampler(3));
        Assert.ThrowsExactly<OperationCanceledException>(() => study.Optimize(t =>
        {
            source.Cancel();
            return t.SuggestFloat("x", 0, 1);
        }, nTrials: 2, ct: source.Token));
        Assert.AreEqual(TrialState.Complete, study.Trials.Single().State);
    }

    [TestMethod]
    public void TransientUnary_SilentPeerCannotHoldAReadPastItsBudget()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var relay = new OutageProxy(Host, port);
        using var client = new GrpcStorageProxy(Host, relay.Port) { OutageTolerance = TimeSpan.FromMilliseconds(350) };
        client.WaitServerReady(TimeSpan.FromSeconds(15));
        relay.Freeze();
        using var release = new Timer(_ => relay.Disconnect(), null, 2500, -1);
        var elapsed = Stopwatch.StartNew();
        Assert.ThrowsExactly<RpcException>(() => client.GetAllStudies());
        Assert.IsTrue(elapsed.Elapsed < TimeSpan.FromSeconds(2), $"Read was held for {elapsed.Elapsed}.");
    }

    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void TransientUnary_ReplyLossCannotOverwriteANewerAttribute(bool remembers)
    {
        int port = TestServer.FreePort();
        using var relay = new OutageProxy(Host, port);
        var storage = new LossyStorage(relay.Disconnect);
        using var server = remembers ? TestServer.Over(storage, port) : TestServer.Forgetful(storage, port);
        using var client = new GrpcStorageProxy(Host, relay.Port);
        int id = client.CreateNewStudy([StudyDirection.Minimize], "s");
        storage.LoseTheNextAnswer();
        if (remembers)
            client.SetStudyUserAttr(id, "owner", "original");
        else
            Assert.AreEqual(StatusCode.Aborted,
                Assert.ThrowsExactly<RpcException>(() => client.SetStudyUserAttr(id, "owner", "original")).StatusCode);
        Assert.AreEqual("successor", storage.GetStudyUserAttrs(id)["owner"]);
        Assert.AreEqual(1, storage.Lost);
    }

    [TestMethod]
    public void TransientBind_RecoversAfterOldServerReleasesTheEndpoint()
    {
        // Load Kestrel before measuring the interval between two binds.
        using (var warm = GrpcProxyServer.MakeServer(new InMemoryStorage(), Host, 0))
        {
            warm.Start();
            warm.StopAsync().GetAwaiter().GetResult();
        }
        using var previous = new TcpListener(IPAddress.Loopback, 0);
        previous.Start();
        int port = ((IPEndPoint)previous.LocalEndpoint).Port;
        using var release = new Timer(_ => previous.Stop(), null, 350, -1);
        using var app = GrpcProxyServer.StartOwned(new InMemoryStorage(), new GrpcProxyServerOptions { Host = Host, Port = port });
        try
        {
            using var client = new GrpcStorageProxy(Host, port);
            Assert.AreEqual(0, client.GetAllStudies().Count);
        }
        finally { app.StopAsync().GetAwaiter().GetResult(); }
    }

    [TestMethod]
    public void TransientReadiness_StopsOnCallerCancellation()
    {
        using var client = new GrpcStorageProxy(Host, TestServer.FreePort());
        using var stop = new CancellationTokenSource(80);
        using var scope = OutageWatch.UseStopToken(stop.Token);
        Assert.ThrowsExactly<OperationCanceledException>(() => client.WaitServerReady(TimeSpan.FromSeconds(2)));
    }

    [TestMethod]
    public void TransientStartup_FirstUnaryRpcCanReachARecoveringEndpoint()
    {
        var backend = new InMemoryStorage();
        int port = TestServer.FreePort();
        using var server = TestServer.Over(backend, port);
        using var route = new OutageProxy(Host, port);
        using var client = new GrpcStorageProxy(Host, route.Port);
        route.StopFor(TimeSpan.FromMilliseconds(300));
        int study = client.CreateNewStudy(new[] { StudyDirection.Minimize }, "startup");
        Assert.AreEqual(study, backend.GetStudyIdFromName("startup"));
        Assert.AreEqual(1, backend.GetAllStudies().Count);
    }

    [TestMethod]
    [DataRow(StatusCode.Unimplemented)]
    [DataRow(StatusCode.Unavailable)]
    [DataRow(StatusCode.Cancelled)]
    [DataRow(StatusCode.Unavailable, true)]
    public void EarlyCoordinationReply_PreservesTheServersFinalStatus(StatusCode status, bool reset = false)
    {
        // A server can reject the method from the headers before HTTP/2 sends
        // the request body. The writer is cancelled even for an older server.
        var final = new Status(status, "server response");
        using var call = new AsyncDuplexStreamingCall<byte[], byte[]>(
            new CancelledWriter(reset), new EarlyReply(final), Task.FromResult(new Metadata()),
            () => final, () => new Metadata(), () => { });
        var error = Assert.ThrowsExactly<RpcException>(() => GrpcStudyOperation.RequestGrant(call, new byte[5], default));
        Assert.AreEqual(status, error.StatusCode);
    }

    private sealed class CancelledWriter(bool reset) : IClientStreamWriter<byte[]>
    {
        public WriteOptions? WriteOptions { get; set; }
        public Task CompleteAsync() => Task.CompletedTask;
        public Task WriteAsync(byte[] message) => Task.FromException(reset
            ? new IOException("The request was aborted.") : new RpcException(new Status(StatusCode.Cancelled, "")));
    }

    private sealed class EarlyReply(Status status) : IAsyncStreamReader<byte[]>
    {
        public byte[] Current => throw new InvalidOperationException();
        public Task<bool> MoveNext(CancellationToken cancellationToken) => Task.FromException<bool>(new RpcException(status));
    }

    [TestMethod]
    [DataRow("reconnect")]
    [DataRow("restart")]
    [DataRow("expired")]
    [DataRow("offline")]
    [DataRow("before-write")]
    [DataRow("competing")]
    [DataRow("replacement")]
    [DataRow("no-wait")]
    public void InterruptedTell_ResumesOnlyAnUncontestedGrantOnTheSameStore(string mode)
    {
        var backend = new InMemoryStorage();
        int port = TestServer.FreePort();
        using var server = TestServer.Over(backend, port);
        using var relay = new OutageProxy(Host, port);
        using var route = new InterruptingRoute(relay);
        using var client = new GrpcStorageProxy(Host, relay.Port, options =>
        {
            if (mode == "before-write")
                options.HttpHandler = route;
        })
        {
            OutageTolerance = mode == "no-wait" ? TimeSpan.Zero : TimeSpan.FromSeconds(mode == "offline" ? 18 : 6)
        };
        var other = new InMemoryStorage();
        int alternate = TestServer.FreePort();
        using var replacement = TestServer.Over(other, alternate);
        var foreign = Optuna.CreateStudy(storage: other, studyName: "same");
        foreign.Ask();
        bool intervened = false;
        var sampler = new InterruptingSampler(id =>
        {
            if (mode == "offline")
                relay.Stop();
            else if (mode == "before-write")
                route.Armed = true;
            else if (mode == "restart")
            {
                var clock = Stopwatch.StartNew();
                server.Stop();
                Assert.IsTrue(clock.Elapsed < TimeSpan.FromSeconds(7), "A failed renewal stranded server shutdown.");
                server.Start();
            }
            else if (mode == "reconnect")
                relay.StopFor(TimeSpan.FromMilliseconds(350));
            else
            {
                if (mode == "replacement")
                    relay.Redirect(Host, alternate);
                relay.Disconnect();
                if (mode == "expired")
                    Thread.Sleep(TimeSpan.FromSeconds(OperationHeartbeat.IdleSeconds + 1));
                if (mode == "competing")
                {
                    using var peer = new GrpcStorageProxy(Host, port);
                    using var tookOver = peer.AcquireOperation("tell", id, default);
                    Assert.IsNotNull(tookOver);
                }
            }
            intervened = true;
        });
        var study = Optuna.CreateStudy(storage: client, sampler: sampler, studyName: "same");
        study.Ask();
        double value = Math.BitIncrement(0.125);
        var elapsed = Stopwatch.StartNew();
        var failure = Record.Exception(() => study.Tell(0, value));
        if (mode == "offline")
            Assert.IsTrue(elapsed.Elapsed < TimeSpan.FromSeconds(13), "A dead endpoint kept this worker past the grant lifetime.");
        Assert.IsTrue(intervened);
        Assert.AreEqual(1, sampler.Calls);
        Assert.AreEqual(TrialState.Running, foreign.Trials.Single().State);
        var saved = Optuna.LoadStudy("same", backend).Trials.Single();
        if (mode == "before-write")
            Assert.IsFalse(route.Armed);
        if (mode is "reconnect" or "restart" or "before-write")
        {
            Assert.IsNull(failure, failure?.ToString());
            Assert.AreEqual(TrialState.Complete, saved.State);
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(value), BitConverter.DoubleToInt64Bits(saved.Value!.Value));
        }
        else
        {
            Assert.IsNotNull(failure);
            Assert.AreEqual(TrialState.Running, saved.State);
        }
    }

    private sealed class InterruptingRoute(OutageProxy relay)
        : DelegatingHandler(new SocketsHttpHandler { UseProxy = false, EnableMultipleHttp2Connections = true })
    {
        public volatile bool Armed;
        protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken stop)
        {
            if (Armed && request.RequestUri!.AbsolutePath.EndsWith("/SetTrialStateValues", StringComparison.Ordinal))
            {
                Armed = false;
                relay.StopFor(TimeSpan.FromMilliseconds(350));
                throw new HttpRequestException("The endpoint disconnected before receiving the write.");
            }
            return base.SendAsync(request, stop);
        }
    }

    private sealed class InterruptingSampler(Action<int> interrupt) : RandomSampler(7)
    {
        public int Calls;
        public override void AfterTrial(Study study, FrozenTrial trial, TrialState state, IReadOnlyList<double>? values)
        {
            Calls++;
            interrupt(trial.TrialId);
        }
    }

    private const string Host = "127.0.0.1";

    /// <summary>
    ///     A server that is replaced in the orderly way, and one that is cut off, cost four busy workers nothing: every trial is
    ///     finished once, with the value of its own parameter, and the log says once that the server is away and once that it is back.
    /// </summary>
    /// <param name="orderly">Whether the server is stopped as Kubernetes stops it, or its connections break.</param>
    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void AServerThatIsReplaced_CostsNoTrial(bool orderly)
    {
        int port = TestServer.FreePort();
        var storage = new InMemoryStorage();
        using var server = TestServer.Over(storage, port);
        using var relay = new OutageProxy(Host, port);
        using var proxy = new GrpcStorageProxy(Host, orderly ? port : relay.Port);
        using var log = new LogCapture();
        var study = Optuna.CreateStudy(storage: proxy, studyName: "study", sampler: new RandomSampler(0));
        Task? outage = null;
        // Long enough that calls meet a closed port, which Windows takes two seconds to report.
        var away = TimeSpan.FromSeconds(OperatingSystem.IsWindows() ? 5 : 1.5);

        study.Optimize(trial =>
        {
            double x = trial.SuggestFloat("x", -10, 10);
            if (trial.Number == 10)
            {
                outage = Task.Run(() =>
                {
                    if (!orderly)
                    {
                        relay.StopFor(away);
                        return;
                    }
                    server.Stop();
                    Thread.Sleep(away);
                    server.Start();
                });
            }
            Thread.Sleep(20);
            trial.Report(x, 0);
            return x * x;
        }, nTrials: 60, nJobs: 4);

        outage!.Wait(TimeSpan.FromSeconds(20)).Should().BeTrue();
        List<FrozenTrial> trials = storage.GetAllTrials(storage.GetStudyIdFromName("study"));
        trials.Select(t => t.Number).Should().Equal(Enumerable.Range(0, 60));
        trials.Should().OnlyContain(t => t.State == TrialState.Complete);
        trials.Should().OnlyContain(t => t.Value == (double)t.Params["x"]! * (double)t.Params["x"]!);
        string[] lines = log.Lines.Where(l => l.Contains("Storage server at")).ToArray();
        lines.Should().HaveCount(2);
        lines[0].Should().StartWith($"Storage server at {Host}:{(orderly ? port : relay.Port)} does not answer (")
            .And.Contain("refused").And.EndWith("Running trials are kept, and their results are stored when it is back; giving up after 5 min.");
        lines[1].Should().Contain(" answers again after ");
    }

    /// <summary>
    ///     The answers to writes get lost after the server has carried them out. Nothing is done twice and nothing is reported that
    ///     is not so, whether the server recognizes the repeated call or the client has to look for what it did.
    /// </summary>
    /// <param name="remembers">Whether the server recognizes repeated calls.</param>
    [TestMethod]
    [DataRow(true)]
    [DataRow(false)]
    public void ALostAnswer_DoesNotRepeatTheWrite(bool remembers)
    {
        int port = TestServer.FreePort();
        using var relay = new OutageProxy(Host, port);
        var storage = new LossyStorage(relay.Disconnect);
        using var server = remembers ? TestServer.Over(storage, port) : TestServer.Forgetful(storage, port);
        using var proxy = new GrpcStorageProxy(Host, relay.Port);
        proxy.WaitServerReady(TimeSpan.FromSeconds(15));

        storage.LoseTheNextAnswer();
        int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Maximize, StudyDirection.Minimize }, "study");
        storage.GetAllStudies().Should().ContainSingle().Which.StudyId.Should().Be(studyId);

        // Somebody else's trial with the same parameters is not taken for ours.
        FrozenTrial Result(double y) => FrozenTrial.CreateTrial(
            values: new[] { 1.5, y }, userAttrs: new OrderedDict<string, object?> { ["host"] = "a" },
            @params: new OrderedDict<string, object?> { ["x"] = 0.5, ["c"] = "b" },
            distributions: new OrderedDict<string, BaseDistribution>
            {
                ["x"] = new FloatDistribution(0, 1),
                ["c"] = new CategoricalDistribution(new CategoricalChoice[] { "a", "b" }),
            });
        proxy.CreateNewTrial(studyId, Result(1));
        storage.LoseTheNextAnswer();
        int added = proxy.CreateNewTrial(studyId, Result(2));
        storage.GetAllTrials(studyId).Should().HaveCount(2);
        storage.GetTrial(added).Values.Should().Equal(1.5, 2);

        int running = proxy.CreateNewTrial(studyId);
        storage.LoseTheNextAnswer();
        proxy.SetTrialStateValues(running, TrialState.Complete, new[] { 3.0, 4.0 }).Should().BeTrue();
        storage.GetTrial(running).Values.Should().Equal(3, 4);

        storage.LoseTheNextAnswer();
        proxy.DeleteStudy(studyId);
        storage.GetAllStudies().Should().BeEmpty();
        storage.Lost.Should().Be(4, "every one of these answers was lost");
    }

    /// <summary>
    ///     A trial created without a template, and a waiting trial that a worker takes, cannot be recognized afterwards: only the
    ///     server can say that the call was carried out before. An OptunaSharp server does.
    /// </summary>
    [TestMethod]
    public void ALostAnswer_ToAskingForATrial_IsGivenAgain()
    {
        int port = TestServer.FreePort();
        using var relay = new OutageProxy(Host, port);
        var storage = new LossyStorage(relay.Disconnect);
        using var server = TestServer.Over(storage, port);
        using var proxy = new GrpcStorageProxy(Host, relay.Port);
        int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");

        storage.LoseTheNextAnswer();
        int running = proxy.CreateNewTrial(studyId);
        storage.GetAllTrials(studyId).Should().ContainSingle().Which.TrialId.Should().Be(running);

        int waiting = proxy.CreateNewTrial(studyId, FrozenTrial.CreateTrial(state: TrialState.Waiting));
        storage.LoseTheNextAnswer();
        proxy.SetTrialStateValues(waiting, TrialState.Running).Should().BeTrue("this worker has taken it");
        proxy.SetTrialStateValues(waiting, TrialState.Running).Should().BeFalse("it is taken");
        storage.Lost.Should().Be(2);
    }

    /// <summary>
    ///     An unacknowledged creation on a server without replay support must not allocate a second trial.
    /// </summary>
    [TestMethod]
    [TestCategory("Misaligned")]
    public void ALostAnswer_FromAServerThatForgets_LeavesOnlyOneTrial()
    {
        int port = TestServer.FreePort();
        using var relay = new OutageProxy(Host, port);
        var storage = new LossyStorage(relay.Disconnect);
        using var server = TestServer.Forgetful(storage, port);
        using var proxy = new GrpcStorageProxy(Host, relay.Port);
        int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");

        storage.LoseTheNextAnswer();
        var failure = Record.Exception(() => proxy.CreateNewTrial(studyId));

        List<FrozenTrial> trials = storage.GetAllTrials(studyId);
        trials.Should().ContainSingle();
        Assert.IsInstanceOfType<RpcException>(failure);
        Assert.AreEqual(StatusCode.Aborted, ((RpcException)failure).StatusCode);
        trials[0].Params.Should().BeEmpty();
        trials[0].State.Should().Be(TrialState.Running);
    }

    /// <summary>
    ///     A server whose machine has died says nothing: its connection stays open and every packet is lost. The pings find out, and
    ///     the call is made again on a new connection, which reaches the machine that has taken over.
    /// </summary>
    [TestMethod]
    public void AServerWhoseMachineDied_IsNoticed()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var relay = new OutageProxy(Host, port);
        using var proxy = new GrpcStorageProxy(
            Host, relay.Port, configureChannel: null, new PingRhythm(TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(1)));
        int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");

        relay.Freeze();
        var clock = Stopwatch.StartNew();
        proxy.GetStudyNameFromId(studyId).Should().Be("study");
        clock.Elapsed.Should().BeGreaterThan(TimeSpan.FromSeconds(1)).And.BeLessThan(TimeSpan.FromSeconds(15));
    }

    /// <summary>
    ///     Python's server cuts a call off when the client has asked four times whether it is still there (the interop suite does it with
    ///     a real one). The call is made again on a channel that asks every few minutes only, and so are all later ones.
    /// </summary>
    [TestMethod]
    public void AServerThatObjectsToPings_IsAskedLessOften()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port,
            settings => settings.ConfigureGrpc = grpc => grpc.Interceptors.Add<ObjectsToPings>());
        ObjectsToPings.Objections = 0;
        using var proxy = new GrpcStorageProxy(Host, port);
        int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");
        ProxyConnection.Link first = proxy.Connection.Current;

        ObjectsToPings.Objections = 1;
        proxy.GetStudyNameFromId(studyId).Should().Be("study");
        ProxyConnection.Link second = proxy.Connection.Current;
        second.Should().NotBeSameAs(first);

        ObjectsToPings.Objections = 1;
        proxy.GetStudyNameFromId(studyId).Should().Be("study");
        proxy.Connection.Current.Should().BeSameAs(second, "it can hardly ask less often");
    }

    /// <summary>A wrong address shows when the worker starts, and not after five minutes, and the message says what is wrong.</summary>
    [TestMethod]
    public void AWrongAddress_FailsAtOnce()
    {
        using var log = new LogCapture();
        using var proxy = new GrpcStorageProxy(Host, TestServer.FreePort());
        var clock = Stopwatch.StartNew();
        ((Action)(() => Optuna.CreateStudy(storage: proxy))).Should().Throw<RpcException>()
            .Which.Status.DebugException!.ToString().Should().Contain("refused");
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
        log.Lines.Should().BeEmpty();
    }

    /// <summary>
    ///     The server's first answer ends the start, also when it is a refusal: a worker that found that its study exists already,
    ///     or not yet, waits for the server from then on.
    /// </summary>
    [TestMethod]
    public void ARefusal_ShowsThatTheServerIsThere()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var proxy = new GrpcStorageProxy(Host, port);
        ((Action)(() => proxy.GetStudyIdFromName("study"))).Should().Throw<KeyError>();

        server.Stop();
        _ = Task.Delay(1000).ContinueWith(_ => server.Start(), TaskScheduler.Default);
        proxy.GetAllStudies().Should().BeEmpty();
    }

    /// <summary>Without a waiting time the proxy does what Python's does: the call that meets the outage fails.</summary>
    [TestMethod]
    public void SwitchedOff_NothingWaits()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var proxy = new GrpcStorageProxy(Host, port) { OutageTolerance = TimeSpan.Zero };
        proxy.OutageTolerance.Should().Be(TimeSpan.Zero);
        proxy.GetAllStudies().Should().BeEmpty();
        server.Stop();

        using var log = new LogCapture();
        var clock = Stopwatch.StartNew();
        ((Action)(() => proxy.GetAllStudies())).Should().Throw<RpcException>().Which.StatusCode.Should().BeOneOf(StatusCode.Unavailable, StatusCode.Internal);
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
        log.Lines.Should().BeEmpty();
        ((Action)(() => _ = new GrpcStorageProxy(Host, port) { OutageTolerance = TimeSpan.FromSeconds(-1) }))
            .Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>When the server does not come back in time, the call fails with the last attempt's error, and the log says so.</summary>
    [TestMethod]
    public void AfterTheWaitingTime_ItGivesUp()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var proxy = new GrpcStorageProxy(Host, port) { OutageTolerance = TimeSpan.FromSeconds(1.5) };
        proxy.GetAllStudies().Should().BeEmpty();
        server.Stop();

        using var log = new LogCapture();
        ((Action)(() => proxy.GetAllStudies())).Should().Throw<RpcException>();
        log.Lines.Should().HaveCount(2);
        log.Lines[1].Should().StartWith($"Storage server at {Host}:{port} did not come back within 1.5 s (").And.Contain("refused");
    }

    /// <summary>The log names what a person can act on, wherever the library has put it.</summary>
    [TestMethod]
    public void TheReasonForAnOutage_IsReadable()
    {
        static string Reason(StatusCode code, string detail, Exception? cause = null)
            => GrpcFailures.Reason(new RpcException(new Status(code, detail, cause)));
        static HttpProtocolException Http2(long code) => new(code, $"The HTTP/2 server closed the connection. HTTP/2 error code {code}.", null);

        Reason(StatusCode.Unavailable, "Error connecting to subchannel.", new SocketException((int)SocketError.ConnectionRefused)).Should().Contain("refused");
        Reason(StatusCode.Unavailable, "Error connecting to subchannel.", new TimeoutException(
            "A connection could not be established within the configured ConnectTimeout.", new OperationCanceledException())).Should().Be("no answer to the attempt to connect");
        Reason(StatusCode.Internal, "Error starting gRPC call.", new HttpRequestException("An HTTP/2 connection failed.", Http2(0))).Should().Be("it closed the connection");
        Reason(StatusCode.Internal, "Error starting gRPC call.", Http2(1)).Should().Be("the connection broke, or a ping was not answered");
        Reason(StatusCode.Unavailable, "no healthy upstream").Should().Be("no healthy upstream");
        Reason(StatusCode.DeadlineExceeded, "").Should().Be("DeadlineExceeded");
    }

    /// <summary>
    ///     Two objectives in Python share a proxy while the server is away: neither waits for the trial cache's lock with the GIL in
    ///     hand, which the other one needs back before it can let go of that lock.
    /// </summary>
    [TestMethod]
    public void WithPythonObjectives_AnOutageDoesNotLockTheWorkersUp()
    {
        using var gil = new StandInGil();
        var watch = new OutageWatch("server", TimeSpan.FromSeconds(30));
        var cache = new GrpcClientCache(_ => watch.Run(
            attempt => attempt == 0 ? throw new IOException("Connection refused") : new OptunaSharp.Storages.Grpc.Protobuf.GetTrialsReply(),
            _ => StorageFailure.Outage));
        gil.TwoObjectivesInAnOutage(() => cache.GetAllTrials(studyId: 1, states: null).Should().BeEmpty());
    }

    /// <summary>
    ///     A study whose trials exceed the library's 4 MB can be opened with the options that a TLS address needs. A limit that the
    ///     caller has set holds, and exceeding it is an answer, not an outage.
    /// </summary>
    [TestMethod]
    public void TheAddressConstructor_ReadsRepliesOfAnySize_UnlessTheCallerLimitsThem()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        using var writer = new GrpcStorageProxy(Host, port);
        int studyId = writer.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");
        string large = new('x', 5 * 1024 * 1024);
        writer.SetTrialUserAttr(writer.CreateNewTrial(studyId), "large", large);

        var options = new GrpcChannelOptions { Credentials = ChannelCredentials.Insecure };
        using (var reader = new GrpcStorageProxy($"http://{Host}:{port}", options))
            reader.GetAllTrials(studyId).Should().ContainSingle().Which.UserAttrs["large"].Should().Be(large);
        options.MaxReceiveMessageSize.Should().Be(4 * 1024 * 1024, "the caller's object is not changed");
        options.HttpHandler.Should().BeNull();

        options.MaxReceiveMessageSize = 1024 * 1024;
        using var limited = new GrpcStorageProxy($"http://{Host}:{port}", options);
        limited.GetStudyNameFromId(studyId).Should().Be("study");
        var clock = Stopwatch.StartNew();
        ((Action)(() => limited.GetAllTrials(studyId))).Should().Throw<RpcException>().Which.StatusCode.Should().Be(StatusCode.ResourceExhausted);
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
    }

    /// <summary>
    ///     Every option that the caller sets reaches the channel. The options are copied by hand, so a property that a new version of
    ///     Grpc.Net.Client brings fails this test until it is copied, too.
    /// </summary>
    [TestMethod]
    public void TheCallersOptions_AreAllKept()
    {
        var given = new GrpcChannelOptions();
        using var services = new ServiceCollection().BuildServiceProvider();
        PropertyInfo[] properties = typeof(GrpcChannelOptions).GetProperties().Where(p => p.CanWrite).ToArray();
        foreach (PropertyInfo property in properties)
        {
            Type type = Nullable.GetUnderlyingType(property.PropertyType) ?? property.PropertyType;
            property.SetValue(given,
                type == typeof(ChannelCredentials) ? ChannelCredentials.SecureSsl
                : type == typeof(int) ? 12345
                : type == typeof(long) ? 12345L
                : type == typeof(bool) ? true
                : type == typeof(TimeSpan) ? TimeSpan.FromSeconds(7)
                : type == typeof(IList<ICompressionProvider>) ? new List<ICompressionProvider>()
                : type == typeof(ILoggerFactory) ? NullLoggerFactory.Instance
                : type == typeof(HttpClient) ? new HttpClient()
                : type == typeof(HttpMessageHandler) ? new SocketsHttpHandler()
                : type == typeof(ServiceConfig) ? new ServiceConfig()
                : type == typeof(IServiceProvider) ? services
                : type == typeof(Version) ? HttpVersion.Version30
                : type == typeof(HttpVersionPolicy) ? HttpVersionPolicy.RequestVersionOrHigher
                : throw new AssertFailedException($"Copy the new option {property.Name} in ProxyConnection.Complete, and give it a value here."));
        }

        GrpcChannelOptions kept = ProxyConnection.Complete(given);

        foreach (PropertyInfo property in properties)
            property.GetValue(kept).Should().Be(property.GetValue(given), "{0} is the caller's", property.Name);
    }

    /// <summary>What the caller has not set gets the values that suit a worker.</summary>
    [TestMethod]
    public void UntouchedOptions_AreFilledIn()
    {
        GrpcChannelOptions filled = ProxyConnection.Complete(new GrpcChannelOptions());
        filled.MaxReceiveMessageSize.Should().BeNull();
        filled.MaxReconnectBackoff.Should().Be(TimeSpan.FromSeconds(2));
        filled.InitialReconnectBackoff.Should().Be(TimeSpan.FromSeconds(0.5));

        using SocketsHttpHandler handler = ProxyConnection.CreateHandler(new Uri("https://storage"), cleartext: false, PingRhythm.Usual);
        handler.EnableMultipleHttp2Connections.Should().BeTrue();
        handler.KeepAlivePingPolicy.Should().Be(HttpKeepAlivePingPolicy.WithActiveRequests);
        handler.KeepAlivePingDelay.Should().Be(TimeSpan.FromSeconds(20));
        handler.KeepAlivePingTimeout.Should().Be(TimeSpan.FromSeconds(20));
        handler.ConnectTimeout.Should().Be(TimeSpan.FromSeconds(10));
        PingRhythm.Rare.Delay.Should().BeGreaterThan(TimeSpan.FromMinutes(5), "grpc's own server allows one ping in five minutes");
    }

    /// <summary>
    ///     In a container with <c>http_proxy</c> the cleartext client goes straight to its server, because .NET cannot take the
    ///     detour. A TLS client leaves the way through the proxy to .NET. (The variables themselves are read once per process, so the
    ///     test sets what .NET makes of them; the reproduction of NET-21 uses real ones.)
    /// </summary>
    [TestMethod]
    [DoNotParallelize]
    public void AForwardProxy_IsNotInTheWay()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port);
        IWebProxy previous = HttpClient.DefaultProxy;
        try
        {
            HttpClient.DefaultProxy = new WebProxy($"http://{Host}:{TestServer.FreePort()}");

            using var channel = GrpcChannel.ForAddress($"http://{Host}:{port}");
            using var plain = new GrpcStorageProxy(channel);
            ((Action)(() => plain.GetAllStudies())).Should().Throw<RpcException>("a plain channel obeys the proxy, so the test means something");
            using var proxy = new GrpcStorageProxy(Host, port);
            proxy.GetAllStudies().Should().BeEmpty();

            const string tunnel = "__GrpcLoadBalancingDisabled";
            using SocketsHttpHandler tls = ProxyConnection.CreateHandler(new Uri("https://storage"), cleartext: false, PingRhythm.Usual);
            tls.UseProxy.Should().BeTrue();
            tls.Properties.Should().Contain(tunnel, true);
            HttpClient.DefaultProxy = new WebProxy($"http://{Host}:1", BypassOnLocal: false, BypassList: new[] { "storage" });
            using SocketsHttpHandler bypassed = ProxyConnection.CreateHandler(new Uri("https://storage"), cleartext: false, PingRhythm.Usual);
            bypassed.Properties.Should().NotContainKey(tunnel);
        }
        finally
        {
            HttpClient.DefaultProxy = previous;
        }
    }

    /// <summary>
    ///     Waiting for a server that starts together with its workers: it ends when the server answers, also over a handler of the
    ///     caller's own, which the library cannot ask whether it is connected; and when the time is up it says what was in the way.
    /// </summary>
    [TestMethod]
    public void WaitServerReady_WaitsForAnAnswer()
    {
        int port = TestServer.FreePort();
        using var proxy = new GrpcStorageProxy($"http://{Host}:{port}", new GrpcChannelOptions
        {
            HttpHandler = new HttpClientHandler(), DisposeHttpClient = true,
        });
        var clock = Stopwatch.StartNew();
        var patience = TimeSpan.FromSeconds(OperatingSystem.IsWindows() ? 5 : 1); // Windows takes two seconds to report a refusal
        proxy.Invoking(p => p.WaitServerReady(patience)).Should().Throw<TimeoutException>().WithMessage("GRPC connection timeout")
            .Which.InnerException!.ToString().Should().Contain("refused");
        clock.Elapsed.Should().BeLessThan(patience + TimeSpan.FromSeconds(4));

        TestServer? server = null;
        Task starting = Task.Delay(700).ContinueWith(_ => server = TestServer.Over(new InMemoryStorage(), port), TaskScheduler.Default);
        try
        {
            proxy.WaitServerReady(TimeSpan.FromSeconds(20));
            proxy.GetAllStudies().Should().BeEmpty();
        }
        finally
        {
            starting.Wait();
            server!.Dispose();
        }
        proxy.Dispose();
        proxy.Invoking(p => p.WaitServerReady(TimeSpan.FromSeconds(1))).Should().Throw<ObjectDisposedException>();
    }

    /// <summary>
    ///     The attempt that the end of the time cuts short says only that it was cut short. What an attempt before it met says why
    ///     the server could not be reached, and that is what the caller is told.
    /// </summary>
    [TestMethod]
    public void WaitServerReady_KeepsWhatWasInTheWay_WhenItsLastAttemptIsCutShort()
    {
        int port = TestServer.FreePort();
        // Nothing listens at first. Later something takes connections and never says a word, so the attempt that meets it lasts until
        // the time is up.
        var listening = TimeSpan.FromSeconds(OperatingSystem.IsWindows() ? 3 : 0.5);
        var mute = new TcpListener(IPAddress.Loopback, port);
        using var proxy = new GrpcStorageProxy(Host, port);
        Task later = Task.Delay(listening).ContinueWith(_ => mute.Start(), TaskScheduler.Default);
        try
        {
            proxy.Invoking(p => p.WaitServerReady(listening + TimeSpan.FromSeconds(2))).Should().Throw<TimeoutException>()
                .Which.InnerException!.ToString().Should().Contain("refused");
        }
        finally
        {
            later.Wait();
            mute.Stop();
        }
    }

    /// <summary>A storage in memory that cuts the client off after it has carried out a write and before the answer is on its way.</summary>
    /// <param name="cut">Breaks the client's connection.</param>
    private sealed class LossyStorage(Action cut) : InMemoryStorage
    {
        private int _armed;

        /// <summary>How many answers were lost.</summary>
        public int Lost { get; private set; }

        /// <summary>The next of the writes below is carried out, and its answer does not arrive.</summary>
        public void LoseTheNextAnswer() => Volatile.Write(ref _armed, 1);

        public override int CreateNewStudy(IReadOnlyList<StudyDirection> directions, string? studyName = null)
            => Lose(base.CreateNewStudy(directions, studyName));

        public override void DeleteStudy(int studyId)
        {
            base.DeleteStudy(studyId);
            Lose(0);
        }

        public bool ReplaceReport { get; init; }
        public int Reports { get; private set; }

        public override void SetTrialIntermediateValue(int trialId, long step, double intermediateValue)
        {
            Reports++;
            base.SetTrialIntermediateValue(trialId, step, intermediateValue);
            if (ReplaceReport)
                base.SetTrialIntermediateValue(trialId, step, Math.BitIncrement(intermediateValue));
            Lose(0);
        }

        public override void SetStudyUserAttr(int studyId, string key, object? value)
        {
            base.SetStudyUserAttr(studyId, key, value);
            if (_armed != 0)
            {
                base.SetStudyUserAttr(studyId, key, "successor");
                Lose(0);
            }
        }

        public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null) => Lose(base.CreateNewTrial(studyId, templateTrial));

        public override bool SetTrialStateValues(int trialId, TrialState state, IReadOnlyList<double>? values = null)
            => Lose(base.SetTrialStateValues(trialId, state, values));

        private T Lose<T>(T result)
        {
            if (Interlocked.Exchange(ref _armed, 0) == 1)
            {
                Lost++;
                cut();
            }
            return result;
        }
    }

    /// <summary>Answers as Python's server does when a client pings too often.</summary>
    private sealed class ObjectsToPings : Interceptor
    {
        /// <summary>How many calls to answer so.</summary>
        public static int Objections;

        public override Task<TResponse> UnaryServerHandler<TRequest, TResponse>(
            TRequest request, ServerCallContext context, UnaryServerMethod<TRequest, TResponse> continuation)
            => Interlocked.Decrement(ref Objections) >= 0
                ? throw new RpcException(new Status(StatusCode.Unavailable, "Too many pings"))
                : continuation(request, context);
    }
}
