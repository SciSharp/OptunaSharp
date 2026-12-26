using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Threading;
using System.Threading.Tasks;
using AwesomeAssertions;
using Grpc.Core;
using Grpc.Net.Client;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Options;
using OptunaSharp.Internal;
using OptunaSharp.Storages;
using OptunaSharp.Storages.Grpc;
using ProtoApi = OptunaSharp.Storages.Grpc.Protobuf;

namespace OptunaSharp.Tests.Storage;

/// <summary>
///     How the storage server carries out its calls: what it says when the storage fails, on which threads it works, what becomes of a
///     call whose client has gone, and how it listens (production review 2026-12-25: NET-3, NET-5, NET-13, NET-15).
/// </summary>
[TestClass]
public class GrpcServerTests
{
    private const string Host = "127.0.0.1";

    /// <summary>
    ///     A storage operation that fails is in the server's log with its cause, and the client is told the message in the words of
    ///     Python's server. Before, the client read "Exception was thrown by handler." and the server printed nothing.
    /// </summary>
    [TestMethod]
    public void AFailingStorage_IsNamedInTheLogAndToTheClient()
    {
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new BrokenStorage(), port);
        using var proxy = new GrpcStorageProxy(Host, port);
        using var log = new LogCapture();
        var clock = Stopwatch.StartNew();

        RpcException told = ((Action)(() => proxy.SetStudyUserAttr(0, "k", 1))).Should().Throw<RpcException>().Which;

        told.StatusCode.Should().Be(StatusCode.Unknown);
        told.Status.Detail.Should().Be("Exception calling application: An exception is raised during the commit.");
        string line = log.Lines.Should().ContainSingle().Which;
        line.Should().StartWith("SetStudyUserAttribute failed.").And.Contain("No space left on device").And.Contain(nameof(BrokenStorage));
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10), "a failure of this kind is not waited out");
    }

    /// <summary>
    ///     A server whose database is away tells OptunaSharp's clients at once; they keep their trials and wait, and their own log names
    ///     the database. The server's log says it once, too, whatever the storage's own waiting time is.
    /// </summary>
    /// <param name="minutes">How long the storage behind the server would wait by itself.</param>
    [TestMethod]
    [DataRow(5)]
    [DataRow(0)]
    public void ADatabaseThatIsAway_IsWaitedForByTheClients(int minutes)
    {
        int port = TestServer.FreePort();
        var storage = new DatabaseBackedStorage(TimeSpan.FromMinutes(minutes));
        using var server = TestServer.Over(storage, port);
        using var proxy = new GrpcStorageProxy(Host, port);
        proxy.WaitServerReady(TimeSpan.FromSeconds(15));
        using var log = new LogCapture();

        storage.Away = true;
        Task<List<FrozenStudy>> reading = Task.Run(() => proxy.GetAllStudies());
        SpinWait.SpinUntil(() => log.Lines.Any(l => l.StartsWith("Storage server at")), TimeSpan.FromSeconds(10)).Should().BeTrue();
        SpinWait.SpinUntil(() => storage.Attempts > 3, TimeSpan.FromSeconds(10)).Should().BeTrue();
        reading.IsCompleted.Should().BeFalse();
        storage.Away = false;
        reading.Wait(TimeSpan.FromSeconds(20)).Should().BeTrue();

        log.Lines.Should().HaveCount(4);
        log.Lines.Should().Contain("PostgreSQL at db does not answer (Connection refused). The workers are told, keep their trials and wait.");
        log.Lines.Should().Contain(l => l.StartsWith(
            $"Storage server at {Host}:{port} does not answer (PostgreSQL at db does not answer: Connection refused). Running trials are kept"));
        log.Lines.Should().Contain(l => l.StartsWith("PostgreSQL at db answers again after "));
        log.Lines.Should().Contain(l => l.StartsWith($"Storage server at {Host}:{port} answers again after "));
    }

    /// <summary>A worker that starts while the database is away learns from its first call what is wrong, and does not sit there.</summary>
    [TestMethod]
    public void ADatabaseThatIsAwayAtTheStart_IsReportedAtOnce()
    {
        int port = TestServer.FreePort();
        var storage = new DatabaseBackedStorage(TimeSpan.FromMinutes(5)) { Away = true };
        using var server = TestServer.Over(storage, port);
        using var proxy = new GrpcStorageProxy(Host, port);
        var clock = Stopwatch.StartNew();
        ((Action)(() => proxy.GetAllStudies())).Should().Throw<RpcException>()
            .Which.Status.Detail.Should().Be("PostgreSQL at db does not answer: Connection refused");
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
    }

    /// <summary>
    ///     For a client that does not say that it waits (Python's, whose worker would end) the server waits for its database, and when
    ///     that does not come back in time, the client is told what is away.
    /// </summary>
    [TestMethod]
    public void ForAClientThatDoesNotWait_TheServerWaits()
    {
        int port = TestServer.FreePort();
        var storage = new DatabaseBackedStorage(TimeSpan.FromSeconds(3));
        using var server = TestServer.Over(storage, port);
        using var channel = GrpcChannel.ForAddress($"http://{Host}:{port}");
        var client = new ProtoApi.StorageService.StorageServiceClient(channel);

        storage.Away = true;
        Task<ProtoApi.GetAllStudiesReply> reading = Task.Run(() => client.GetAllStudies(new ProtoApi.GetAllStudiesRequest()));
        SpinWait.SpinUntil(() => storage.Attempts > 2, TimeSpan.FromSeconds(10)).Should().BeTrue();
        storage.Away = false;
        reading.Wait(TimeSpan.FromSeconds(20)).Should().BeTrue();

        storage.Away = true;
        RpcException told = ((Action)(() => client.GetAllStudies(new ProtoApi.GetAllStudiesRequest()))).Should().Throw<RpcException>().Which;
        told.StatusCode.Should().Be(StatusCode.Unavailable);
        told.Status.Detail.Should().Be("PostgreSQL at db does not answer: Connection refused");
    }

    /// <summary>
    ///     Storage calls run on a limited number of threads of the server's own, in turn, and leave .NET's pool to the network: many
    ///     workers that start together must not wait until the pool has grown.
    /// </summary>
    [TestMethod]
    public void StorageCalls_RunOnAFewThreadsOfTheirOwn()
    {
        int port = TestServer.FreePort();
        var storage = new SlowStorage();
        using var server = TestServer.Over(storage, port, settings => settings.MaxWorkers = 3);
        using var proxy = new GrpcStorageProxy(Host, port);

        var calls = Enumerable.Range(0, 12).Select(_ => new Thread(() => proxy.GetAllStudies()) { IsBackground = true }).ToList();
        calls.ForEach(c => c.Start());
        calls.ForEach(c => c.Join(TimeSpan.FromSeconds(20)).Should().BeTrue());

        storage.Peak.Should().Be(3);
        storage.Threads.Should().OnlyContain(t => t == "OptunaSharp storage call");
        new GrpcProxyServerOptions().MaxWorkers.Should().Be(10, "as Python's ThreadPoolExecutor(max_workers=10)");
        ((Action)(() => new GrpcProxyServerOptions { MaxWorkers = 0 }.ToString())).Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>
    ///     A call that waits for the server's database is given up when its client has gone. Otherwise it would create a trial minutes
    ///     later that nobody runs, one for each time that an ingress with a time limit cut the client off.
    /// </summary>
    [TestMethod]
    public void ACallWhoseClientHasGone_IsNotCarriedOutLater()
    {
        int port = TestServer.FreePort();
        var storage = new DatabaseBackedStorage(TimeSpan.FromMinutes(5));
        int studyId = storage.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");
        using var server = TestServer.Over(storage, port);
        using var channel = GrpcChannel.ForAddress($"http://{Host}:{port}");
        var client = new ProtoApi.StorageService.StorageServiceClient(channel);

        storage.Away = true;
        using var gone = new CancellationTokenSource(TimeSpan.FromSeconds(1));
        ((Action)(() => client.CreateNewTrial(new ProtoApi.CreateNewTrialRequest { StudyId = studyId, TemplateTrialIsNone = true },
            cancellationToken: gone.Token))).Should().Throw<RpcException>().Which.StatusCode.Should().Be(StatusCode.Cancelled);
        storage.Away = false;

        Thread.Sleep(4000); // longer than the longest pause between two attempts
        storage.GetAllTrials(studyId).Should().BeEmpty();
    }

    /// <summary>
    ///     A server that is told to stop does not wait for its database first, not even for a client that has no patience of its own.
    ///     Kubernetes would kill it after thirty seconds, with every call that it was working on.
    /// </summary>
    [TestMethod]
    public void AServerThatIsToldToStop_DoesNotWaitForItsDatabase()
    {
        int port = TestServer.FreePort();
        var storage = new DatabaseBackedStorage(TimeSpan.FromMinutes(5));
        using var server = TestServer.Over(storage, port);
        using var channel = GrpcChannel.ForAddress($"http://{Host}:{port}");
        var client = new ProtoApi.StorageService.StorageServiceClient(channel);

        storage.Away = true;
        Task reading = Task.Run(() => client.GetAllStudies(new ProtoApi.GetAllStudiesRequest()));
        SpinWait.SpinUntil(() => storage.Attempts > 1, TimeSpan.FromSeconds(20)).Should().BeTrue();
        var clock = Stopwatch.StartNew();
        server.Stop();
        clock.Elapsed.Should().BeLessThan(TimeSpan.FromSeconds(10));
        ((Action)(() => reading.GetAwaiter().GetResult())).Should().Throw<RpcException>().Which.StatusCode.Should().Be(StatusCode.Unavailable);
    }

    /// <summary>
    ///     TLS on the server's own port: a client that trusts the certificate gets through, and one without encryption finds no open
    ///     door beside it.
    /// </summary>
    [TestMethod]
    public void TheListener_CanSpeakTlsOnly()
    {
        using X509Certificate2 certificate = SelfSigned("localhost");
        int port = TestServer.FreePort();
        using var server = TestServer.Over(new InMemoryStorage(), port,
            settings => settings.ConfigureListener = listen => listen.UseHttps(certificate));

        using var secure = new GrpcStorageProxy($"https://{Host}:{port}", new GrpcChannelOptions
        {
            HttpHandler = new SocketsHttpHandler
            {
                SslOptions = { RemoteCertificateValidationCallback = (_, shown, _, _) => shown?.GetCertHashString() == certificate.GetCertHashString() },
            },
            DisposeHttpClient = true,
        });
        secure.GetAllStudies().Should().BeEmpty();
        using var open = new GrpcStorageProxy(Host, port);
        ((Action)(() => open.GetAllStudies())).Should().Throw<RpcException>();
    }

    /// <summary>
    ///     Requests that an ingress forwards with the client's <c>https</c> scheme are accepted; Kestrel's own setting resets them
    ///     without a word. (The reproduction of NET-5 sends some through Envoy.)
    /// </summary>
    [TestMethod]
    public void TheServer_AcceptsTheSchemeOfAnIngress()
    {
        using var app = (IDisposable)GrpcProxyServer.MakeServer(new InMemoryStorage(), Host, TestServer.FreePort());
        ((WebApplication)app).Services.GetRequiredService<IOptions<KestrelServerOptions>>().Value.AllowAlternateSchemes.Should().BeTrue();
    }

    /// <summary>
    ///     In a host of the application's own the storage service works as in <see cref="GrpcProxyServer" />: messages of any size,
    ///     threads of its own, failures explained. A limit that the application has set for its gRPC services holds, and registering
    ///     the service twice does no harm.
    /// </summary>
    /// <param name="limit">The application's limit for messages it receives, or 0 for none.</param>
    /// <param name="fromContainer">Whether the storage is one that the application has registered itself, here one per request.</param>
    [TestMethod]
    [DataRow(0, false)]
    [DataRow(1024 * 1024, false)]
    [DataRow(0, true)]
    public void AnApplicationsOwnHost_ServesLikeTheServer(int limit, bool fromContainer)
    {
        int port = TestServer.FreePort();
        var storage = new SlowStorage();
        var builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.ConfigureKestrel(o => o.Listen(IPAddress.Loopback, port, l => l.Protocols = HttpProtocols.Http2));
        if (limit > 0)
            builder.Services.AddGrpc(o => o.MaxReceiveMessageSize = limit);
        if (fromContainer)
        {
            builder.Services.AddScoped<BaseStorage>(_ => storage);
            builder.Services.AddOptunaStorageProxy();
        }
        else
        {
            builder.Services.AddOptunaStorageProxy(storage);
        }
        builder.Services.AddOptunaStorageProxy(storage, maxWorkers: 1);
        var app = builder.Build();
        app.MapOptunaStorageProxy();
        app.StartAsync().GetAwaiter().GetResult();
        try
        {
            using var proxy = new GrpcStorageProxy(Host, port);
            int studyId = proxy.CreateNewStudy(new[] { StudyDirection.Minimize }, "study");
            proxy.GetAllStudies().Should().ContainSingle();
            storage.Threads.Should().OnlyContain(t => t == "OptunaSharp storage call");

            Action large = () => proxy.SetStudyUserAttr(studyId, "large", new string('x', 5 * 1024 * 1024));
            if (limit > 0)
                large.Should().Throw<RpcException>().Which.StatusCode.Should().Be(StatusCode.ResourceExhausted);
            else
                large.Should().NotThrow();
            ((Action)(() => proxy.SetTrialUserAttr(0, "k", 1))).Should().Throw<RpcException>()
                .Which.Status.Detail.Should().Be("Exception calling application: No disk.");
        }
        finally
        {
            app.StopAsync().GetAwaiter().GetResult();
            app.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        ((Action)(() => new ServiceCollection().AddOptunaStorageProxy(storage, maxWorkers: 0))).Should().Throw<ArgumentOutOfRangeException>();
    }

    /// <summary>A certificate for a name, with its key, good for a day.</summary>
    /// <param name="name">The name.</param>
    /// <returns>The certificate.</returns>
    private static X509Certificate2 SelfSigned(string name)
    {
        using RSA key = RSA.Create(2048);
        var request = new CertificateRequest($"CN={name}", key, HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1);
        using X509Certificate2 certificate = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddHours(-1), DateTimeOffset.UtcNow.AddDays(1));
        // By way of its exported form: Windows cannot serve TLS with a key that exists in memory only.
#pragma warning disable SYSLIB0057 // the replacement does not exist in .NET 8
        return new X509Certificate2(certificate.Export(X509ContentType.Pfx));
#pragma warning restore SYSLIB0057
    }

    /// <summary>A storage whose disk is full.</summary>
    private sealed class BrokenStorage : InMemoryStorage
    {
        public override void SetStudyUserAttr(int studyId, string key, object? value)
            => throw new StorageInternalError("An exception is raised during the commit.", new IOException("No space left on device"));
    }

    /// <summary>A storage on a database that a test can take away; it waits for the database as the RDB storage does.</summary>
    /// <param name="tolerance">How long it waits.</param>
    private sealed class DatabaseBackedStorage(TimeSpan tolerance) : InMemoryStorage, IOutageAware
    {
        private readonly OutageWatch _watch = new("PostgreSQL at db", tolerance);
        private int _attempts;

        /// <summary>Whether the database is away.</summary>
        public volatile bool Away;

        /// <summary>How often an operation has met the outage.</summary>
        public int Attempts => Volatile.Read(ref _attempts);

        /// <inheritdoc />
        public OutageWatch? Outages => _watch;

        public override List<FrozenStudy> GetAllStudies() => Ask(() => base.GetAllStudies());

        public override int CreateNewTrial(int studyId, FrozenTrial? templateTrial = null) => Ask(() => base.CreateNewTrial(studyId, templateTrial));

        private T Ask<T>(Func<T> operation) => _watch.Run(_ =>
        {
            if (!Away)
                return operation();
            Interlocked.Increment(ref _attempts);
            throw new IOException("Connection refused");
        }, _ => StorageFailure.Outage);
    }

    /// <summary>A storage whose reads take a moment, and which notes who runs them.</summary>
    private sealed class SlowStorage : InMemoryStorage
    {
        private int _inside, _peak;

        /// <summary>The most reads that ran at once.</summary>
        public int Peak => _peak;

        /// <summary>The names of the threads that ran them; empty for a thread of .NET's pool.</summary>
        public ConcurrentBag<string> Threads { get; } = new();

        public override void SetTrialUserAttr(int trialId, string key, object? value) => throw new IOException("No disk.");

        public override List<FrozenStudy> GetAllStudies()
        {
            Threads.Add(Thread.CurrentThread.IsThreadPoolThread ? "" : Thread.CurrentThread.Name ?? "");
            int now = Interlocked.Increment(ref _inside);
            for (int peak = _peak; now > peak && Interlocked.CompareExchange(ref _peak, now, peak) != peak;)
                peak = _peak;
            Thread.Sleep(100);
            Interlocked.Decrement(ref _inside);
            return base.GetAllStudies();
        }
    }
}
