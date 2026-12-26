using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Http;
using System.Net.Security;
using System.Security.Cryptography;
using System.Security.Cryptography.X509Certificates;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Xml.Linq;
using Amazon.Runtime;
using Amazon.S3;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.Logging;

namespace OptunaSharp.Tests.Artifacts;

/// <summary>What <see cref="StrictS3Server" /> does with one request instead of serving it.</summary>
internal enum Fault
{
    /// <summary>Serves it.</summary>
    None,

    /// <summary>Reads it and never answers, with the connection open: a node that vanished.</summary>
    Silence,

    /// <summary>Sends half of an object and then nothing more, with the connection open.</summary>
    SilenceHalfWay,

    /// <summary>Sends half of an object and breaks the connection.</summary>
    BreakHalfWay,
}

/// <summary>
///     A small S3 server inside the test process, over HTTPS. It is strict where the emulators accept everything: like
///     Cloudflare R2 it can refuse an upload that is signed in chunks, like an older server one that ends with a checksum, and
///     like Amazon S3 a single request above a size. It can also fall silent or break off, which no emulator does on request.
/// </summary>
/// <remarks>Requests are not authenticated; it checks the form of an upload, not who sends it.</remarks>
internal sealed class StrictS3Server : IAsyncDisposable
{
    private readonly WebApplication _app;
    private readonly ConcurrentDictionary<string, SortedDictionary<int, byte[]>> _uploads = new();
    private int _counter;

    /// <summary>Starts on a free local port with a certificate of its own.</summary>
    public StrictS3Server()
    {
        WebApplicationBuilder builder = WebApplication.CreateSlimBuilder();
        builder.Logging.ClearProviders();
        builder.WebHost.ConfigureKestrel(kestrel =>
        {
            kestrel.Limits.MaxRequestBodySize = null;
            kestrel.Listen(IPAddress.Loopback, 0, listen =>
            {
                listen.Protocols = HttpProtocols.Http1;
                listen.UseHttps(NewCertificate());
            });
        });
        _app = builder.Build();
        _app.Run(Serve);
        _app.StartAsync().GetAwaiter().GetResult();
    }

    /// <summary>The stored objects by <c>bucket/key</c>.</summary>
    public ConcurrentDictionary<string, byte[]> Objects { get; } = new();

    /// <summary>The content types that came with them.</summary>
    public ConcurrentDictionary<string, string?> ContentTypes { get; } = new();

    /// <summary>Every request as method, path and query, in order.</summary>
    public ConcurrentQueue<string> Requests { get; } = new();

    /// <summary>The form of the last upload: the value of <c>x-amz-content-sha256</c>.</summary>
    public string? LastForm { get; private set; }

    /// <summary>Refuses content that is signed in chunks, as Cloudflare R2 does.</summary>
    public bool RefusesChunkSignatures { get; init; }

    /// <summary>Refuses content that ends with a checksum, as servers older than that addition do.</summary>
    public bool RefusesTrailers { get; init; }

    /// <summary>The largest single upload; Amazon's is 5 GB.</summary>
    public long SingleUploadLimit { get; init; } = long.MaxValue;

    /// <summary>What to do with a request; gets its number, from 0, among those of its method.</summary>
    public Func<HttpRequest, int, Fault> Faults { get; set; } = (_, _) => Fault.None;

    private readonly ConcurrentDictionary<string, int> _numbers = new();

    /// <summary>A client for this server that trusts its certificate.</summary>
    /// <returns>The client, owned by the caller.</returns>
    public AmazonS3Client NewClient() => new("key", "secret", new AmazonS3Config
    {
        // By its number: "localhost" is tried at ::1 first, where nothing listens, and Windows takes two seconds to report that,
        // which is more than the time limits that the tests set.
        ServiceURL = _app.Urls.Single(),
        ForcePathStyle = true,
        AuthenticationRegion = "auto",
        HttpClientFactory = new TrustingClients(),
    });

    /// <summary>Stops the server; requests that it never answered end with it.</summary>
    /// <returns>The end of the server.</returns>
    public async ValueTask DisposeAsync()
    {
        using var hurry = new CancellationTokenSource(TimeSpan.FromMilliseconds(200));
        await _app.StopAsync(hurry.Token);
        await _app.DisposeAsync();
    }

    private async Task Serve(HttpContext context)
    {
        HttpRequest request = context.Request;
        Requests.Enqueue(request.Method + " " + request.Path + request.QueryString);
        Fault fault = Faults(request, _numbers.AddOrUpdate(request.Method, 0, (_, n) => n + 1));
        string key = request.Path.Value!.TrimStart('/');
        IQueryCollection query = request.Query;

        byte[]? body = null;
        if (request.Method is "PUT" or "POST")
        {
            using var copy = new MemoryStream();
            await request.Body.CopyToAsync(copy);
            body = copy.ToArray();
        }
        if (fault == Fault.Silence)
        {
            await Task.Delay(Timeout.Infinite, context.RequestAborted);
            return;
        }

        if (request.Method == "PUT")
        {
            string form = request.Headers["x-amz-content-sha256"].ToString();
            LastForm = form;
            if (form.StartsWith("STREAMING-", StringComparison.Ordinal)
                && (RefusesChunkSignatures || RefusesTrailers && form.EndsWith("-TRAILER", StringComparison.Ordinal)))
            {
                await Error(context, 501, "NotImplemented", form + " not implemented");
                return;
            }
            if (form.StartsWith("STREAMING-", StringComparison.Ordinal))
                body = WithoutChunks(body!);
            if (body!.Length > SingleUploadLimit)
            {
                await Error(context, 400, "EntityTooLarge", "Your proposed upload exceeds the maximum allowed size");
                return;
            }
            context.Response.Headers.ETag = Tag(body);
            if (query.ContainsKey("uploadId"))
            {
                SortedDictionary<int, byte[]> parts = _uploads[query["uploadId"].ToString()];
                lock (parts)
                    parts[int.Parse(query["partNumber"].ToString(), CultureInfo.InvariantCulture)] = body;
                return;
            }
            Objects[key] = body;
            ContentTypes[key] = request.ContentType;
        }
        else if (request.Method == "POST" && query.ContainsKey("uploads"))
        {
            string id = "upload" + Interlocked.Increment(ref _counter).ToString(CultureInfo.InvariantCulture);
            _uploads[id] = new SortedDictionary<int, byte[]>();
            ContentTypes[key] = request.ContentType;
            await Xml(context, new XElement("InitiateMultipartUploadResult", new XElement("UploadId", id)));
        }
        else if (request.Method == "POST")
        {
            _uploads.TryRemove(query["uploadId"].ToString(), out SortedDictionary<int, byte[]>? parts);
            Objects[key] = parts!.Values.SelectMany(p => p).ToArray();
            await Xml(context, new XElement("CompleteMultipartUploadResult", new XElement("ETag", Tag(Objects[key]))));
        }
        else if (request.Method == "GET")
        {
            await Send(context, key, fault);
        }
        else
        {
            if (query.ContainsKey("uploadId"))
                _uploads.TryRemove(query["uploadId"].ToString(), out _);
            else
                Objects.TryRemove(key, out _);
            context.Response.StatusCode = 204;
        }
    }

    private async Task Send(HttpContext context, string key, Fault fault)
    {
        if (!Objects.TryGetValue(key, out byte[]? content))
        {
            await Error(context, 404, "NoSuchKey", "The specified key does not exist.");
            return;
        }
        if (context.Request.Headers.IfMatch.ToString() is { Length: > 0 } wanted && wanted != Tag(content))
        {
            await Error(context, 412, "PreconditionFailed", "At least one of the pre-conditions you specified did not hold");
            return;
        }
        int from = 0;
        if (context.Request.Headers.Range.ToString() is { Length: > 0 } range)
        {
            from = int.Parse(range["bytes=".Length..].TrimEnd('-'), CultureInfo.InvariantCulture);
            context.Response.StatusCode = 206;
            context.Response.Headers.ContentRange = $"bytes {from}-{content.Length - 1}/{content.Length}";
        }
        context.Response.Headers.ETag = Tag(content);
        context.Response.ContentLength = content.Length - from;
        int until = fault == Fault.None ? content.Length : from + (content.Length - from) / 2;
        await context.Response.Body.WriteAsync(content.AsMemory(from, until - from));
        await context.Response.Body.FlushAsync();
        if (fault == Fault.SilenceHalfWay)
            await Task.Delay(Timeout.Infinite, context.RequestAborted);
        if (fault == Fault.BreakHalfWay)
            context.Abort();
    }

    /// <summary>Takes the frame of a chunked upload away: a length line before each chunk, and the lines after the last one.</summary>
    /// <param name="framed">What came over the line.</param>
    /// <returns>The content.</returns>
    private static byte[] WithoutChunks(byte[] framed)
    {
        using var content = new MemoryStream();
        for (int at = 0; ;)
        {
            int end = Array.IndexOf(framed, (byte)'\r', at);
            string line = Encoding.ASCII.GetString(framed, at, end - at);
            int length = int.Parse(line.Split(';')[0], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
            if (length == 0)
                return content.ToArray();
            content.Write(framed, end + 2, length);
            at = end + 2 + length + 2;
        }
    }

    private static string Tag(byte[] content) => "\"" + Convert.ToHexString(MD5.HashData(content)).ToLowerInvariant() + "\"";

    private static async Task Xml(HttpContext context, XElement root)
    {
        context.Response.ContentType = "application/xml";
        await context.Response.WriteAsync("<?xml version=\"1.0\" encoding=\"UTF-8\"?>" + root);
    }

    private static async Task Error(HttpContext context, int status, string code, string message)
    {
        context.Response.StatusCode = status;
        await Xml(context, new XElement("Error", new XElement("Code", code), new XElement("Message", message)));
    }

    private static X509Certificate2 NewCertificate()
    {
        using RSA rsa = RSA.Create(2048);
        var request = new CertificateRequest("CN=localhost", rsa, HashAlgorithmName.SHA256, RSASignaturePadding.Pkcs1);
        using X509Certificate2 made = request.CreateSelfSigned(DateTimeOffset.UtcNow.AddDays(-1), DateTimeOffset.UtcNow.AddDays(1));
        // Through a file format and back, because Windows does not serve with a key that only lives in memory.
#if NET9_0_OR_GREATER
        return X509CertificateLoader.LoadPkcs12(made.Export(X509ContentType.Pfx), null);
#else
        return new X509Certificate2(made.Export(X509ContentType.Pfx));
#endif
    }

    /// <summary>Makes HTTP clients that accept the server's own certificate, and have no time limit, like the SDK's.</summary>
    private sealed class TrustingClients : HttpClientFactory
    {
        /// <inheritdoc />
        public override HttpClient CreateHttpClient(IClientConfig clientConfig) => new(new SocketsHttpHandler
        {
            SslOptions = new SslClientAuthenticationOptions { RemoteCertificateValidationCallback = (_, _, _, _) => true },
        })
        { Timeout = Timeout.InfiniteTimeSpan };
    }
}
