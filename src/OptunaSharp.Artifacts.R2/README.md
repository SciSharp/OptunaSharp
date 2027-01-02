# OptunaSharp.Artifacts.R2

**Cloudflare R2** artifact store for [OptunaSharp](https://github.com/SciSharp/OptunaSharp).

> **OptunaSharp extension** — Optuna itself ships no R2 backend. R2 exposes an S3-compatible API and
> Cloudflare publishes no official .NET SDK for it, so this package reuses
> `OptunaSharp.Artifacts.S3` (the AWS SDK for .NET) pre-configured for the R2 endpoint.

## Install

```bash
dotnet add package OptunaSharp.Artifacts.R2
```

## Usage

```csharp
using OptunaSharp.Artifacts;

var artifactStore = new R2ArtifactStore(
    accountId: "<cloudflare-account-id>",
    accessKeyId: "<r2-access-key-id>",
    secretAccessKey: "<r2-secret-access-key>",
    bucketName: "my-bucket");
ArtifactFunctions.UploadArtifact(artifactStore, filePath, trial);
```

Or pass a pre-configured `IAmazonS3` client for full control over endpoint and credentials. Either way
uploads go out in the form that R2 accepts. (Up to version 1.2.0 they did not, and R2 refused every one with
`STREAMING-AWS4-HMAC-SHA256-PAYLOAD-TRAILER not implemented`.)

Artifacts of any size are streamed, from 16 MB on in parts. A transfer that stands still for 60 seconds
(`Timeout`) is tried again, three times in all, and a download goes on where it broke.

## License

MIT. OptunaSharp is a derivative of Optuna (© Preferred Networks, Inc.) — see `LICENSE`.
