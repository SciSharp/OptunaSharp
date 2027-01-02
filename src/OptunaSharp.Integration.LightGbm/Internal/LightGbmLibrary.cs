using System;
using System.Runtime.InteropServices;

namespace OptunaSharp.Integration.LightGbm;

/// <summary>
///     Says what to install when LightGBM's native library cannot be loaded. The loader only lists the places where it looked and
///     the file that it missed, not what brings that file. Every .NET container image lacks something that the library needs, so
///     this error is the first thing that many programs with a <see cref="LightGBMTuner" /> meet when they leave the developer's
///     machine.
/// </summary>
internal static class LightGbmLibrary
{
    /// <summary>The part of the documentation that has the line for each container image.</summary>
    private const string Page = "https://scisharp.github.io/OptunaSharp/integrations/training/lightgbm.html#containers";

    /// <summary>
    ///     Runs a fit, and turns a library that cannot be loaded into an error that begins with the remedy. Everything else that the fit
    ///     throws goes through as it is.
    /// </summary>
    /// <typeparam name="T">What the fit returns.</typeparam>
    /// <param name="fit">The training call. The library is loaded by the first one in the process.</param>
    /// <returns>What <paramref name="fit" /> returned.</returns>
    /// <exception cref="DllNotFoundException">
    ///     The library, or one that it needs, is missing. The type is the loader's own, so a program that caught it before still does; the
    ///     loader's exception with all the places is the inner one.
    /// </exception>
    internal static T Explained<T>(Func<T> fit)
    {
        try
        {
            return fit();
        }
        catch (DllNotFoundException e)
        {
            throw new DllNotFoundException(
                $"LightGBM's native library could not be loaded. {Remedy(RuntimeInformation.RuntimeIdentifier, RuntimeInformation.ProcessArchitecture)} "
                + $"See {Page}", e);
        }
    }

    /// <summary>What has to be done on a system so that LightGBM's native library can be loaded.</summary>
    /// <param name="rid">
    ///     The system's runtime identifier, such as <c>linux-x64</c>, <c>linux-musl-x64</c> or <c>win-x64</c>. Alpine's own .NET packages
    ///     call it <c>alpine.3.22-x64</c>.
    /// </param>
    /// <param name="architecture">The processor architecture of the process, which may differ from the machine's.</param>
    /// <returns>One or two sentences, with the command where there is one.</returns>
    internal static string Remedy(string rid, Architecture architecture)
    {
        // The package has a library for x64 only, so nothing that one could install helps.
        if (architecture != Architecture.X64)
            return $"ML.NET brings it for x64 processors only, and this process runs on {architecture}. Build and run the program for x64; "
                + "for a container that is --platform linux/amd64.";
        if (rid.StartsWith("win", StringComparison.Ordinal))
            return "It needs the Visual C++ runtime, which a new Windows and its container images do not have. Install the current "
                + "\"Microsoft Visual C++ Redistributable\" for x64.";
        if (rid.StartsWith("osx", StringComparison.Ordinal))
            return "It needs the OpenMP runtime: brew install libomp.";
        if (rid.Contains("musl", StringComparison.Ordinal) || rid.StartsWith("alpine", StringComparison.Ordinal))
            return "On Alpine it needs three packages: apk add libgomp gcompat libstdc++.";
        return "It needs the OpenMP runtime: apt-get install -y libgomp1 on Debian and Ubuntu, dnf install -y libgomp on Red Hat and Amazon "
            + "Linux. An image without a package manager, such as the chiseled ones, cannot run it.";
    }
}
