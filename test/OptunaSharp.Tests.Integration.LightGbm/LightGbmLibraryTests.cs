using System;
using System.Runtime.InteropServices;
using AwesomeAssertions;
using OptunaSharp.Integration.LightGbm;

namespace OptunaSharp.Tests.Integration.LightGbm;

/// <summary>
///     A machine that lacks something that LightGBM's native library needs is told what to install. The images themselves are tried by
///     the reproduction ML-6 of the production review; here the text for each system is checked, on any system.
/// </summary>
[TestClass]
public class LightGbmLibraryTests
{
    /// <summary>Each system gets its own command, and an image for another processor hears that nothing can be installed.</summary>
    /// <param name="rid">The runtime identifier that .NET reports.</param>
    /// <param name="architecture">The process's processor architecture.</param>
    /// <param name="expected">A part of the sentence that only this system gets.</param>
    [TestMethod]
    [DataRow("linux-x64", Architecture.X64, "apt-get install -y libgomp1")]
    [DataRow("debian.12-x64", Architecture.X64, "dnf install -y libgomp")]
    [DataRow("linux-musl-x64", Architecture.X64, "apk add libgomp gcompat libstdc++")]
    [DataRow("alpine.3.22-x64", Architecture.X64, "apk add libgomp gcompat libstdc++")]
    [DataRow("win-x64", Architecture.X64, "Visual C++ Redistributable")]
    [DataRow("win10-x64", Architecture.X64, "Visual C++ Redistributable")]
    [DataRow("osx-x64", Architecture.X64, "brew install libomp")]
    [DataRow("linux-arm64", Architecture.Arm64, "this process runs on Arm64")]
    [DataRow("osx-arm64", Architecture.Arm64, "for x64 processors only")]
    public void Remedy_NamesWhatTheSystemLacks(string rid, Architecture architecture, string expected)
        => LightGbmLibrary.Remedy(rid, architecture).Should().Contain(expected);

    /// <summary>
    ///     The error begins with the remedy, keeps the loader's exception with all its places, and has the type that programs already
    ///     catch.
    /// </summary>
    [TestMethod]
    public void AMissingLibrary_IsExplained_AndTheLoadersErrorIsKept()
    {
        var loader = new DllNotFoundException("Unable to load shared library 'lib_lightgbm' or one of its dependencies.");
        Action fit = () => LightGbmLibrary.Explained<int>(() => throw loader);
        var error = fit.Should().ThrowExactly<DllNotFoundException>().Which;
        error.Message.Should().StartWith("LightGBM's native library could not be loaded. ").And.Contain("lightgbm.html#containers");
        error.InnerException.Should().BeSameAs(loader);
    }

    /// <summary>What a fit returns, and every other error, goes through untouched: the trainer looks at some of them.</summary>
    [TestMethod]
    public void EverythingElse_GoesThroughUntouched()
    {
        LightGbmLibrary.Explained(() => 7).Should().Be(7);
        var other = new ArgumentNullException("splits");
        Action fit = () => LightGbmLibrary.Explained<int>(() => throw other);
        fit.Should().ThrowExactly<ArgumentNullException>().Which.Should().BeSameAs(other);
    }
}
