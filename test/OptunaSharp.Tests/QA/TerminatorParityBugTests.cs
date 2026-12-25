using System;
using AwesomeAssertions;
using OptunaSharp.Internal;
using OptunaSharp.Terminator;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Open parity bugs in the terminator, found by the 2026-11-02 parity QA run
///     (<c>docs/qa/PARITY_QA_2026-11-02.md</c>). Expected values are Optuna 5.0.0 / numpy 2.4.2 results; each
///     test fails today and passes once fixed, at which point its <c>[OpenBugs]</c> attribute should be removed.
/// </summary>
[TestClass]
public class TerminatorParityBugTests
{
    /// <summary>
    ///     QA-22 (fixed 2026-11-11): <see cref="CrossValidationErrorEvaluator" /> must compute <c>np.var</c> with numpy's
    ///     pairwise summation; the port summed sequentially, which differs from 8 scores on (10-fold CV is the usual case).
    /// </summary>
    /// <remarks>
    ///     numpy's <c>add.reduce</c> on a contiguous float64 array uses 8 interleaved accumulators once
    ///     <c>n &gt;= 8</c> (<c>pairwise_sum</c>), both for the mean and for the sum of squared deviations; the
    ///     port's <c>NumpyVar</c> looped once. For these ten scores Optuna returns <c>0.03772062328635506</c> and
    ///     the old port <c>0.03772062328635505</c>. Both variance reductions now use the same pairwise order.
    /// </remarks>
    [TestMethod]
    public void CrossValidationError_TenScores_MatchesNumpyPairwiseVar()
    {
        var scores = new[] { 0.942, 0.9189, 0.7766, 0.9146, 0.7776, 0.9348, 0.886, 0.804, 0.7631, 0.7021 };
        var study = Optuna.CreateStudy();
        var trial = study.Ask();
        TerminatorFunctions.ReportCrossValidationScores(trial, scores);
        study.Tell(trial, 0.5);

        double error = new CrossValidationErrorEvaluator().Evaluate(study.Trials, StudyDirection.Minimize);

        PythonRepr.FloatRepr(error).Should().Be("0.03772062328635506");
    }

    // NumPy 2.5.4 float64 np.var(scores).view(np.int64), including the two
    // pairwise summation boundaries and partial final vectors.
    [TestMethod]
    [DataRow(1, 0x0000000000000000L)]
    [DataRow(3, 0x413E6D07B53D3E8BL)]
    [DataRow(4, 0x4139A50BF454B028L)]
    [DataRow(5, 0x4135E674D35681F8L)]
    [DataRow(7, 0x4130C1619DEEF42AL)]
    [DataRow(8, 0x4139A8F527B7E4E6L)]
    [DataRow(9, 0x4137A88AC401B25DL)]
    [DataRow(127, 0x4131759836012550L)]
    [DataRow(128, 0x413158EC10D4AB32L)]
    [DataRow(129, 0x41313C83323C5EFAL)]
    [DataRow(4097, 0x4130D5F5864B8174L)]
    public void PopulationVariance_MatchesNumPyBits(int count, long expected)
    {
        var scores = new double[count];
        for (int i = 0; i < count; i++)
            scores[i] = ((i * 73 + 19) % 251 - 121) / 23.0 + (i % 7 == 0 ? 3000.25 : 0.0);

        Assert.AreEqual(expected, BitConverter.DoubleToInt64Bits(MathUtil.Variance(scores)));
        Assert.AreEqual(BitConverter.DoubleToInt64Bits(Math.Sqrt(BitConverter.Int64BitsToDouble(expected))),
            BitConverter.DoubleToInt64Bits(MathUtil.Std(scores)));
    }
}
