using System;
using AwesomeAssertions;
using NumSharp;
using OptunaSharp.Internal;

namespace OptunaSharp.Tests;

/// <summary>
///     Unit coverage for the <see cref="LinAlg" /> dense linear-algebra primitives (PORTING_PLAN
///     Phase 2.15): <c>Solve</c>/<c>MatrixRank</c>/<c>Cholesky</c>/<c>Eigh</c> (delegated to NumSharp's
///     <c>np.linalg</c> over the OpenBLAS LAPACK backend) plus the managed <c>SolveTriangular</c>, for
///     NSGA-III (2.14), CMA-ES (2.16) and the GP stack (3.2). Known small cases pin the exact math;
///     the self-consistency sweep asserts reconstruction / residual / orthonormality to machine
///     precision. (Byte-exact parity vs numpy/LAPACK lives in the interop <c>LinAlgParityTests</c>.)
/// </summary>
[TestClass]
public class LinAlgTests
{
    [TestMethod]
    public void DiagonalProducts_MatchDenseBlasIncludingExceptionalEntries()
    {
        var rng = new Random(195);
        foreach (int n in new[] { 2, 3, 4, 6, 9, 17, 40 })
        {
            var left = new double[n, n];
            var right = new double[n, n];
            var scales = new double[n];
            var diagonal = new double[n, n];
            for (int i = 0; i < n; i++)
            {
                scales[i] = diagonal[i, i] = rng.NextDouble() + 0.01;
                for (int j = 0; j < n; j++)
                    left[i, j] = right[j, i] = rng.NextDouble() - 0.5;
            }
            foreach (double value in new[] { scales[^1], 0.0, -0.0, double.Epsilon, double.PositiveInfinity, double.NaN })
            {
                scales[^1] = diagonal[n - 1, n - 1] = value;
                AssertSameBits(LinAlg.DotDiagonal(left, scales), LinAlg.Dot(left, diagonal), $"diagonal, n={n}");
                AssertSameBits(LinAlg.DotDiagonal(left, scales, right),
                    LinAlg.DotChain(left, diagonal, right), $"chain, n={n}");
            }
        }
    }
    [TestMethod]
    [DataRow(1, 1, 0)]
    [DataRow(7, 17, 3)]
    [DataRow(32, 32, 17)]
    [DataRow(9, 67, 131)]
    public void RowProductSubtraction_MatchesEverySequentialSum(int rows, int columns, int n)
    {
        var rng = new Random(231);
        double[,] Matrix(int r, int c)
        {
            var m = new double[r, c];
            for (int i = 0; i < r; i++)
                for (int j = 0; j < c; j++)
                    m[i, j] = (rng.NextDouble() - 0.5) * Math.ScaleB(1, rng.Next(-20, 21));
            return m;
        }
        double[,] left = Matrix(rows, n), right = Matrix(columns, n), actual = Matrix(rows, columns);
        var expected = (double[,])actual.Clone();
        LinAlg.SubtractRowProducts(actual, left, right);
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++)
            {
                double dot = 0;
                for (int k = 0; k < n; k++)
                    dot += left[i, k] * right[j, k];
                Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i, j] - dot),
                    BitConverter.DoubleToInt64Bits(actual[i, j]), $"row {i}, column {j}");
            }
    }

    private const double Eps = 1e-12;

    // ---- Cholesky -----------------------------------------------------------------------------

    [TestMethod]
    [DataRow(1)]
    [DataRow(7)]
    [DataRow(33)]
    [DataRow(129)]
    public void CholeskyMultiply_PreservesTheTwoSeparateBlasCalls(int n)
    {
        var rng = new Random(81);
        var a = new double[n, n];
        var z = new double[n];
        for (int i = 0; i < n; i++)
        {
            a[i, i] = n;
            z[i] = rng.NextDouble() - 0.5;
            for (int j = 0; j < i; j++)
                a[i, j] = a[j, i] = rng.NextDouble() - 0.5;
        }
        var original = (double[,])a.Clone();
        double[] expected = LinAlg.Dot(LinAlg.Cholesky(a), z);
        double[] actual = LinAlg.CholeskyMultiply(a, z);
        for (int i = 0; i < n; i++)
        {
            Assert.AreEqual(BitConverter.DoubleToInt64Bits(expected[i]), BitConverter.DoubleToInt64Bits(actual[i]));
            for (int j = 0; j < n; j++)
                Assert.AreEqual(original[i, j], a[i, j]);
        }
    }

    [TestMethod]
    public void Cholesky_KnownMatrix()
    {
        // [[4,2],[2,3]] -> L = [[2,0],[1,sqrt(2)]].
        var l = LinAlg.Cholesky(new[,] { { 4.0, 2.0 }, { 2.0, 3.0 } });
        l[0, 0].Should().BeApproximately(2.0, Eps);
        l[0, 1].Should().Be(0.0);
        l[1, 0].Should().BeApproximately(1.0, Eps);
        l[1, 1].Should().BeApproximately(Math.Sqrt(2.0), Eps);
    }

    [TestMethod]
    public void Cholesky_NotPositiveDefinite_Throws()
        // [[1,2],[2,1]] has eigenvalues -1, 3 -> not PD.
        => ((Action)(() => LinAlg.Cholesky(new[,] { { 1.0, 2.0 }, { 2.0, 1.0 } })))
            .Should().Throw<LinAlgError>().WithMessage("*positive definite*");

    // ---- SolveTriangular ----------------------------------------------------------------------

    [TestMethod]
    public void SolveTriangular_Lower_ForwardSubstitution()
    {
        // [[2,0],[1,3]] x = [2,7] -> x = [1,2].
        var x = LinAlg.SolveTriangular(new[,] { { 2.0, 0.0 }, { 1.0, 3.0 } }, new[] { 2.0, 7.0 }, upper: false);
        x[0].Should().BeApproximately(1.0, Eps);
        x[1].Should().BeApproximately(2.0, Eps);
    }

    [TestMethod]
    public void SolveTriangular_Upper_BackSubstitution()
    {
        // [[3,1],[0,2]] x = [5,4] -> x = [1,2].
        var x = LinAlg.SolveTriangular(new[,] { { 3.0, 1.0 }, { 0.0, 2.0 } }, new[] { 5.0, 4.0 }, upper: true);
        x[0].Should().BeApproximately(1.0, Eps);
        x[1].Should().BeApproximately(2.0, Eps);
    }

    [TestMethod]
    public void SolveTriangular_Matrix_Left()
    {
        // L X = B, L=[[2,0],[1,3]], B=[[2,4],[7,9]] -> X columns solve the two systems.
        var l = new[,] { { 2.0, 0.0 }, { 1.0, 3.0 } };
        var b = new[,] { { 2.0, 4.0 }, { 7.0, 9.0 } };
        var x = LinAlg.SolveTriangular(l, b, upper: false, left: true);
        // Column 0: [1,2]; column 1: [2, (9-2)/3].
        x[0, 0].Should().BeApproximately(1.0, Eps);
        x[1, 0].Should().BeApproximately(2.0, Eps);
        x[0, 1].Should().BeApproximately(2.0, Eps);
        x[1, 1].Should().BeApproximately(7.0 / 3.0, Eps);
    }

    [TestMethod]
    public void SolveTriangular_Matrix_Right_ResidualIsZero()
    {
        // X L = B (right solve): verify X L == B.
        var l = new[,] { { 2.0, 0.0 }, { 1.0, 3.0 } };
        var b = new[,] { { 4.0, 9.0 }, { 6.0, 12.0 } };
        var x = LinAlg.SolveTriangular(l, b, upper: false, left: false);
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 2; c++)
            {
                double v = x[r, 0] * l[0, c] + x[r, 1] * l[1, c];
                v.Should().BeApproximately(b[r, c], Eps);
            }
    }

    /// <summary>
    ///     The column-block sweep (2026-12-07 perf pass: eight vectors of columns, then single vectors, then scalar columns,
    ///     each block held in registers through every row) gives every right-hand side exactly the scalar substitution
    ///     sequence, bit for bit: <c>s = b[i]</c>, <c>s -= op(a)[i, j] * x[j]</c> for the solved unknowns in ascending
    ///     order, <c>x[i] = s / op(a)[i, i]</c>. Every block width from 1 to 70 right-hand sides (whole eight-vector
    ///     blocks, single vectors and scalar tails on any vector width), both triangles, left and right solves (the right
    ///     solve sweeps the transposed system), and several orders.
    /// </summary>
    [TestMethod]
    public void SolveTriangular_EveryBlockWidth_MatchesTheScalarSequence_BitForBit()
    {
        var rng = new Random(20261207);
        foreach (int n in new[] { 1, 2, 5, 17, 40 })
        {
            foreach (bool upper in new[] { false, true })
            {
                var a = new double[n, n];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        bool inTriangle = upper ? j >= i : j <= i;
                        // Off-triangle garbage must never be read; the diagonal stays away from zero.
                        a[i, j] = inTriangle ? rng.NextDouble() * 2 - 1 : double.NaN;
                    }
                    a[i, i] = 1.5 + rng.NextDouble();
                }

                for (int width = 1; width <= 70; width++)
                {
                    // Left: a X = b, one right-hand side per column of b (n × width).
                    var bLeft = RandomMatrix(rng, n, width);
                    var xLeft = LinAlg.SolveTriangular(a, bLeft, upper, left: true);
                    for (int c = 0; c < width; c++)
                    {
                        var column = new double[n];
                        for (int i = 0; i < n; i++)
                            column[i] = bLeft[i, c];
                        var expected = ScalarSubstitution(a, column, upper, transpose: false);
                        for (int i = 0; i < n; i++)
                            BitConverter.DoubleToInt64Bits(xLeft[i, c]).Should().Be(
                                BitConverter.DoubleToInt64Bits(expected[i]), $"left n={n} upper={upper} width={width} ({i},{c})");
                    }

                    // Right: X a = b, one right-hand side per row of b (width × n): aᵀ x = b[r, :].
                    var bRight = RandomMatrix(rng, width, n);
                    var xRight = LinAlg.SolveTriangular(a, bRight, upper, left: false);
                    for (int r = 0; r < width; r++)
                    {
                        var row = new double[n];
                        for (int j = 0; j < n; j++)
                            row[j] = bRight[r, j];
                        var expected = ScalarSubstitution(a, row, upper, transpose: true);
                        for (int j = 0; j < n; j++)
                            BitConverter.DoubleToInt64Bits(xRight[r, j]).Should().Be(
                                BitConverter.DoubleToInt64Bits(expected[j]), $"right n={n} upper={upper} width={width} ({r},{j})");
                    }
                }
            }
        }
    }

    /// <summary>
    ///     The single-right-hand-side solve (2026-12-07 perf pass: forward substitution runs two rows side by side) gives
    ///     exactly the scalar substitution sequence, bit for bit, for even and odd orders, both triangles, with and without
    ///     the transpose, NaN outside the triangle (never read) and special values in the right-hand side.
    /// </summary>
    [TestMethod]
    public void SolveTriangularVector_MatchesTheScalarSequence_BitForBit()
    {
        var rng = new Random(20261208);
        double[] specials = { 0.0, -0.0, 1e300, -1e-300, double.PositiveInfinity, double.NaN };
        for (int n = 0; n <= 41; n++)
        {
            foreach (bool upper in new[] { false, true })
            {
                foreach (bool transpose in new[] { false, true })
                {
                    var a = new double[n, n];
                    for (int i = 0; i < n; i++)
                    {
                        for (int j = 0; j < n; j++)
                            a[i, j] = (upper ? j >= i : j <= i) ? rng.NextDouble() * 2 - 1 : double.NaN;
                        a[i, i] = (rng.Next(2) == 0 ? -1 : 1) * (0.5 + rng.NextDouble());
                    }
                    var b = new double[n];
                    for (int i = 0; i < n; i++)
                        b[i] = rng.Next(10) == 0 ? specials[rng.Next(specials.Length)] : rng.NextDouble() * 2 - 1;

                    double[] actual = LinAlg.SolveTriangular(a, b, upper, transposeA: transpose);
                    double[] expected = ScalarSubstitution(a, b, upper, transpose);
                    LinAlg.SolveTriangularInPlace(a, b, upper, transposeA: transpose);
                    for (int i = 0; i < n; i++)
                    {
                        BitConverter.DoubleToInt64Bits(actual[i]).Should().Be(
                            BitConverter.DoubleToInt64Bits(expected[i]), $"n={n} upper={upper} transpose={transpose} x[{i}]");
                        BitConverter.DoubleToInt64Bits(b[i]).Should().Be(
                            BitConverter.DoubleToInt64Bits(expected[i]), $"in place n={n} upper={upper} transpose={transpose} x[{i}]");
                    }
                }
            }
        }
    }

    /// <summary>
    ///     <see cref="LinAlg.CholeskyInverse" /> (2026-12-07 perf pass: the forward sweep skips <c>L⁻¹</c>'s structural
    ///     zeros) gives exactly <see cref="LinAlg.CholeskySolve(double[,], double[,], bool)" /> of the identity, bit for bit,
    ///     for orders around every block boundary (eight-vector blocks, single vectors, scalar tails on any vector width),
    ///     with NaN garbage in the factor's unread upper triangle and in the result buffer before the call.
    /// </summary>
    [TestMethod]
    public void CholeskyInverse_MatchesTheIdentitySolve_BitForBit()
    {
        var rng = new Random(20261208);
        foreach (int n in new[] { 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 36, 40, 63, 64, 65, 70, 100 })
        {
            // A random symmetric positive-definite matrix: M Mᵀ + n I, factored by the production Cholesky.
            var m = RandomMatrix(rng, n, n);
            var spd = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double sum = 0.0;
                    for (int k = 0; k < n; k++)
                        sum += m[i, k] * m[j, k];
                    spd[i, j] = sum + (i == j ? n : 0.0);
                }
            var l = LinAlg.Cholesky(spd);
            // The upper triangle is never read by either solve; garbage there would show if it were.
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    l[i, j] = double.NaN;

            AssertSameAsIdentitySolve(l, $"n={n}");
        }
    }

    /// <summary>
    ///     A factor that does not keep the structural zeros exactly +0.0 (NaN, zero or negative on the diagonal, a
    ///     non-finite entry below it) takes the full sweep, so the result is still the identity solve's, bit for bit, NaN
    ///     payloads included; a +∞ diagonal keeps the zeros (+0.0 / +∞ = +0.0) and takes the skipping sweep.
    /// </summary>
    [TestMethod]
    public void CholeskyInverse_FactorsOutsideTheSkipCondition_MatchTheIdentitySolve_BitForBit()
    {
        var rng = new Random(7);
        foreach (int n in new[] { 3, 9, 40 })
        {
            foreach (string defect in new[] { "nan-diagonal", "zero-diagonal", "negative-diagonal", "inf-below", "nan-below", "inf-diagonal" })
            {
                var l = new double[n, n];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < i; j++)
                        l[i, j] = rng.NextDouble() * 2 - 1;
                    l[i, i] = 1.5 + rng.NextDouble();
                }
                int at = n / 2;
                switch (defect)
                {
                    case "nan-diagonal": l[at, at] = double.NaN; break;
                    case "zero-diagonal": l[at, at] = 0.0; break;
                    case "negative-diagonal": l[at, at] = -2.0; break;
                    case "inf-below": l[at, 0] = double.PositiveInfinity; break;
                    case "nan-below": l[n - 1, at] = double.NaN; break;
                    case "inf-diagonal": l[at, at] = double.PositiveInfinity; break;
                }
                AssertSameAsIdentitySolve(l, $"n={n} {defect}");
            }
        }
    }

    /// <summary><see cref="LinAlg.CholeskyInverse" /> refuses a non-square factor and a result of the wrong shape.</summary>
    [TestMethod]
    public void CholeskyInverse_WrongShapes_Throw()
    {
        ((Action)(() => LinAlg.CholeskyInverse(new double[3, 4], new double[3, 3]))).Should().Throw<ArgumentException>();
        ((Action)(() => LinAlg.CholeskyInverse(new double[3, 3], new double[3, 4]))).Should().Throw<ArgumentException>();
        ((Action)(() => LinAlg.CholeskyInverse(new double[3, 3], new double[2, 2]))).Should().Throw<ArgumentException>();
    }

    /// <summary>
    ///     Asserts that <see cref="LinAlg.CholeskyInverse" /> of <paramref name="l" /> equals the identity solve bit for
    ///     bit, writing every element of a NaN-filled result buffer.
    /// </summary>
    /// <param name="l">The lower-triangular factor.</param>
    /// <param name="because">The case, for the failure message.</param>
    private static void AssertSameAsIdentitySolve(double[,] l, string because)
    {
        int n = l.GetLength(0);
        var identity = new double[n, n];
        for (int i = 0; i < n; i++)
            identity[i, i] = 1.0;
        var expected = LinAlg.CholeskySolve(l, identity, left: true);
        var actual = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                actual[i, j] = double.NaN;
        LinAlg.CholeskyInverse(l, actual).Should().BeSameAs(actual);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                BitConverter.DoubleToInt64Bits(actual[i, j]).Should().Be(
                    BitConverter.DoubleToInt64Bits(expected[i, j]), $"{because} ({i},{j})");
    }

    /// <summary>A rows × cols matrix of uniform values in [-1, 1).</summary>
    /// <param name="rng">The generator.</param>
    /// <param name="rows">The row count.</param>
    /// <param name="cols">The column count.</param>
    /// <returns>The matrix.</returns>
    private static double[,] RandomMatrix(Random rng, int rows, int cols)
    {
        var m = new double[rows, cols];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                m[i, j] = rng.NextDouble() * 2 - 1;
        return m;
    }

    /// <summary>
    ///     The reference substitution for one right-hand side, written out: forward when <c>op(a)</c> is lower
    ///     triangular, back substitution otherwise, with the solved unknowns subtracted in ascending order.
    /// </summary>
    /// <param name="a">The triangular matrix in its stored orientation.</param>
    /// <param name="b">The right-hand side.</param>
    /// <param name="upper">Whether <paramref name="a" /> is upper triangular as stored.</param>
    /// <param name="transpose">Whether to solve with <paramref name="a" />'s transpose.</param>
    /// <returns>The solution.</returns>
    private static double[] ScalarSubstitution(double[,] a, double[] b, bool upper, bool transpose)
    {
        int n = b.Length;
        var x = new double[n];
        bool effectiveUpper = upper ^ transpose;
        double Op(int i, int j) => transpose ? a[j, i] : a[i, j];
        if (!effectiveUpper)
        {
            for (int i = 0; i < n; i++)
            {
                double s = b[i];
                for (int j = 0; j < i; j++)
                    s -= Op(i, j) * x[j];
                x[i] = s / Op(i, i);
            }
        }
        else
        {
            for (int i = n - 1; i >= 0; i--)
            {
                double s = b[i];
                for (int j = i + 1; j < n; j++)
                    s -= Op(i, j) * x[j];
                x[i] = s / Op(i, i);
            }
        }
        return x;
    }

    // ---- Eigh ---------------------------------------------------------------------------------

    [TestMethod]
    public void Eigh_KnownEigenvalues_Ascending()
    {
        // [[2,1],[1,2]] -> eigenvalues 1, 3 (ascending).
        var (w, v) = LinAlg.Eigh(new[,] { { 2.0, 1.0 }, { 1.0, 2.0 } });
        w[0].Should().BeApproximately(1.0, Eps);
        w[1].Should().BeApproximately(3.0, Eps);
        // V diag(w) Vᵀ reconstructs A.
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
            {
                double recon = v[i, 0] * w[0] * v[j, 0] + v[i, 1] * w[1] * v[j, 1];
                recon.Should().BeApproximately(i == j ? 2.0 : 1.0, Eps);
            }
    }

    [TestMethod]
    public void Eigh_DiagonalMatrix_SortsAscending()
    {
        var (w, _) = LinAlg.Eigh(new[,] { { 5.0, 0.0 }, { 0.0, 1.0 } });
        w[0].Should().BeApproximately(1.0, Eps);
        w[1].Should().BeApproximately(5.0, Eps);
    }

    [TestMethod]
    public void Eigh_OneByOne()
    {
        var (w, v) = LinAlg.Eigh(new[,] { { 3.5 } });
        w[0].Should().Be(3.5);
        v[0, 0].Should().Be(1.0);
    }

    // ---- graduated Solve / MatrixRank ---------------------------------------------------------

    [TestMethod]
    public void Solve_KnownSystem()
    {
        // [[3,1],[1,3]] x = [1,1] -> x = [0.25, 0.25].
        var x = LinAlg.Solve(new[,] { { 3.0, 1.0 }, { 1.0, 3.0 } }, new[] { 1.0, 1.0 });
        x[0].Should().BeApproximately(0.25, Eps);
        x[1].Should().BeApproximately(0.25, Eps);
    }

    [TestMethod]
    public void MatrixRank_FullAndDeficient()
    {
        LinAlg.MatrixRank(new[,] { { 3.0, 0.0 }, { 0.0, 3.0 } }).Should().Be(2);
        LinAlg.MatrixRank(new[,] { { 1.0, 2.0 }, { 2.0, 4.0 } }).Should().Be(1);  // rank-deficient
    }

    // ---- self-consistency sweeps (machine precision) ------------------------------------------

    [TestMethod]
    public void SelfConsistency_Cholesky_SolveTriangular_Eigh()
    {
        var rng = new Random(1);
        double maxChol = 0, maxTri = 0, maxRecon = 0, maxOrtho = 0;
        int ascFail = 0;

        for (int trial = 0; trial < 2000; trial++)
        {
            int n = 2 + rng.Next(5);  // 2..6
            var sym = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = i; j < n; j++) { double val = rng.NextDouble() * 4 - 2; sym[i, j] = val; sym[j, i] = val; }

            // SPD = sym·symᵀ + n·I.
            var spd = new double[n, n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0; for (int k = 0; k < n; k++) s += sym[i, k] * sym[j, k];
                    spd[i, j] = s + (i == j ? n : 0.0);
                }

            var l = LinAlg.Cholesky(spd);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = 0; for (int k = 0; k <= Math.Min(i, j); k++) s += l[i, k] * l[j, k];
                    maxChol = Math.Max(maxChol, Math.Abs(s - spd[i, j]));
                }

            var b = new double[n]; for (int i = 0; i < n; i++) b[i] = rng.NextDouble() * 2 - 1;
            var x = LinAlg.SolveTriangular(l, b, upper: false);
            for (int i = 0; i < n; i++)
            {
                double s = 0; for (int j = 0; j <= i; j++) s += l[i, j] * x[j];
                maxTri = Math.Max(maxTri, Math.Abs(s - b[i]));
            }

            var (w, v) = LinAlg.Eigh(sym);
            for (int i = 1; i < n; i++) if (w[i] < w[i - 1]) ascFail++;
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double recon = 0; for (int k = 0; k < n; k++) recon += v[i, k] * w[k] * v[j, k];
                    maxRecon = Math.Max(maxRecon, Math.Abs(recon - sym[i, j]));
                    double dot = 0; for (int k = 0; k < n; k++) dot += v[k, i] * v[k, j];
                    maxOrtho = Math.Max(maxOrtho, Math.Abs(dot - (i == j ? 1.0 : 0.0)));
                }
        }

        maxChol.Should().BeLessThan(1e-11);
        maxTri.Should().BeLessThan(1e-11);
        maxRecon.Should().BeLessThan(1e-11);
        maxOrtho.Should().BeLessThan(1e-11);
        ascFail.Should().Be(0);
    }

    // ---- SolveTriangular with a block of right-hand sides (plan 15) --------------------------------

    /// <summary>
    ///     Plan 15: the matrix <c>SolveTriangular</c> sweeps all right-hand sides at once, vectorized across them, instead
    ///     of solving them one by one. Every combination of triangle (lower, upper), side (left, right), system size (1 to
    ///     17) and number of right-hand sides (1 to 33, below, at and past whole vectors) against the replaced
    ///     one-at-a-time code, written out below: every element has the same bits. The coefficient matrices have random
    ///     off-diagonal values in the other triangle too, which must be ignored as before.
    /// </summary>
    [TestMethod]
    public void SolveTriangular_Matrix_AllRightHandSidesAtOnce_MatchesTheOneAtATimeCodeToTheBit()
    {
        var rng = new Random(15);
        foreach (int n in new[] { 1, 2, 3, 5, 8, 17 })
        {
            foreach (int sides in new[] { 1, 2, 3, 4, 5, 7, 8, 13, 33 })
            {
                foreach (bool upper in new[] { false, true })
                {
                    var a = new double[n, n];
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                            a[i, j] = i == j ? 0.5 + rng.NextDouble() * 3 : rng.NextDouble() * 4 - 2;
                    foreach (bool left in new[] { true, false })
                    {
                        var b = left ? new double[n, sides] : new double[sides, n];
                        for (int i = 0; i < b.GetLength(0); i++)
                            for (int j = 0; j < b.GetLength(1); j++)
                                b[i, j] = rng.NextDouble() * 20 - 10;

                        double[,] actual = LinAlg.SolveTriangular(a, b, upper, left);
                        double[,] expected = OneAtATimeSolveTriangular(a, b, upper, left);
                        actual.GetLength(0).Should().Be(expected.GetLength(0));
                        actual.GetLength(1).Should().Be(expected.GetLength(1));
                        for (int i = 0; i < expected.GetLength(0); i++)
                            for (int j = 0; j < expected.GetLength(1); j++)
                                BitConverter.DoubleToInt64Bits(actual[i, j]).Should().Be(BitConverter.DoubleToInt64Bits(expected[i, j]),
                                    $"n={n}, sides={sides}, upper={upper}, left={left}, element [{i},{j}]");
                    }
                }
            }
        }
    }

    /// <summary>
    ///     Plan 15: <c>CholeskySolve</c> runs both triangular solves of a Cholesky solve on one block. On both sides, for
    ///     sizes 1 to 17 and 1 to 33 right-hand sides, it equals the two solves the GP stack spelled out (L then a
    ///     materialized Lᵀ on the left; Lᵀ then L on the right), each computed with the replaced one-at-a-time code: same
    ///     bits. The factor's upper triangle holds noise, which must be ignored as before.
    /// </summary>
    [TestMethod]
    public void CholeskySolve_FusedOnOneBlock_MatchesTheTwoSpelledOutSolvesToTheBit()
    {
        var rng = new Random(16);
        foreach (int n in new[] { 1, 2, 3, 5, 8, 17 })
        {
            foreach (int sides in new[] { 1, 3, 4, 5, 9, 33 })
            {
                var l = new double[n, n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        l[i, j] = i == j ? 0.5 + rng.NextDouble() * 3 : rng.NextDouble() * 4 - 2;
                var lt = new double[n, n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        lt[i, j] = l[j, i];

                var bLeft = new double[n, sides];
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < sides; c++)
                        bLeft[i, c] = rng.NextDouble() * 20 - 10;
                double[,] expectedLeft = OneAtATimeSolveTriangular(lt, OneAtATimeSolveTriangular(l, bLeft, upper: false, left: true), upper: true, left: true);
                AssertSameBits(LinAlg.CholeskySolve(l, bLeft, left: true), expectedLeft, $"left, n={n}, sides={sides}");

                var bRight = new double[sides, n];
                for (int r = 0; r < sides; r++)
                    for (int j = 0; j < n; j++)
                        bRight[r, j] = rng.NextDouble() * 20 - 10;
                double[,] expectedRight = OneAtATimeSolveTriangular(l, OneAtATimeSolveTriangular(lt, bRight, upper: true, left: false), upper: false, left: false);
                AssertSameBits(LinAlg.CholeskySolve(l, bRight, left: false), expectedRight, $"right, n={n}, sides={sides}");
            }
        }
    }

    /// <summary>
    ///     Plan 15: the vector <c>SolveTriangular(a, b, upper, transposeA: true)</c> reads <c>a</c> transposed in place;
    ///     it equals solving with a materialized transpose and the opposite triangle, for both triangles and sizes 1 to
    ///     40: same bits.
    /// </summary>
    [TestMethod]
    public void SolveTriangular_Vector_TransposedInPlace_MatchesTheMaterializedTransposeToTheBit()
    {
        var rng = new Random(17);
        for (int n = 1; n <= 40; n++)
        {
            foreach (bool upper in new[] { false, true })
            {
                var a = new double[n, n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        a[i, j] = i == j ? 0.5 + rng.NextDouble() * 3 : rng.NextDouble() * 4 - 2;
                var at = new double[n, n];
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        at[i, j] = a[j, i];
                var b = new double[n];
                for (int i = 0; i < n; i++)
                    b[i] = rng.NextDouble() * 20 - 10;

                double[] actual = LinAlg.SolveTriangular(a, b, upper, transposeA: true);
                double[] expected = OneTriSolve(at, b, !upper, transpose: false);
                for (int i = 0; i < n; i++)
                    BitConverter.DoubleToInt64Bits(actual[i]).Should().Be(BitConverter.DoubleToInt64Bits(expected[i]),
                        $"n={n}, upper={upper}, element {i}");
            }
        }
    }

    /// <summary>Asserts two matrices have the same shape and the same bits in every element.</summary>
    /// <param name="actual">The matrix under test.</param>
    /// <param name="expected">The reference matrix.</param>
    /// <param name="what">Names the case in failure messages.</param>
    private static void AssertSameBits(double[,] actual, double[,] expected, string what)
    {
        actual.GetLength(0).Should().Be(expected.GetLength(0), what);
        actual.GetLength(1).Should().Be(expected.GetLength(1), what);
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                BitConverter.DoubleToInt64Bits(actual[i, j]).Should().Be(BitConverter.DoubleToInt64Bits(expected[i, j]),
                    $"{what}, element [{i},{j}]");
    }

    /// <summary>
    ///     The matrix <c>SolveTriangular</c> before plan 15: each right-hand side copied out, solved by substitution
    ///     through an accessor that reads the coefficient matrix transposed for a right solve, and copied back.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix.</param>
    /// <param name="b">The right-hand sides: columns for a left solve, rows for a right solve.</param>
    /// <param name="upper">Whether <paramref name="a" /> is upper triangular.</param>
    /// <param name="left">Whether to solve <c>a X = b</c> (else <c>X a = b</c>).</param>
    /// <returns>The solution.</returns>
    private static double[,] OneAtATimeSolveTriangular(double[,] a, double[,] b, bool upper, bool left)
    {
        int rows = b.GetLength(0), cols = b.GetLength(1), n = a.GetLength(0);
        var result = new double[rows, cols];
        if (left)
        {
            var column = new double[n];
            for (int c = 0; c < cols; c++)
            {
                for (int i = 0; i < n; i++)
                    column[i] = b[i, c];
                double[] solved = OneTriSolve(a, column, upper, transpose: false);
                for (int i = 0; i < n; i++)
                    result[i, c] = solved[i];
            }
        }
        else
        {
            var rowVec = new double[n];
            for (int r = 0; r < rows; r++)
            {
                for (int j = 0; j < n; j++)
                    rowVec[j] = b[r, j];
                double[] solved = OneTriSolve(a, rowVec, upper, transpose: true);
                for (int j = 0; j < n; j++)
                    result[r, j] = solved[j];
            }
        }
        return result;
    }

    /// <summary>The replaced per-right-hand-side substitution, <c>op(a) x = b</c>.</summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation.</param>
    /// <param name="b">The right-hand side.</param>
    /// <param name="upper">Whether <paramref name="a" /> is upper triangular as stored.</param>
    /// <param name="transpose">Whether to solve with the transpose of <paramref name="a" />.</param>
    /// <returns>The solution vector.</returns>
    private static double[] OneTriSolve(double[,] a, double[] b, bool upper, bool transpose)
    {
        int n = b.Length;
        var x = new double[n];
        bool effectiveUpper = upper ^ transpose;
        double Get(int i, int j) => transpose ? a[j, i] : a[i, j];
        if (!effectiveUpper)
        {
            for (int i = 0; i < n; i++)
            {
                double s = b[i];
                for (int j = 0; j < i; j++)
                    s -= Get(i, j) * x[j];
                x[i] = s / Get(i, i);
            }
        }
        else
        {
            for (int i = n - 1; i >= 0; i--)
            {
                double s = b[i];
                for (int j = i + 1; j < n; j++)
                    s -= Get(i, j) * x[j];
                x[i] = s / Get(i, i);
            }
        }
        return x;
    }
}
