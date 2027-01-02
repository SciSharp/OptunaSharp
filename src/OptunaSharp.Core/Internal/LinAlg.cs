using System;
using NumSharp;
using DoubleVector = System.Numerics.Vector<double>;

namespace OptunaSharp.Internal;

/// <summary>
///     Dense linear-algebra helpers over plain managed arrays (<c>double[,]</c> / <c>double[]</c>)
///     for the samplers that work outside NumSharp's <c>NDArray</c> world. Every factorisation
///     delegates to NumSharp's <c>np.linalg</c>, which — with <c>NumSharp.Interop.OpenBLAS</c>
///     referenced by OptunaSharp.Core and force-loaded by <see cref="OpenBlasActivation" /> — runs
///     through LAPACK and is <b>byte-identical to NumPy</b> (verified: <c>cholesky</c>,
///     <c>eigh</c> values+vectors, and <c>solve</c> match numpy 2.4.2 bit-for-bit). This is what
///     keeps the linalg-backed samplers byte-exact rather than managed-tolerance: NSGA-III's
///     hyperplane <see cref="Solve" />/<see cref="MatrixRank" /> (2.14, now byte-exact), CMA-ES's
///     <see cref="Eigh" /> (2.16), and the GP stack's <see cref="Cholesky(double[,])" /> (3.2). The vector
///     products go the same way: Optuna's 1-D <c>@</c>/<c>np.dot</c> and <c>np.linalg.norm</c> are BLAS
///     <c>ddot</c> in NumPy, so <see cref="Dot(double[], double[])" /> and <see cref="Norm" /> serve the
///     hypervolume (2-D/3-D volumes and the subset selection on them), PED-ANOVA's moments and divergence, and
///     UNDX crossover, which a left-to-right sum matched only on short vectors.
///
///     <para><see cref="SolveTriangular(double[,],double[],bool)" /> is the one primitive still
///     computed in managed code — a plain forward/back substitution, exact to a rounding. NumSharp
///     surfaces no <em>public</em> triangular solve to route it through (no <c>np.linalg</c> entry,
///     no <c>IBlasBackend.TryTrsm</c>); its OpenBLAS interop does now bind <c>cblas_dtrsm</c> at the
///     native layer (<c>OpenBlasNative.Dtrsm</c>, and <c>OpenBlasEngine</c>'s <c>Trsm</c> in 0.81.0), but behind
///     <c>internal</c> types, unreachable from OptunaSharp — so this awaits a public NumSharp triangular-solve op
///     (NumPy itself has none: it is SciPy's and torch's, outside a NumPy port). It is one
///     of the GP fit's documented tolerance sources (alongside the hand-derived MLL gradient and the
///     managed L-BFGS-B, both a different float-op sequence than torch/scipy), which is why the GP
///     oracle is tolerance-exact, not bit-exact — a boundary no linalg-backend switch can remove.
///     By contrast CMA-ES's <see cref="Eigh" /> and the GP's <see cref="Cholesky(double[,])" /> already route
///     through OpenBLAS and are byte-identical to NumPy (the "5.5 byte-exactness switch," folded into
///     Core when OpenBLAS became a Core dependency — verified bit-for-bit vs numpy 2.4.2 on NumSharp 0.80.0, and vs
///     numpy 2.5.4 on NumSharp 0.81.0, which bundles numpy 2.5.4's scipy-openblas 0.3.34.106.0). Footgun: the match
///     holds only against the NumPy whose OpenBLAS NumSharp bundles; against numpy 2.4.2, NumSharp 0.81.0 fails 14 of
///     57 BLAS-backed live parity cases (CMA-ES long runs, UNDX) in the last bit (2026-11-14), so the CI NumPy pin
///     moves with <c>$(NumSharpVersion)</c>.</para>
/// </summary>
internal static class LinAlg
{
    /// <summary>Solve <c>a x = b</c> for a square <paramref name="a" /> — <c>np.linalg.solve</c> (LAPACK <c>gesv</c>).</summary>
    /// <param name="a">The square coefficient matrix of the linear system.</param>
    /// <param name="b">The right-hand-side vector, with one value per coefficient row.</param>
    /// <returns>The solution vector of the square linear system.</returns>
    /// <exception cref="NumSharp.LinAlgError">The coefficient matrix is singular or incompatible with the right-hand side.</exception>
    internal static double[] Solve(double[,] a, double[] b)
    {
        // View both operands zero-copy (copy: false pins the managed arrays instead of
        // cloning them) and dispose the transients here — none escape. np.linalg.solve
        // copies its inputs into internal LAPACK work buffers (it never writes a/b), so a
        // view is read-only-safe; the returned solution is a fresh owned NDArray.
        using NDArray na = np.array(a, copy: false);
        using NDArray nb = np.array(b, copy: false);
        using NDArray solution = np.linalg.solve(na, nb);
        return solution.ToArray<double>();
    }

    /// <summary>Matrix product <c>a · b</c> — <c>np.dot</c> (CBLAS <c>gemm</c>, byte-identical to NumPy).</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <param name="b">The second numerical operand; its dimensions must agree with the first operand.</param>
    /// <returns>The matrix or vector product with rows determined by the first operand.</returns>
    internal static double[,] Dot(double[,] a, double[,] b)
    {
        // Zero-copy views of the operands; np.dot reads both (BLAS gemm) and returns a
        // fresh product. Dispose all three transients — To2D has copied the values out.
        using NDArray na = np.array(a, copy: false);
        using NDArray nb = np.array(b, copy: false);
        using NDArray product = np.dot(na, nb);
        return To2D(product, a.GetLength(0), b.GetLength(1));
    }

    // CMA eigenvectors times a diagonal matrix, optionally followed by Bᵀ.
    // A normal product is the only nonzero term of its dot product. If any
    // entry is zero, subnormal or non-finite, keep the original BLAS treatment
    // of signed zeros, underflow and infinities multiplied by off-diagonal zeros.
    /// <summary>Scales eigenvector columns and optionally multiplies the result by a final matrix.</summary>
    /// <param name="b">Square matrix of eigenvectors arranged by column.</param>
    /// <param name="diagonal">One multiplier per column.</param>
    /// <param name="right">Optional right operand applied after the diagonal product.</param>
    /// <returns>The scaled matrix or its product with the right operand.</returns>
    /// <exception cref="System.ArgumentException">
    ///     The eigenvector matrix is not square with the diagonal's length.
    /// </exception>
    /// <remarks>
    ///     A zero, subnormal or nonfinite product triggers full matrix multiplication so that the
    ///     off-diagonal zeros participate in the calculation.
    /// </remarks>
    internal static double[,] DotDiagonal(double[,] b, ReadOnlySpan<double> diagonal, double[,]? right = null)
    {
        int n = diagonal.Length;
        if (b.GetLength(0) != n || b.GetLength(1) != n)
            throw new ArgumentException("Expected a square eigenvector matrix.", nameof(b));

        var scaled = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double value = b[i, j] * diagonal[j];
                if (!double.IsNormal(value))
                {
                    Array.Clear(scaled);
                    for (int k = 0; k < n; k++) scaled[k, k] = diagonal[k];
                    return right is null ? Dot(b, scaled) : DotChain(b, scaled, right);
                }
                scaled[i, j] = value;
            }
        }
        return right is null ? scaled : Dot(scaled, right);
    }

    /// <summary>Two consecutive matrix products, retaining the C-order intermediate in NumSharp.</summary>
    /// <param name="a">Leftmost factor.</param>
    /// <param name="b">Middle factor multiplied with the left operand first.</param>
    /// <param name="c">Rightmost factor.</param>
    /// <returns>The matrix product <c>(a * b) * c</c> in that evaluation order.</returns>
    internal static double[,] DotChain(double[,] a, double[,] b, double[,] c)
    {
        using var left = np.array(a, copy: false);
        using var middle = np.array(b, copy: false);
        using var ab = np.dot(left, middle);
        if (ab.typecode != NPTypeCode.Double || !ab.Shape.IsContiguous || ab.Shape.Offset != 0)
            return Dot(To2D(ab, a.GetLength(0), b.GetLength(1)), c);
        using var right = np.array(c, copy: false);
        using var product = np.dot(ab, right);
        return To2D(product, a.GetLength(0), c.GetLength(1));
    }

    /// <summary>Matrix-vector product <c>a · b</c> — <c>np.dot</c> (byte-identical to NumPy).</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <param name="b">The second numerical operand; its dimensions must agree with the first operand.</param>
    /// <returns>The matrix or vector product with rows determined by the first operand.</returns>
    internal static double[] Dot(double[,] a, double[] b)
    {
        // Zero-copy views; np.dot reads both operands and returns a fresh vector.
        using NDArray na = np.array(a, copy: false);
        using NDArray nb = np.array(b, copy: false);
        using NDArray product = np.dot(na, nb);
        return product.ToArray<double>();
    }

    /// <summary>
    ///     Inner product of two vectors, <c>a · b</c> — <c>np.dot</c> / <c>a @ b</c> on 1-D operands, through NumSharp on
    ///     the OpenBLAS binary NumPy bundles, so the result is NumPy's to the last bit. Use it wherever the Python port
    ///     takes a 1-D <c>@</c> or <c>np.dot</c>: a sequential loop rounds differently from BLAS's unrolled
    ///     multi-accumulator <c>ddot</c> on all but the shortest vectors.
    /// </summary>
    /// <param name="a">The first vector.</param>
    /// <param name="b">The second vector, as long as <paramref name="a" />.</param>
    /// <returns>
    ///     <c>Σ a[i]·b[i]</c> in NumPy's order: <c>0.0 + cblas_ddot(...)</c> per chunk, exactly as NumPy's
    ///     <c>DOUBLE_dot</c> computes it (so an all-negative-zero product sums to <c>+0.0</c>), and <c>0.0</c> for empty
    ///     vectors.
    /// </returns>
    /// <exception cref="NumSharp.IncorrectShapeException">The vectors differ in length (NumPy's "shapes not aligned" error).</exception>
    /// <remarks>
    ///     Both operands are viewed zero-copy (pinned, never written) and every transient array is disposed here, so a
    ///     call allocates no array left to the finalizer. NumPy's <c>DOUBLE_dot</c> is what both <c>np.dot</c> and the
    ///     <c>@</c> operator run for two vectors; NumSharp's OpenBLAS backend ports that routine, including its chunking.
    ///     The result depends on the BLAS thread count and CPU kernel exactly as NumPy's does (see
    ///     <see cref="BlasThreadPolicy" />).
    /// </remarks>
    internal static double Dot(double[] a, double[] b)
    {
        using NDArray na = np.array(a, copy: false);
        using NDArray nb = np.array(b, copy: false);
        using NDArray product = np.dot(na, nb);
        return (double)product;
    }

    /// <summary>
    ///     Subtract the dot product of every pair of rows from a joint GP covariance.
    ///     Each dot accumulates in ascending column order. Independent results can
    ///     occupy SIMD lanes, but reducing a single dot across lanes would change bits.
    /// </summary>
    /// <param name="covariance">Covariance block updated in place.</param>
    /// <param name="left">Rows indexed by the first covariance axis.</param>
    /// <param name="right">
    ///     Rows indexed by the second covariance axis, with the same column count as the left rows.
    /// </param>
    /// <exception cref="ArgumentException">
    ///     The operands have different column counts or their row counts do not match the covariance dimensions.
    /// </exception>
    /// <exception cref="OverflowException">The SIMD scratch panel requires more than <see cref="int.MaxValue" /> elements.</exception>
    internal static void SubtractRowProducts(double[,] covariance, double[,] left, double[,] right)
    {
        int rows = left.GetLength(0), n = left.GetLength(1), columns = right.GetLength(0);
        if (covariance.GetLength(0) != rows || covariance.GetLength(1) != columns || right.GetLength(1) != n)
            throw new ArgumentException("Incompatible shapes for a row product.");

        int width = DoubleVector.Count, block = 4 * width;
        int c = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && columns >= block)
        {
            // Transpose just one block of right-hand rows for reuse across every
            // left-hand row. Only the current panel needs scratch space.
            int length = checked(n * block);
            Span<double> panel = length <= 512 ? stackalloc double[length] : new double[length];
            var vectors = System.Runtime.InteropServices.MemoryMarshal.Cast<double, DoubleVector>(panel);
            for (; c <= columns - block; c += block)
            {
                for (int j = 0; j < n; j++)
                    for (int k = 0; k < block; k++)
                        panel[j * block + k] = right[c + k, j];

                for (int a = 0; a < rows; a++)
                {
                    var s0 = DoubleVector.Zero;
                    var s1 = s0;
                    var s2 = s0;
                    var s3 = s0;
                    var factors = VectorMath.Row(left, a);
                    for (int j = 0; j < n; j++)
                    {
                        int p = j * 4;
                        var factor = new DoubleVector(factors[j]);
                        s0 += factor * vectors[p];
                        s1 += factor * vectors[p + 1];
                        s2 += factor * vectors[p + 2];
                        s3 += factor * vectors[p + 3];
                    }
                    var row = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(ref covariance[a, c], block);
                    Subtract(row, s0);
                    Subtract(row.Slice(width), s1);
                    Subtract(row.Slice(2 * width), s2);
                    Subtract(row.Slice(3 * width), s3);
                }
            }
        }

        // The remainder, or all columns on a scalar runtime.
        for (int a = 0; a < rows; a++)
        {
            int i = c;
            for (; i + 1 < columns; i += 2)
            {
                double s0 = 0.0, s1 = 0.0;
                for (int j = 0; j < n; j++)
                {
                    double factor = left[a, j];
                    s0 += factor * right[i, j];
                    s1 += factor * right[i + 1, j];
                }
                covariance[a, i] -= s0;
                covariance[a, i + 1] -= s1;
            }
            if (i < columns)
            {
                double sum = 0.0;
                for (int j = 0; j < n; j++)
                    sum += left[a, j] * right[i, j];
                covariance[a, i] -= sum;
            }
        }

        static void Subtract(Span<double> row, DoubleVector sum)
            => (new DoubleVector(row) - sum).CopyTo(row);
    }

    /// <summary>Outer product <c>a ⊗ b</c> — <c>np.outer</c> (an elementwise product, exact).</summary>
    /// <param name="a">The first numerical operand; its dimensions must agree with the operation described in the summary.</param>
    /// <param name="b">The second numerical operand; its dimensions must agree with the first operand.</param>
    /// <returns>The matrix whose (i,j) entry is the product of the corresponding vector elements.</returns>
    internal static double[,] Outer(double[] a, double[] b)
    {
        // Zero-copy views; np.outer reads both operands and returns a fresh matrix.
        using NDArray na = np.array(a, copy: false);
        using NDArray nb = np.array(b, copy: false);
        using NDArray product = np.outer(na, nb);
        return To2D(product, a.Length, b.Length);
    }

    /// <summary>Euclidean norm <c>‖a‖₂</c> — <c>np.linalg.norm</c>.</summary>
    /// <param name="a">The vector whose Euclidean norm is computed.</param>
    /// <returns>The Euclidean length of the vector.</returns>
    internal static double Norm(double[] a)
    {
        // Zero-copy view; norm reads it and returns a fresh scalar NDArray.
        using NDArray na = np.array(a, copy: false);
        using NDArray norm = np.linalg.norm(na);
        return (double)norm;
    }

    /// <summary>The rank of <paramref name="a" /> — <c>np.linalg.matrix_rank</c> (SVD-based tolerance).</summary>
    /// <param name="a">The rectangular matrix whose numerical rank is computed.</param>
    /// <returns>The number of singular values exceeding NumSharp's rank tolerance.</returns>
    internal static int MatrixRank(double[,] a)
    {
        // Zero-copy view; matrix_rank reads it (SVD) and returns a fresh scalar NDArray.
        using NDArray na = np.array(a, copy: false);
        using NDArray rank = np.linalg.matrix_rank(na);
        return (int)Convert.ToInt64(rank.GetValue(0));
    }

    /// <summary>The determinant of <paramref name="a" /> — <c>np.linalg.det</c> (LAPACK LU).</summary>
    /// <param name="a">The square matrix whose determinant is computed.</param>
    /// <returns>The determinant of the square input matrix.</returns>
    internal static double Det(double[,] a)
    {
        // Zero-copy view; det reads it (LU) and returns a fresh scalar NDArray.
        using NDArray na = np.array(a, copy: false);
        using NDArray det = np.linalg.det(na);
        return (double)det;
    }

    /// <summary>
    ///     The lower-triangular Cholesky factor <c>L</c> of a symmetric positive-definite
    ///     <paramref name="a" /> (<c>a = L Lᵀ</c>) — <c>np.linalg.cholesky</c> (LAPACK <c>potrf</c>).
    ///     Raises <see cref="LinAlgError" /> when <paramref name="a" /> is not positive definite.
    /// </summary>
    /// <param name="a">The square symmetric positive-definite matrix to factor.</param>
    /// <returns>The lower-triangular factor L satisfying A = L * transpose(L).</returns>
    /// <exception cref="NumSharp.LinAlgError">The covariance matrix is not numerically positive definite and cannot be Cholesky-factored.</exception>
    internal static double[,] Cholesky(double[,] a)
    {
        int n = a.GetLength(0);
        // np.linalg.cholesky reads a into an internal LAPACK buffer (potrf) — a view is
        // read-only-safe. Dispose both transients; To2D has copied the factor out.
        using NDArray na = np.array(a, copy: false);
        using NDArray factor = np.linalg.cholesky(na);
        return To2D(factor, n, n);
    }

    /// <summary>
    ///     Multiply a lower Cholesky factor by a vector using the same NumSharp
    ///     calls as Cholesky followed by Dot. A contiguous factor is already in
    ///     the required layout, so it need not cross into a managed matrix.
    /// </summary>
    /// <param name="a">Symmetric positive definite covariance matrix.</param>
    /// <param name="z">Vector to transform by the lower triangular factor.</param>
    /// <returns>The product of the lower Cholesky factor and the input vector.</returns>
    /// <exception cref="NumSharp.LinAlgError">The covariance is not numerically positive definite.</exception>
    internal static double[] CholeskyMultiply(double[,] a, double[] z)
    {
        using NDArray input = np.array(a, copy: false);
        using NDArray factor = np.linalg.cholesky(input);
        if (factor.typecode != NPTypeCode.Double || !factor.Shape.IsContiguous || factor.Shape.Offset != 0)
            return Dot(To2D(factor, a.GetLength(0), a.GetLength(1)), z);

        using NDArray vector = np.array(z, copy: false);
        using NDArray product = np.dot(factor, vector);
        return product.ToArray<double>();
    }

    /// <summary>
    ///     <see cref="Cholesky(double[,])" /> into a caller's n × n buffer: the same LAPACK factorization, its factor copied
    ///     into <paramref name="destination" /> instead of a new matrix (2026-12-07 perf pass: the GP fit factors an n × n
    ///     covariance on every loss evaluation, and a 100-point fit allocated one 80 KB factor per evaluation).
    /// </summary>
    /// <param name="a">The square symmetric positive-definite matrix to factor; not written.</param>
    /// <param name="destination">An n × n buffer, distinct from <paramref name="a" />, that receives L; every element is overwritten.</param>
    /// <returns><paramref name="destination" />, holding the lower-triangular factor L with A = L * transpose(L).</returns>
    /// <exception cref="NumSharp.LinAlgError">The matrix is not numerically positive definite; <paramref name="destination" /> is not written.</exception>
    /// <exception cref="ArgumentException"><paramref name="destination" /> is not n × n.</exception>
    internal static double[,] Cholesky(double[,] a, double[,] destination)
    {
        int n = a.GetLength(0);
        if (destination.GetLength(0) != n || destination.GetLength(1) != n)
            throw new ArgumentException("The destination must be n x n.", nameof(destination));
        using NDArray na = np.array(a, copy: false);
        using NDArray factor = np.linalg.cholesky(na);
        To2DInto(factor, destination, n, n);
        return destination;
    }

    /// <summary>
    ///     NumSharp views for the duration of a GP fit. Each gradient fills the same matrix
    ///     with the covariance, factors it and overwrites it with the inverse before GEMV.
    ///     Views are owned by one fit and released even when optimization fails.
    /// </summary>
    internal sealed class CovarianceViews : IDisposable
    {
        /// <summary>Managed covariance storage whose current entries are visible through the NumSharp view.</summary>
        internal readonly double[,] Matrix;
        private readonly NDArray _matrix;
        private readonly NDArray _targets;

        /// <summary>Creates reusable NumSharp views over the managed covariance and training targets.</summary>
        /// <param name="matrix">Square covariance buffer updated during fitting.</param>
        /// <param name="targets">Training responses in the same order as the matrix rows.</param>
        /// <remarks>
        ///     If creating the target view fails, the matrix view is disposed before the exception propagates.
        /// </remarks>
        internal CovarianceViews(double[,] matrix, double[] targets)
        {
            Matrix = matrix;
            _matrix = np.array(matrix, copy: false);
            try { _targets = np.array(targets, copy: false); }
            catch { _matrix.Dispose(); throw; }
        }

        /// <summary>Factors the current covariance and copies its lower Cholesky factor into caller storage.</summary>
        /// <param name="destination">Square output buffer with the same order as the covariance.</param>
        /// <returns>The supplied destination containing the factor.</returns>
        /// <exception cref="NumSharp.LinAlgError">The covariance is not numerically positive definite.</exception>
        /// <exception cref="System.ArgumentException">
        ///     The destination dimensions do not match the covariance order.
        /// </exception>
        internal double[,] Factor(double[,] destination)
        {
            int n = Matrix.GetLength(0);
            if (destination.GetLength(0) != n || destination.GetLength(1) != n)
                throw new ArgumentException("The destination must be n x n.", nameof(destination));
            using var factor = np.linalg.cholesky(_matrix);
            To2DInto(factor, destination, n, n);
            return destination;
        }

        /// <summary>Multiplies the current matrix contents by the training targets.</summary>
        /// <returns>A new managed vector containing the matrix-vector product.</returns>
        internal double[] MultiplyTargets()
        {
            using var product = np.dot(_matrix, _targets);
            return product.ToArray<double>();
        }

        /// <summary>Releases the target and matrix views while leaving their managed arrays with the caller.</summary>
        public void Dispose()
        {
            _targets.Dispose();
            _matrix.Dispose();
        }
    }

    /// <summary>
    ///     Eigenvalues (ascending) and orthonormal eigenvectors (as columns) of a real symmetric
    ///     <paramref name="a" /> — <c>np.linalg.eigh</c> (LAPACK <c>syevd</c>, <c>UPLO='L'</c>), so
    ///     <c>a = V · diag(w) · Vᵀ</c>. Byte-identical to NumPy, signs included.
    /// </summary>
    /// <param name="a">The square symmetric matrix; the lower triangle determines the eigensystem.</param>
    /// <returns>Ascending eigenvalues and the corresponding orthonormal eigenvectors as columns.</returns>
    internal static (double[] Eigenvalues, double[,] Eigenvectors) Eigh(double[,] a)
    {
        int n = a.GetLength(0);
        // eigh reads a (syevd) and returns two fresh arrays; view the input, dispose it
        // and both outputs once their values have been copied into managed results.
        using NDArray na = np.array(a, copy: false);
        var (w, v) = np.linalg.eigh(na);
        using (w)
        using (v)
            return (w.ToArray<double>(), To2D(v, n, n));
    }

    /// <summary>
    ///     The reduced orthonormal factor <c>Q</c> of <c>a = Q R</c> — <c>np.linalg.qr</c> (LAPACK
    ///     <c>geqrf</c>/<c>orgqr</c>). <b>Use this instead of a hand-rolled Householder QR whenever the
    ///     per-column signs must match Optuna:</b> QR is unique only up to the signs of R's diagonal, and
    ///     LAPACK's sign convention — reproduced here byte-for-byte with NumPy — is what a managed
    ///     Householder cannot portably match (its accumulated <c>Q = Q·Hₖ</c> flips column signs vs
    ///     <c>orgqr</c>). Only the factor <c>Q</c> is returned because that is all the sign-sensitive
    ///     callers (UNDX crossover's PSL basis) need.
    /// </summary>
    /// <param name="a">The matrix to factor, <c>rows ≥ cols</c>; Q comes back <c>rows × min(rows, cols)</c>.</param>
    /// <returns>The reduced orthonormal factor Q, with LAPACK/NumPy column signs.</returns>
    /// <exception cref="NumSharp.OpenBlasMissingBackendException">The native OpenBLAS/LAPACK backend is not loaded; gate on <see cref="NumSharp.Interop.OpenBLAS.OpenBlasEngine.LapackAvailable" /> before calling on a no-native (Tier N) build.</exception>
    internal static double[,] QrQ(double[,] a)
    {
        int rows = a.GetLength(0);
        // Reduced mode: Q is rows×k where k = min(rows, cols); for the square UNDX matrix k == rows.
        int k = Math.Min(rows, a.GetLength(1));
        // View the input (qr reads it, geqrf/orgqr on internal buffers). Dispose the input
        // AND both factors — the R factor is unused here but is still a fresh owned array
        // that would otherwise leak to the finalizer (the old `_` discard did exactly that).
        using NDArray na = np.array(a, copy: false);
        var (q, r) = np.linalg.qr(na);
        using (q)
        using (r)
            return To2D(q, rows, k);
    }

    /// <summary>
    ///     Solve the triangular system <c>a x = b</c> for a vector. <paramref name="upper" /> selects
    ///     back substitution (upper <paramref name="a" />) vs forward (lower). Managed substitution —
    ///     see the type remarks.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix; only the selected triangle participates in the solve.</param>
    /// <param name="b">The compatible vector or matrix of right-hand sides.</param>
    /// <param name="upper">Whether the supplied coefficient matrix is upper triangular.</param>
    /// <returns>The solution of the requested left- or right-sided triangular system.</returns>
    internal static double[] SolveTriangular(double[,] a, double[] b, bool upper)
        => SolveTriangular(a, b, upper, transposeA: false);

    /// <summary>
    ///     Triangular solve with a vector right-hand side against <paramref name="a" />'s transpose, read in place:
    ///     <c>SolveTriangular(a, b, upper, transposeA: true)</c> computes exactly what
    ///     <c>SolveTriangular(Transpose(a), b, !upper)</c> does, without materializing the transpose.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix as stored; with <paramref name="transposeA" />, its transpose is solved with.</param>
    /// <param name="b">The right-hand side; its length is the system size.</param>
    /// <param name="upper">Whether <paramref name="a" /> is upper triangular as stored.</param>
    /// <param name="transposeA">Whether to solve with <paramref name="a" />'s transpose.</param>
    /// <returns>The solution vector.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="a" /> is smaller than the system <paramref name="b" /> defines.</exception>
    /// <remarks>
    ///     Plan 15: the GP's per-point posterior and its covariance cache solved <c>Lᵀ v = w</c> by transposing the
    ///     Cholesky factor first, an n × n allocation per call (on the large-object heap from about a hundred training
    ///     points) inside the acquisition's local search. Reading <c>a[j, i]</c> for <c>op(a)[i, j]</c> yields the same
    ///     coefficients, and the substitution direction follows from <paramref name="upper" /> XOR
    ///     <paramref name="transposeA" />, so the operations and their order are unchanged.
    /// </remarks>
    internal static double[] SolveTriangular(double[,] a, double[] b, bool upper, bool transposeA)
    {
        var result = new double[b.Length];
        TriSolveVec(a, b, result, upper, transposeA);
        return result;
    }

    /// <summary>
    ///     Solve in the caller's vector. Each row reads its right-hand side before storing its
    ///     solution, then reads only solved entries. This also holds for the paired forward rows.
    /// </summary>
    /// <param name="a">Triangular coefficient matrix.</param>
    /// <param name="values">Right-hand side on entry and solution on return.</param>
    /// <param name="upper">True to read the upper triangle, false to read the lower triangle.</param>
    /// <param name="transposeA">True to solve with the transpose of the specified triangle.</param>
    internal static void SolveTriangularInPlace(double[,] a, Span<double> values, bool upper, bool transposeA = false)
        => TriSolveVec(a, values, values, upper, transposeA);

    /// <summary>
    ///     Triangular solve with a matrix right-hand side — torch's
    ///     <c>solve_triangular(a, b, upper, left)</c>. <paramref name="left" /> <c>true</c> solves
    ///     <c>a X = b</c> (column by column); <c>false</c> solves <c>X a = b</c> (row by row).
    /// </summary>
    /// <param name="a">The triangular coefficient matrix; only the selected triangle participates in the solve.</param>
    /// <param name="b">The compatible vector or matrix of right-hand sides.</param>
    /// <param name="upper">Whether the supplied coefficient matrix is upper triangular.</param>
    /// <param name="left">True solves with the coefficient matrix on the left; false solves with it on the right.</param>
    /// <returns>The solution of the requested left- or right-sided triangular system.</returns>
    /// <remarks>
    ///     <para>
    ///         Every right-hand side is solved with <see cref="TriSolveVec" />'s operations in its order: for each
    ///         unknown, <c>s = b[i]</c>, then <c>s -= op(a)[i, j] * x[j]</c> for the solved unknowns <c>j</c> in
    ///         ascending order, then <c>x[i] = s / op(a)[i, i]</c>.
    ///     </para>
    ///     <para>
    ///         <b>All right-hand sides at once (plan 15).</b> The right-hand sides are independent, so they are swept
    ///         together, one unknown at a time, by <see cref="SweepTriangular" /> over a row-major block holding one
    ///         right-hand side per column: each update is a row of the block minus a coefficient times an earlier row,
    ///         contiguous and vectorized across the right-hand sides, and each element still receives its
    ///         right-hand side's own sequence above. A left solve's right-hand sides are already <paramref name="b" />'s
    ///         columns; a right solve's are <paramref name="b" />'s rows, so the block is <paramref name="b" />
    ///         transposed and the solution is transposed back. Before, each right-hand side was copied out, solved
    ///         through a captured accessor with two-dimensional bounds checks, and copied back, with two arrays
    ///         allocated per right-hand side: the GP sampler spent 43% of its time here (its kernel fit inverts the
    ///         Cholesky factor, its posterior solves thousands of candidate rows per call).
    ///     </para>
    /// </remarks>
    internal static double[,] SolveTriangular(double[,] a, double[,] b, bool upper, bool left = true)
    {
        int rows = b.GetLength(0);
        int cols = b.GetLength(1);
        var result = new double[rows, cols];

        if (left)
        {
            // a X = b: the right-hand sides are b's columns, so b itself is the block (n unknowns × cols sides). The
            // system's size is a's, as TriSolveVec took it.
            int n = a.GetLength(0);
            double[] block = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n * cols, 1));
            try
            {
                var y = new Span<double>(block, 0, n * cols);
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < cols; c++)
                        y[i * cols + c] = b[i, c];
                SweepTriangular(a, upper, transpose: false, y, n, cols);
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < cols; c++)
                        result[i, c] = y[i * cols + c];
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(block);
            }
        }
        else
        {
            // X a = b, i.e. aᵀ Xᵀ = bᵀ: the right-hand sides are b's rows, so the block is bᵀ (n unknowns × rows sides).
            int n = a.GetLength(0);
            double[] block = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n * rows, 1));
            try
            {
                var y = new Span<double>(block, 0, n * rows);
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < n; j++)
                        y[j * rows + r] = b[r, j];
                SweepTriangular(a, upper, transpose: true, y, n, rows);
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < n; j++)
                        result[r, j] = y[j * rows + r];
            }
            finally
            {
                System.Buffers.ArrayPool<double>.Shared.Return(block);
            }
        }
        return result;
    }

    /// <summary>
    ///     Solves with a Cholesky factorization <c>C = L Lᵀ</c>: <c>C⁻¹ B</c> when <paramref name="left" />, else
    ///     <c>B C⁻¹</c>; exactly the values of the two triangular solves the GP stack spelled out:
    ///     <c>SolveTriangular(Lᵀ, SolveTriangular(L, B, upper: false), upper: true)</c> on the left,
    ///     <c>SolveTriangular(L, SolveTriangular(Lᵀ, B, upper: true, left: false), upper: false, left: false)</c> on the
    ///     right.
    /// </summary>
    /// <param name="l">The lower-triangular Cholesky factor L; its upper triangle is not read.</param>
    /// <param name="b">The right-hand sides: n × k on the left, k × n on the right.</param>
    /// <param name="left">True for <c>C⁻¹ B</c>, false for <c>B C⁻¹</c>.</param>
    /// <returns>A new matrix of <paramref name="b" />'s shape holding the solution.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="b" />'s solved dimension is smaller than <paramref name="l" />'s.</exception>
    /// <remarks>
    ///     <para>
    ///         Plan 15: both triangular solves run on one block of right-hand sides (<paramref name="b" />, or its
    ///         transpose on the right), back to back, through <see cref="SweepTriangular" />: no intermediate matrix, no
    ///         materialized <c>Lᵀ</c>, two copies instead of four. The values are the same because each step reads the
    ///         same coefficients in the same order: solving with <c>Lᵀ</c> stored as an upper-triangular matrix reads
    ///         <c>Lᵀ[i, j]</c>, which is what sweeping <c>L</c> read transposed reads, and the substitution direction is
    ///         the same (back substitution). On the left the steps are L (forward) then <c>Lᵀ</c> (backward); on the
    ///         right, the first solve <c>X Lᵀ = B</c> is a forward sweep with <c>L</c> as stored and the second
    ///         <c>X L = …</c> a backward sweep with <c>L</c> read transposed: the same two sweeps over the transposed
    ///         block.
    ///     </para>
    /// </remarks>
    internal static double[,] CholeskySolve(double[,] l, double[,] b, bool left)
        => CholeskySolve(l, b, left, new double[b.GetLength(0), b.GetLength(1)]);

    /// <summary>
    ///     <see cref="CholeskySolve(double[,], double[,], bool)" /> into a caller's buffer of <paramref name="b" />'s shape
    ///     (2026-12-07 perf pass: the GP fit solves for C⁻¹ on every loss evaluation). The same sweeps on the same block,
    ///     so the same values; only where they land differs.
    /// </summary>
    /// <param name="l">The lower-triangular Cholesky factor L; its upper triangle is not read.</param>
    /// <param name="b">The right-hand sides: n × k on the left, k × n on the right; not written.</param>
    /// <param name="left">True for <c>C⁻¹ B</c>, false for <c>B C⁻¹</c>.</param>
    /// <param name="result">
    ///     A matrix of <paramref name="b" />'s shape, distinct from <paramref name="b" />, that receives the solution. Rows
    ///     (left) or columns (right) past n, which the solve does not write, are cleared, as a new matrix holds 0 there.
    /// </param>
    /// <returns><paramref name="result" />.</returns>
    /// <exception cref="IndexOutOfRangeException"><paramref name="b" />'s solved dimension is smaller than <paramref name="l" />'s.</exception>
    /// <exception cref="ArgumentException"><paramref name="result" /> does not have <paramref name="b" />'s shape.</exception>
    internal static double[,] CholeskySolve(double[,] l, double[,] b, bool left, double[,] result)
    {
        int rows = b.GetLength(0);
        int cols = b.GetLength(1);
        int n = l.GetLength(0);
        if (result.GetLength(0) != rows || result.GetLength(1) != cols)
            throw new ArgumentException("The result must have the right-hand sides' shape.", nameof(result));
        if ((left ? rows : cols) > n)
            Array.Clear(result);   // the elements past n are never written below; a new matrix has 0 there
        // The block holds one right-hand side per column: b's columns on the left, b's rows (b transposed) on the right.
        int width = left ? cols : rows;
        double[] blockBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n * width, 1));
        try
        {
            var y = new Span<double>(blockBuffer, 0, n * width);
            if (left)
            {
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < cols; c++)
                        y[i * cols + c] = b[i, c];
            }
            else
            {
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < n; j++)
                        y[j * rows + r] = b[r, j];
            }

            SweepTriangular(l, upper: false, transpose: false, y, n, width);   // L, forward
            SweepTriangular(l, upper: false, transpose: true, y, n, width);    // Lᵀ, backward

            if (left)
            {
                for (int i = 0; i < n; i++)
                    for (int c = 0; c < cols; c++)
                        result[i, c] = y[i * cols + c];
            }
            else
            {
                for (int r = 0; r < rows; r++)
                    for (int j = 0; j < n; j++)
                        result[r, j] = y[j * rows + r];
            }
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(blockBuffer);
        }
        return result;
    }

    /// <summary>
    ///     <c>C⁻¹ = L⁻ᵀL⁻¹</c> from the Cholesky factor of C, into a caller's n × n buffer: bit for bit
    ///     <see cref="CholeskySolve(double[,], double[,], bool, double[,])" /> of the identity on the left, without an
    ///     identity matrix and without the forward sweep's arithmetic on <c>L⁻¹</c>'s structural zeros (2026-12-07 perf
    ///     pass: the GP fit inverts its covariance on every loss evaluation, and the inverse is its largest O(n³) step).
    /// </summary>
    /// <param name="l">The lower-triangular Cholesky factor L of C, n × n; its upper triangle is not read.</param>
    /// <param name="result">An n × n buffer, distinct from <paramref name="l" />, that receives C⁻¹; every element is overwritten.</param>
    /// <returns><paramref name="result" />.</returns>
    /// <exception cref="ArgumentException"><paramref name="l" /> is not square, or <paramref name="result" /> is not n × n.</exception>
    /// <remarks>
    ///     <para>
    ///         The first sweep solves <c>L Y = I</c>. Column c of the identity is zero above row c, and forward
    ///         substitution keeps it exactly zero there: each such <c>y[i, c]</c> starts as +0.0, every term it subtracts
    ///         is <c>L[i, j] × (+0.0)</c>, a signed zero when <c>L[i, j]</c> is finite, +0.0 minus a signed zero is +0.0,
    ///         and the division by a positive <c>L[i, i]</c> keeps +0.0. So for a block of columns starting at column
    ///         <c>c0</c>, the rows above <c>c0</c> stay the +0.0 the buffer already holds, and in every lower row the terms
    ///         <c>j &lt; c0</c> leave the starting value (+0.0, or the diagonal's 1.0) unchanged: the sweep skips both and
    ///         computes everything else with the same operations in the same order (<see cref="SweepTriangular" />'s
    ///         <c>identityRightHandSides</c>). That is about half of the first sweep; the second (<c>Lᵀ</c>, backward) has
    ///         no zeros to skip and runs in full.
    ///     </para>
    ///     <para>
    ///         The argument needs every entry below the diagonal finite and every diagonal entry above zero (+∞
    ///         included). A factor from <see cref="Cholesky(double[,], double[,])" /> whose diagonal holds no NaN always
    ///         qualifies (a non-finite entry in row i makes row i's diagonal NaN or fails the factorization), but the
    ///         method does not rely on that: it checks the condition (O(n²) reads before the O(n³) sweeps) and otherwise
    ///         sweeps the identity in full, exactly as CholeskySolve does. The result therefore equals CholeskySolve's for
    ///         every input, NaN payloads included.
    ///     </para>
    /// </remarks>
    internal static double[,] CholeskyInverse(double[,] l, double[,] result)
    {
        int n = l.GetLength(0);
        if (l.GetLength(1) != n)
            throw new ArgumentException("The Cholesky factor must be square.", nameof(l));
        if (result.GetLength(0) != n || result.GetLength(1) != n)
            throw new ArgumentException("The result must be n x n.", nameof(result));
        double[] blockBuffer = System.Buffers.ArrayPool<double>.Shared.Rent(Math.Max(n * n, 1));
        try
        {
            // The identity, one right-hand side per column, as CholeskySolve lays out b on the left. The rented buffer
            // holds stale values, so the zeros are written too: the skipped rows rely on holding exactly +0.0.
            var y = new Span<double>(blockBuffer, 0, n * n);
            y.Clear();
            for (int i = 0; i < n; i++)
                y[i * n + i] = 1.0;

            // L, forward: the structural zeros are skipped only when the factor keeps them exactly +0.0 (see remarks).
            SweepTriangular(l, upper: false, transpose: false, y, n, n, identityRightHandSides: KeepsZerosExactly(l, n));
            SweepTriangular(l, upper: false, transpose: true, y, n, n);    // Lᵀ, backward, in full

            for (int i = 0; i < n; i++)
                for (int c = 0; c < n; c++)
                    result[i, c] = y[i * n + c];
        }
        finally
        {
            System.Buffers.ArrayPool<double>.Shared.Return(blockBuffer);
        }
        return result;
    }

    /// <summary>
    ///     Whether forward substitution with the lower-triangular <paramref name="l" /> keeps a +0.0 right-hand side
    ///     exactly +0.0 above the diagonal: every entry below the diagonal finite (its product with +0.0 is a signed zero,
    ///     never NaN) and every diagonal entry above zero, +∞ included (the division keeps +0.0's sign). NaN, zero or a
    ///     negative diagonal entry, or a non-finite entry below it, answers false.
    /// </summary>
    /// <param name="l">The lower-triangular factor, at least n × n.</param>
    /// <param name="n">The order read.</param>
    /// <returns>True when <see cref="CholeskyInverse" /> may skip the structural zeros.</returns>
    private static bool KeepsZerosExactly(double[,] l, int n)
    {
        for (int i = 0; i < n; i++)
        {
            // Written as a negated comparison so that NaN fails it too.
            if (!(l[i, i] > 0.0))
                return false;
            for (int j = 0; j < i; j++)
                if (!double.IsFinite(l[i, j]))
                    return false;
        }
        return true;
    }

    /// <summary>
    ///     The right-side solve <c>V = B C⁻¹</c> of <see cref="CholeskySolve(double[,], double[,], bool)" /> for
    ///     <paramref name="rows" /> right-hand sides held row-major in a span, left in the transposed block: on return
    ///     <c>block[j * rows + r]</c> is <c>V[r, j]</c>. For a caller that solves a long list of rows a slice at a time
    ///     (the GP posterior over 2,048 candidates) without materializing B or V.
    /// </summary>
    /// <param name="l">The lower-triangular Cholesky factor L of C (n × n); its upper triangle is not read.</param>
    /// <param name="bRows">The right-hand sides, <paramref name="rows" /> rows of <paramref name="n" /> values, row-major; not written.</param>
    /// <param name="rows">The number of right-hand sides.</param>
    /// <param name="n">The number of unknowns, l's order.</param>
    /// <param name="block">At least n × rows values; receives the solution transposed.</param>
    /// <exception cref="IndexOutOfRangeException">A span is shorter than its stated size, or l is smaller than n × n.</exception>
    /// <remarks>
    ///     The same two sweeps the whole-matrix solve runs on its transposed block. Every right-hand side is one column of
    ///     the block, and a sweep updates a column from that column alone with the same operations whatever the block's
    ///     width (<see cref="SweepTriangular" />), so solving rows in slices gives each row the bits the whole-matrix solve
    ///     gives it.
    /// </remarks>
    internal static void CholeskySolveRightBlock(double[,] l, ReadOnlySpan<double> bRows, int rows, int n, Span<double> block)
    {
        for (int r = 0; r < rows; r++)
            for (int j = 0; j < n; j++)
                block[j * rows + r] = bRows[r * n + j];
        Span<double> y = block.Slice(0, n * rows);
        SweepTriangular(l, upper: false, transpose: false, y, n, rows);   // L, forward
        SweepTriangular(l, upper: false, transpose: true, y, n, rows);    // Lᵀ, backward
    }

    /// <summary>
    ///     Solves <c>op(a) Y = B</c> in place for a block of right-hand sides, one per column of the row-major block
    ///     <paramref name="y" />, which holds <c>B</c> on entry and <c>Y</c> on return; <c>op(a)</c> is <paramref name="a" />
    ///     or, with <paramref name="transpose" />, its transpose. Forward substitution when the effective system is lower
    ///     triangular (<paramref name="upper" /> XOR <paramref name="transpose" /> is false), back substitution otherwise.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation; only the effective triangle is read.</param>
    /// <param name="upper">Whether <paramref name="a" /> is upper triangular as stored.</param>
    /// <param name="transpose">Whether to solve with <paramref name="a" />'s transpose.</param>
    /// <param name="y">The block, <paramref name="n" /> rows (unknowns) of <paramref name="width" /> right-hand sides, row-major.</param>
    /// <param name="n">The number of unknowns per right-hand side; <paramref name="a" /> is at least n × n.</param>
    /// <param name="width">The number of right-hand sides.</param>
    /// <param name="identityRightHandSides">
    ///     True only for <see cref="CholeskyInverse" />'s forward sweep of the identity (width = n), with a factor
    ///     <see cref="KeepsZerosExactly" /> accepted: each column block then skips the rows above its first column, which
    ///     stay +0.0, and the terms of those rows, which change nothing (see <see cref="CholeskyInverse" />).
    /// </param>
    /// <exception cref="IndexOutOfRangeException">
    ///     <paramref name="a" /> is smaller than n × n or <paramref name="y" /> is shorter than n × width; checked before
    ///     anything is written.
    /// </exception>
    /// <exception cref="ArgumentException">
    ///     <paramref name="identityRightHandSides" /> is set for a backward sweep or a block that is not n × n.
    /// </exception>
    /// <remarks>
    ///     <para>
    ///         Row <c>i</c> starts as <c>b[i]</c>, then for each solved row <c>j</c> in ascending order becomes
    ///         <c>row_i - op(a)[i, j] * row_j</c>, then <c>row_i / op(a)[i, i]</c>: per element, exactly
    ///         <see cref="TriSolveVec" />'s <c>s -= op(a)[i, j] * x[j]</c> sequence and final division. Elements of a row
    ///         never mix, so the vector path computes each with the scalar path's operations (.NET never fuses the
    ///         multiplication and the subtraction on its own); the elements after the last whole vector take the scalar
    ///         path.
    ///     </para>
    ///     <para>
    ///         <b>Column blocks in registers (2026-12-07 perf pass).</b> The sweep used to update a whole row per solved
    ///         row <c>j</c>, loading and storing the row being solved again for every <c>j</c>. Columns never mix, so a
    ///         block of columns can be swept through every row on its own: each row's block (up to eight vectors) is
    ///         loaded once, updated in registers for every <c>j</c> in the same ascending order, divided, and stored. Each
    ///         element sees exactly the operations above in exactly that order, whatever the block layout, so the bits are
    ///         the row-at-a-time sweep's. The GP posterior's 64-candidate slices and the fit's <c>C⁻¹</c> run through here.
    ///     </para>
    /// </remarks>
    private static void SweepTriangular(
        double[,] a, bool upper, bool transpose, Span<double> y, int n, int width, bool identityRightHandSides = false)
    {
        // Every read below is unchecked, so the sizes are checked first; nothing is written when they are wrong.
        if (n < 0 || width < 0 || (long)y.Length < (long)n * width || a.GetLength(0) < n || a.GetLength(1) < n)
            throw new IndexOutOfRangeException("The triangular sweep's coefficient matrix or block is smaller than its sizes.");
        if (n == 0 || width == 0)
            return;

        // Transposition reverses which triangle holds the dependencies; XOR picks the substitution direction without
        // materializing the transposed coefficient matrix, as TriSolveVec does.
        bool effectiveUpper = upper ^ transpose;
        // The identity's structural zeros exist only above the diagonal of a forward sweep's n x n block; skipping them
        // anywhere else would drop real arithmetic.
        if (identityRightHandSides && (effectiveUpper || width != n))
            throw new ArgumentException("Only a forward sweep of the n x n identity has structural zeros to skip.");
        int column = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated && width >= System.Numerics.Vector<double>.Count)
        {
            // Vector path: blocks of eight vectors, then single vectors; the columns after the last whole vector take the
            // scalar path below.
            int vectorWidth = System.Numerics.Vector<double>.Count;
            for (; column <= width - 8 * vectorWidth; column += 8 * vectorWidth)
                SweepColumnsEightVectors(a, effectiveUpper, transpose, y, n, width, column, identityRightHandSides ? column : 0);
            for (; column <= width - vectorWidth; column += vectorWidth)
                SweepColumnsOneVector(a, effectiveUpper, transpose, y, n, width, column, identityRightHandSides ? column : 0);
        }
        // Scalar path: the remaining columns (all of them without vector hardware or for a block narrower than a vector).
        for (; column < width; column++)
            SweepColumnScalar(a, effectiveUpper, transpose, y, n, width, column, identityRightHandSides ? column : 0);
    }

    /// <summary>
    ///     <c>op(a)[i, j]</c>, the coefficient of unknown <paramref name="j" /> in equation <paramref name="i" />, read from
    ///     the stored orientation.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation.</param>
    /// <param name="transpose">Whether the system uses <paramref name="a" />'s transpose.</param>
    /// <param name="i">The equation (row of <c>op(a)</c>).</param>
    /// <param name="j">The unknown (column of <c>op(a)</c>).</param>
    /// <returns>The coefficient.</returns>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static double SweepCoefficient(double[,] a, bool transpose, int i, int j) => transpose ? a[j, i] : a[i, j];

    /// <summary>
    ///     <see cref="SweepTriangular" /> over eight vectors of columns starting at <paramref name="column" />, each row's
    ///     part held in eight registers while every earlier (forward) or later (backward) row is subtracted from it.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation; checked against <paramref name="n" /> by the caller.</param>
    /// <param name="effectiveUpper">Whether the effective system is upper triangular (back substitution).</param>
    /// <param name="transpose">Whether the system uses <paramref name="a" />'s transpose.</param>
    /// <param name="y">The row-major block; checked against n × width by the caller.</param>
    /// <param name="n">The number of unknowns (rows).</param>
    /// <param name="width">The block's row length.</param>
    /// <param name="column">The first column of the eight vectors; the block's columns up to <c>column + 8 * Vector.Count</c> exist.</param>
    /// <param name="skip">
    ///     Forward sweeps only: the leading rows left as they are and the leading terms not subtracted, because they are
    ///     the identity's structural zeros (the block's first column for <see cref="CholeskyInverse" />); 0 otherwise.
    /// </param>
    private static void SweepColumnsEightVectors(
        double[,] a, bool effectiveUpper, bool transpose, Span<double> y, int n, int width, int column, int skip)
    {
        int w = System.Numerics.Vector<double>.Count;
        ref double y0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y);
        // With skip = 0 these are every row in substitution order; a forward sweep's skipped rows are never visited.
        int first = effectiveUpper ? n - 1 : skip, step = effectiveUpper ? -1 : 1, rowsSwept = n - skip;
        for (int t = 0, i = first; t < rowsSwept; t++, i += step)
        {
            nuint at = (nuint)i * (nuint)width + (nuint)column;
            var x0 = System.Numerics.Vector.LoadUnsafe(ref y0, at);
            var x1 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)w);
            var x2 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(2 * w));
            var x3 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(3 * w));
            var x4 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(4 * w));
            var x5 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(5 * w));
            var x6 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(6 * w));
            var x7 = System.Numerics.Vector.LoadUnsafe(ref y0, at + (nuint)(7 * w));
            // The solved rows in ascending order: before i for forward substitution (from the first one not skipped),
            // after i for back substitution.
            int jStart = effectiveUpper ? i + 1 : skip, jEnd = effectiveUpper ? n : i;
            for (int j = jStart; j < jEnd; j++)
            {
                var c = new System.Numerics.Vector<double>(SweepCoefficient(a, transpose, i, j));
                nuint from = (nuint)j * (nuint)width + (nuint)column;
                x0 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from);
                x1 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)w);
                x2 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(2 * w));
                x3 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(3 * w));
                x4 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(4 * w));
                x5 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(5 * w));
                x6 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(6 * w));
                x7 -= c * System.Numerics.Vector.LoadUnsafe(ref y0, from + (nuint)(7 * w));
            }
            // A division, never a multiplication by the reciprocal, which would round differently.
            var d = new System.Numerics.Vector<double>(a[i, i]);
            System.Numerics.Vector.StoreUnsafe(x0 / d, ref y0, at);
            System.Numerics.Vector.StoreUnsafe(x1 / d, ref y0, at + (nuint)w);
            System.Numerics.Vector.StoreUnsafe(x2 / d, ref y0, at + (nuint)(2 * w));
            System.Numerics.Vector.StoreUnsafe(x3 / d, ref y0, at + (nuint)(3 * w));
            System.Numerics.Vector.StoreUnsafe(x4 / d, ref y0, at + (nuint)(4 * w));
            System.Numerics.Vector.StoreUnsafe(x5 / d, ref y0, at + (nuint)(5 * w));
            System.Numerics.Vector.StoreUnsafe(x6 / d, ref y0, at + (nuint)(6 * w));
            System.Numerics.Vector.StoreUnsafe(x7 / d, ref y0, at + (nuint)(7 * w));
        }
    }

    /// <summary>
    ///     <see cref="SweepTriangular" /> over one vector of columns starting at <paramref name="column" />, held in a
    ///     register through each row's updates.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation; checked against <paramref name="n" /> by the caller.</param>
    /// <param name="effectiveUpper">Whether the effective system is upper triangular (back substitution).</param>
    /// <param name="transpose">Whether the system uses <paramref name="a" />'s transpose.</param>
    /// <param name="y">The row-major block; checked against n × width by the caller.</param>
    /// <param name="n">The number of unknowns (rows).</param>
    /// <param name="width">The block's row length.</param>
    /// <param name="column">The first column of the vector; the block's columns up to <c>column + Vector.Count</c> exist.</param>
    /// <param name="skip">
    ///     Forward sweeps only: the leading rows left as they are and the leading terms not subtracted, because they are
    ///     the identity's structural zeros (the block's first column for <see cref="CholeskyInverse" />); 0 otherwise.
    /// </param>
    private static void SweepColumnsOneVector(
        double[,] a, bool effectiveUpper, bool transpose, Span<double> y, int n, int width, int column, int skip)
    {
        ref double y0 = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y);
        int first = effectiveUpper ? n - 1 : skip, step = effectiveUpper ? -1 : 1, rowsSwept = n - skip;
        for (int t = 0, i = first; t < rowsSwept; t++, i += step)
        {
            nuint at = (nuint)i * (nuint)width + (nuint)column;
            var x = System.Numerics.Vector.LoadUnsafe(ref y0, at);
            int jStart = effectiveUpper ? i + 1 : skip, jEnd = effectiveUpper ? n : i;
            for (int j = jStart; j < jEnd; j++)
            {
                var c = new System.Numerics.Vector<double>(SweepCoefficient(a, transpose, i, j));
                x -= c * System.Numerics.Vector.LoadUnsafe(ref y0, (nuint)j * (nuint)width + (nuint)column);
            }
            System.Numerics.Vector.StoreUnsafe(x / new System.Numerics.Vector<double>(a[i, i]), ref y0, at);
        }
    }

    /// <summary>
    ///     <see cref="SweepTriangular" /> for one column, the reference arithmetic the vector blocks reproduce lane by lane:
    ///     every column without vector hardware, or the columns after the last whole vector.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation; checked against <paramref name="n" /> by the caller.</param>
    /// <param name="effectiveUpper">Whether the effective system is upper triangular (back substitution).</param>
    /// <param name="transpose">Whether the system uses <paramref name="a" />'s transpose.</param>
    /// <param name="y">The row-major block; checked against n × width by the caller.</param>
    /// <param name="n">The number of unknowns (rows).</param>
    /// <param name="width">The block's row length.</param>
    /// <param name="column">The column swept.</param>
    /// <param name="skip">
    ///     Forward sweeps only: the leading rows left as they are and the leading terms not subtracted, because they are
    ///     the identity's structural zeros (the block's first column for <see cref="CholeskyInverse" />); 0 otherwise.
    /// </param>
    private static void SweepColumnScalar(
        double[,] a, bool effectiveUpper, bool transpose, Span<double> y, int n, int width, int column, int skip)
    {
        int first = effectiveUpper ? n - 1 : skip, step = effectiveUpper ? -1 : 1, rowsSwept = n - skip;
        for (int t = 0, i = first; t < rowsSwept; t++, i += step)
        {
            double x = y[i * width + column];
            int jStart = effectiveUpper ? i + 1 : skip, jEnd = effectiveUpper ? n : i;
            for (int j = jStart; j < jEnd; j++)
                x -= SweepCoefficient(a, transpose, i, j) * y[j * width + column];
            y[i * width + column] = x / a[i, i];
        }
    }

    /// <summary>
    ///     Solve <c>op(a) x = b</c> where <c>op(a)</c> is <c>a</c> (<paramref name="transpose" />
    ///     <c>false</c>) or <c>aᵀ</c> (<c>true</c>), <paramref name="a" /> triangular. The effective
    ///     system is upper-triangular (back substitution) iff <paramref name="upper" /> XOR
    ///     <paramref name="transpose" />.
    /// </summary>
    /// <param name="a">The triangular coefficient matrix in its stored orientation.</param>
    /// <param name="b">The right-hand-side vector; its length determines the system size.</param>
    /// <param name="x">Destination of the same length, either disjoint from or identical to the right-hand side.</param>
    /// <param name="upper">Whether the supplied coefficient matrix is upper triangular.</param>
    /// <param name="transpose">Whether to solve using the transposed coefficient matrix.</param>
    private static void TriSolveVec(double[,] a, ReadOnlySpan<double> b, Span<double> x, bool upper, bool transpose)
    {
        int n = b.Length;
        // Transposition reverses which triangle contains the dependency graph; XOR chooses the
        // substitution direction without materializing a transposed coefficient matrix.
        bool effectiveUpper = upper ^ transpose;

        double Get(int i, int j) => transpose ? a[j, i] : a[i, j];

        if (!effectiveUpper)
        {
            // Forward substitution, two rows side by side (2026-12-07 perf pass): row i and row i + 1 subtract the
            // unknowns before i in the same ascending order each would alone, as two independent chains that hide each
            // other's latency; row i + 1 then subtracts x[i] once row i has produced it, its last term in that order. Each
            // row's operations and their order are the single-row loop's, so are the bits. A last odd row runs alone.
            int i = 0;
            for (; i + 1 < n; i += 2)
            {
                double s0 = b[i];
                double s1 = b[i + 1];
                for (int j = 0; j < i; j++)
                {
                    double xj = x[j];
                    s0 -= Get(i, j) * xj;
                    s1 -= Get(i + 1, j) * xj;
                }
                double xi = s0 / Get(i, i);
                x[i] = xi;
                s1 -= Get(i + 1, i) * xi;
                x[i + 1] = s1 / Get(i + 1, i + 1);
            }
            for (; i < n; i++)
            {
                double s = b[i];
                for (int j = 0; j < i; j++)
                    s -= Get(i, j) * x[j];
                x[i] = s / Get(i, i);
            }
        }
        else
        {
            // Back substitution keeps one row at a time: a row's first term in ascending order is the unknown the row
            // below just produced, so consecutive rows cannot overlap without reordering a sum.
            for (int i = n - 1; i >= 0; i--)
            {
                double s = b[i];
                for (int j = i + 1; j < n; j++)
                    s -= Get(i, j) * x[j];
                x[i] = s / Get(i, i);
            }
        }
    }

    /// <summary>Reshape a row-major flattened <c>NDArray</c> back into a <c>double[rows, cols]</c>.</summary>
    /// <param name="nd">The NumSharp array whose row-major values are copied.</param>
    /// <param name="rows">The number of matrix rows to allocate or copy.</param>
    /// <param name="cols">The number of columns in the resulting matrix.</param>
    /// <returns>A new rectangular matrix filled from the source's row-major values.</returns>
    /// <remarks>
    ///     A C-contiguous float64 array that starts at its buffer's first element (every fresh gemm, outer product and
    ///     Cholesky factor here) is copied straight from its buffer into the matrix's elements, one copy and no flat array
    ///     in between (2026-12-07 perf pass: at n = 200 each product allocated two 320 KB large-object-heap arrays, and
    ///     CMA-ES and the GP took dozens of gen-2 collections per study). Any other layout (a transposed or sliced view, as
    ///     an eigenvector matrix may be) still goes through <c>ToArray</c>, which reads it in logical row-major order. Both
    ///     paths copy values, so the matrix is the same bit for bit.
    /// </remarks>
    private static double[,] To2D(NDArray nd, int rows, int cols)
    {
        var result = new double[rows, cols];
        To2DInto(nd, result, rows, cols);
        return result;
    }

    /// <summary>
    ///     <see cref="To2D" />'s copy into an existing <c>double[rows, cols]</c> (the caller's scratch matrix): the same two
    ///     paths, so the same values.
    /// </summary>
    /// <param name="nd">The NumSharp array whose row-major values are copied.</param>
    /// <param name="result">The rows × cols matrix that receives them; every element is overwritten.</param>
    /// <param name="rows">The number of matrix rows.</param>
    /// <param name="cols">The number of matrix columns.</param>
    private static void To2DInto(NDArray nd, double[,] result, int rows, int cols)
    {
        int count = rows * cols;
        if (count == 0)
            return;
        if (nd.typecode == NPTypeCode.Double && nd.Shape.IsContiguous && nd.Shape.Offset == 0 && nd.size == count)
        {
            // The matrix's elements are one row-major block of doubles; the NDArray's buffer holds the same order.
            Span<double> destination = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref System.Runtime.CompilerServices.Unsafe.As<byte, double>(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetArrayDataReference(result)),
                count);
            nd.Unsafe.Storage.AsSpan<double>().Slice(0, count).CopyTo(destination);
            return;
        }

        double[] flat = nd.ToArray<double>();
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                result[i, j] = flat[i * cols + j];
    }
}
