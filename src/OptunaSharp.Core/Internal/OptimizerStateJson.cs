using System;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using OptunaSharp.Collections;

namespace OptunaSharp.Internal;

/// <summary>
///     One restored optimizer for samplers whose candidate draws always reseed and leave the
///     learned state intact. Taking it removes it from the cache. After Tell, only a
///     snapshot of the new, successfully persisted state may be published.
/// </summary>
/// <typeparam name="T">Optimizer type whose learned state is represented by the persisted text.</typeparam>
internal sealed class OptimizerSnapshot<T> where T : class
{
    private readonly string _text;
    /// <summary>The restored optimizer owned by this snapshot until the sampler takes it.</summary>
    internal T Optimizer { get; }

    /// <summary>Pairs the exact persisted text with the optimizer it represents.</summary>
    /// <param name="text">Tagged optimizer state read from or written to trial attributes.</param>
    /// <param name="optimizer">Optimizer in the state described by the text.</param>
    private OptimizerSnapshot(string text, T optimizer)
    {
        _text = text;
        Optimizer = optimizer;
    }

    // For optimizers whose entire learned state round-trips unchanged. Named
    // NaN literals lose their payload, so those states must be read back.
    /// <summary>Decides whether a successfully persisted optimizer can be reused without deserialization.</summary>
    /// <param name="text">Exact state text stored on the trial.</param>
    /// <param name="optimizer">Optimizer that produced the persisted state.</param>
    /// <returns>A snapshot, or null if a named NaN could lose its payload during serialization.</returns>
    internal static OptimizerSnapshot<T>? FromPersisted(string text, T optimizer)
        => text.Contains("\"NaN\"", StringComparison.Ordinal) ? null : new(text, optimizer);

    /// <summary>Atomically empties the cache and restores the state of the selected trial.</summary>
    /// <param name="cache">Single-use snapshot slot, cleared even when there is no holder.</param>
    /// <param name="holder">Trial carrying the optimizer chunks, or null when no state exists.</param>
    /// <param name="prefix">System attribute prefix for this optimizer.</param>
    /// <param name="deserialize">Restores an optimizer when the stored text differs from the cached state.</param>
    /// <returns>The matching snapshot or a newly restored one, or null if there is no holder.</returns>
    /// <exception cref="System.Exception">
    ///     Failures while reading the chunks or deserializing the optimizer propagate.
    /// </exception>
    internal static OptimizerSnapshot<T>? Take(ref OptimizerSnapshot<T>? cache,
        FrozenTrial? holder, string prefix, Func<string, T> deserialize)
    {
        var cached = System.Threading.Interlocked.Exchange(ref cache, null);
        if (holder is null)
            return null;
        string text = OptimizerStateJson.ReadChunks(holder, prefix, cached?._text);
        return cached is not null && string.Equals(text, cached._text, StringComparison.Ordinal)
            ? cached
            : new OptimizerSnapshot<T>(text, deserialize(text));
    }
}

/// <summary>
///     The single System.Text.Json configuration for every sampler's persisted optimizer state — the
///     tagged JSON that CMA-ES (all three variants), LM-CMA, VkD-CMA, DE, PSO and the OpenAI-ES / SNES /
///     xNES samplers store in trial system attributes where Optuna stores its pickled optimizer.
/// </summary>
/// <remarks>
///     <para><b>Why named floating-point literals.</b> Optuna pickles its optimizers, and pickle stores
///     <c>inf</c>, <c>-inf</c> and <c>nan</c> like any other float. System.Text.Json's default options
///     refuse them: writing a state that holds one throws <see cref="System.ArgumentException" />
///     (".NET number values such as positive and negative infinity cannot be written as valid JSON").
///     A single ±inf objective value — routine for a diverged training run — reaches CMA-ES's
///     <c>funhist</c> and the fitness arrays of the population samplers, so before this type existed every
///     later ask of such a study failed. <see cref="JsonNumberHandling.AllowNamedFloatingPointLiterals" />
///     writes those values as the JSON strings <c>"Infinity"</c>, <c>"-Infinity"</c> and <c>"NaN"</c>
///     and reads them back to the same <see cref="double" />; finite numbers are written exactly as the
///     default options write them.</para>
///     <para><b>Compatibility.</b> Reading still accepts plain JSON numbers, and property names and shapes
///     are untouched, so a state stored by an earlier OptunaSharp version (which could only ever hold
///     finite values) restores unchanged. The output never contains a newline, which the samplers rely on
///     to split their <c>&lt;tag&gt;\n&lt;json&gt;</c> payloads.</para>
///     <para>Footgun: route every optimizer-state write and read through this type. A call site that falls
///     back to <c>JsonSerializer</c>'s default options reintroduces the ±inf crash for that sampler only,
///     and nothing else fails until a study produces an infinite value.</para>
/// </remarks>
internal static class OptimizerStateJson
{
    /// <summary>Write each chunk directly, in numeric order, under RDBStorage's 2046-character limit.</summary>
    /// <param name="storage">Storage receiving the trial system attributes.</param>
    /// <param name="trialId">Storage identifier of the trial that carries the state.</param>
    /// <param name="prefix">Key stem followed by a colon and the zero-based chunk number.</param>
    /// <param name="text">Tagged optimizer state to split into consecutive chunks.</param>
    /// <exception cref="System.Exception">
    ///     A storage write failed. Earlier chunks may already have been written.
    /// </exception>
    internal static void WriteChunks(Storages.BaseStorage storage, int trialId, string prefix, string text)
    {
        const int chunkSize = 2045;
        for (int offset = 0; offset < text.Length; offset += chunkSize)
        {
            string key = string.Create(CultureInfo.InvariantCulture, $"{prefix}:{offset / chunkSize}");
            storage.SetTrialSystemAttr(trialId, key, text.Substring(offset, Math.Min(chunkSize, text.Length - offset)));
        }
    }

    // The usual case is a second ask from the same generation. Check both
    // keys and contents without building another set of strings. Reordered or
    // malformed chunks still go through the general reader and its validation.
    /// <summary>Checks whether matching attributes already form the cached text in numeric chunk order.</summary>
    /// <param name="attrs">Trial system attributes in insertion order.</param>
    /// <param name="prefix">Key stem identifying the state chunks.</param>
    /// <param name="text">Previously assembled state to compare against.</param>
    /// <returns>True only when the keys and their values cover the complete text in order.</returns>
    private static bool EqualsInOrder(OrderedDict<string, object?> attrs, string prefix, string text)
    {
        Span<char> digits = stackalloc char[10];
        int part = 0, offset = 0;
        foreach (var (key, value) in attrs)
        {
            if (!key.StartsWith(prefix, StringComparison.Ordinal)) continue;
            if (key.Length <= prefix.Length || key[prefix.Length] != ':' ||
                !part.TryFormat(digits, out int length, provider: CultureInfo.InvariantCulture) ||
                !key.AsSpan(prefix.Length + 1).SequenceEqual(digits[..length]) ||
                value is not string chunk || !text.AsSpan(offset).StartsWith(chunk.AsSpan(), StringComparison.Ordinal))
                return false;
            offset += chunk.Length;
            part++;
        }
        return part != 0 && offset == text.Length;
    }

    /// <summary>
    ///     Reassemble tagged optimizer text in numeric order. Validate every matching value
    ///     before indexing so corrupt attributes fail in the same order as the dictionary copy.
    /// </summary>
    /// <param name="holder">Trial that owns the saved state.</param>
    /// <param name="prefix">Key stem identifying the numbered chunks.</param>
    /// <param name="previous">Prior state string that can be reused when its contents match exactly.</param>
    /// <returns>Concatenated state text in chunk order, or the empty string when no chunks match.</returns>
    /// <exception cref="System.InvalidCastException">A matching non-null attribute is not a string.</exception>
    /// <exception cref="System.Collections.Generic.KeyNotFoundException">
    ///     The matching attributes omit an expected chunk number.
    /// </exception>
    internal static string ReadChunks(FrozenTrial holder, string prefix, string? previous = null)
    {
        var attrs = holder.SystemAttrs;
        int count = 0;
        if (attrs is OrderedDict<string, object?> ordered)
        {
            if (previous is not null && EqualsInOrder(ordered, prefix, previous))
                return previous;
            foreach (var (key, value) in ordered)
                if (key.StartsWith(prefix, StringComparison.Ordinal))
                {
                    _ = (string?)value; // Validate all matching values before indexing, including malformed keys.
                    count++;
                }
        }
        else
        {
            foreach (var (key, value) in attrs)
                if (key.StartsWith(prefix, StringComparison.Ordinal))
                {
                    _ = (string?)value;
                    count++;
                }
        }
        if (count == 1)
            return (string?)attrs[prefix + ":0"] ?? string.Empty;

        // Multiple asks in a generation see the same chunks. Compare their actual
        // contents, including lengths, before sharing the last parsed string.
        var chunks = new string[count];
        int offset = 0;
        for (int part = 0; part < count; part++)
        {
            string key = string.Create(CultureInfo.InvariantCulture, $"{prefix}:{part}");
            string chunk = (string?)attrs[key] ?? string.Empty;
            chunks[part] = chunk;
            if (previous is not null && !previous.AsSpan(offset).StartsWith(chunk.AsSpan(), StringComparison.Ordinal))
                previous = null;
            offset += chunk.Length;
        }
        return previous is not null && previous.Length == offset ? previous : string.Concat(chunks);
    }

    // One shared, immutable instance: JsonSerializerOptions caches type metadata per instance, so a fresh
    // instance per call would rebuild the converters on every trial.
    private static readonly JsonSerializerOptions Options = new()
    {
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    /// <summary>Serializes an optimizer-state DTO, encoding non-finite doubles as named literals.</summary>
    /// <typeparam name="T">The optimizer's state DTO type (for example <c>CmaState</c>).</typeparam>
    /// <param name="state">The state snapshot to persist; non-finite values are allowed anywhere in it.</param>
    /// <returns>Single-line JSON text for the snapshot.</returns>
    /// <exception cref="System.NotSupportedException"><typeparamref name="T" /> contains a member type System.Text.Json cannot serialize.</exception>
    internal static string Serialize<T>(T state) => JsonSerializer.Serialize(state, Options);

    /// <summary>Deserializes an optimizer-state DTO written by <see cref="Serialize{T}" /> or by an earlier OptunaSharp version.</summary>
    /// <typeparam name="T">The optimizer's state DTO type the payload was written from.</typeparam>
    /// <param name="json">The JSON text after the sampler's <c>&lt;tag&gt;\n</c> prefix.</param>
    /// <returns>The reconstructed, non-null state snapshot.</returns>
    /// <exception cref="JsonException">The text is not valid JSON for <typeparamref name="T" />, or it is the JSON literal <c>null</c>.</exception>
    /// <exception cref="System.NotSupportedException"><typeparamref name="T" /> contains a member type System.Text.Json cannot deserialize.</exception>
    internal static T Deserialize<T>(string json)
        // A bare `null` payload can only come from a corrupted or foreign attribute; failing here with a
        // JsonException beats the NullReferenceException the restore code would otherwise hit later.
        => JsonSerializer.Deserialize<T>(json, Options)
           ?? throw new JsonException($"The persisted {typeof(T).Name} is the JSON literal null.");
}
