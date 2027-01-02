using System;
using System.Collections;
using System.Globalization;
using System.Text;
using OptunaSharp.Distributions;

namespace OptunaSharp.Internal;

/// <summary>
///     Renders values the way CPython's <c>repr()</c> / <c>str()</c> do, so that OptunaSharp can
///     reproduce Optuna's error and log messages verbatim (a plan §2 ground rule). The float
///     formatting also backs the Python-compatible JSON writer — CPython's <c>json</c> uses
///     <c>float.__repr__</c> for numbers.
/// </summary>
internal static class PythonRepr
{
    /// <summary>
    ///     CPython <c>str(datetime)</c> of a naive datetime, i.e. <c>isoformat(sep=" ")</c>: <c>YYYY-MM-DD HH:MM:SS</c>,
    ///     plus <c>.ffffff</c> only when the microsecond is not zero. Use it wherever Optuna puts a datetime in an
    ///     f-string; .NET's default <see cref="DateTime.ToString()" /> follows the machine's culture (<c>12/16/2026</c>,
    ///     <c>16.12.2026</c>, AM/PM) and never matches.
    /// </summary>
    /// <param name="value">The naive local datetime (as Optuna stores trial datetimes); its kind is ignored.</param>
    /// <returns>The text Python prints for the same datetime, identical under every culture.</returns>
    /// <remarks>
    ///     Python datetimes hold whole microseconds, .NET's ticks are 100 ns: the fraction is the truncated microsecond
    ///     (<c>ffffff</c>), and a value whose only fraction is below one microsecond prints without one, as a Python
    ///     datetime built from it would. The format is invariant because <c>:</c> in a custom .NET format is the culture's
    ///     time separator, not a literal.
    /// </remarks>
    internal static string DatetimeStr(DateTime value) =>
        value.ToString(
            value.Ticks % TimeSpan.TicksPerSecond / TimeSpan.TicksPerMicrosecond == 0
                ? "yyyy-MM-dd HH:mm:ss"
                : "yyyy-MM-dd HH:mm:ss.ffffff",
            CultureInfo.InvariantCulture);

    /// <summary>
    ///     CPython <c>repr(float)</c>: the shortest decimal string that round-trips, formatted
    ///     fixed when the decimal point position is in (-4, 16], scientific otherwise
    ///     (see CPython <c>pystrtod.c: format_float_short</c>, mode 'r').
    /// </summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>The Python-style floating-point literal, including nonfinite-value spellings.</returns>
    internal static string FloatRepr(double value)
    {
        if (double.IsNaN(value))
            return "nan";
        if (double.IsPositiveInfinity(value))
            return "inf";
        if (double.IsNegativeInfinity(value))
            return "-inf";

        Span<char> text = stackalloc char[FloatBufferLength];
        int length = FormatFinite(value, text);
        return new string(text[..length]);
    }

    // A round-trip double has at most 17 significant digits. Both invariant
    // "R" and Python's signed, padded exponent fit in 32 characters.
    /// <summary>
    ///     Character capacity reserved for the round-trip digits, sign, decimal point and exponent of a double.
    /// </summary>
    internal const int FloatBufferLength = 32;

    /// <summary>Write a finite double using Python's repr cutoffs, including signed zero.</summary>
    /// <param name="value">Finite value to represent, including either sign of zero.</param>
    /// <param name="text">Destination with at least <see cref="FloatBufferLength" /> characters of space.</param>
    /// <returns>Number of characters written at the start of the destination.</returns>
    /// <exception cref="System.InvalidOperationException">
    ///     The round-trip digits do not fit the internal scratch buffer.
    /// </exception>
    internal static int FormatFinite(double value, Span<char> text)
    {
        Span<char> scratch = stackalloc char[FloatBufferLength];
        if (!value.TryFormat(scratch, out int written, "R", CultureInfo.InvariantCulture))
            throw new InvalidOperationException("Round-trip double did not fit the formatting buffer.");

        int pos = 0;
        if (scratch[0] == '-')
            text[pos++] = '-';
        Span<char> digits = scratch[pos..written];
        int e = digits.IndexOfAny('E', 'e');
        int exponent = 0;
        if (e >= 0)
        {
            exponent = int.Parse(digits[(e + 1)..], CultureInfo.InvariantCulture);
            digits = digits[..e];
        }
        int dot = digits.IndexOf('.');
        // A shortest fixed-point token with a fractional part is already
        // Python's spelling inside its exponent cutoffs. Keep the normalizer
        // for integers, signed zero, scientific notation and trailing zeros.
        if (e < 0 && dot is > 0 and <= 16 && digits[^1] != '0'
            && !digits.StartsWith("0.0000") && text.Length >= written)
        {
            scratch[..written].CopyTo(text);
            return written;
        }
        int decpt = (dot < 0 ? digits.Length : dot) + exponent;
        if (dot >= 0)
        {
            digits[(dot + 1)..].CopyTo(digits[dot..]);
            digits = digits[..^1];
        }
        while (digits.Length > 1 && digits[0] == '0')
        {
            digits = digits[1..];
            decpt--;
        }
        while (digits.Length > 1 && digits[^1] == '0')
            digits = digits[..^1];
        if (digits[0] == '0') decpt = 1;

        if (decpt <= -4 || decpt > 16)
        {
            text[pos++] = digits[0];
            if (digits.Length > 1)
            {
                text[pos++] = '.';
                digits[1..].CopyTo(text[pos..]);
                pos += digits.Length - 1;
            }
            int sciExp = decpt - 1;
            text[pos++] = 'e';
            text[pos++] = sciExp < 0 ? '-' : '+';
            if (!Math.Abs(sciExp).TryFormat(text[pos..], out int count, "D2", CultureInfo.InvariantCulture))
                throw new ArgumentException("The destination is too short.", nameof(text));
            return pos + count;
        }
        if (decpt <= 0)
        {
            text[pos++] = '0';
            text[pos++] = '.';
            text.Slice(pos, -decpt).Fill('0');
            pos -= decpt;
            digits.CopyTo(text[pos..]);
            return pos + digits.Length;
        }
        if (decpt >= digits.Length)
        {
            digits.CopyTo(text[pos..]);
            text.Slice(pos + digits.Length, decpt - digits.Length).Fill('0');
            pos += decpt;
            text[pos++] = '.';
            text[pos++] = '0';
            return pos;
        }

        digits[..decpt].CopyTo(text[pos..]);
        text[pos + decpt] = '.';
        digits[decpt..].CopyTo(text[(pos + decpt + 1)..]);
        return pos + digits.Length + 1;
    }

    /// <summary>
    ///     CPython <c>repr(str)</c>: single-quoted unless the text contains <c>'</c> but no <c>"</c>, with
    ///     <c>\\</c>, <c>\n</c>, <c>\r</c>, <c>\t</c> and the quote escaped, and every character Python
    ///     considers non-printable written as <c>\xNN</c>, <c>\uNNNN</c> or <c>\UNNNNNNNN</c>.
    /// </summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>A quoted Python-style string literal with the required escapes.</returns>
    /// <remarks>
    ///     Non-ASCII characters follow <c>unicode_repr</c> in <c>Objects/unicodeobject.c</c>: printable ones
    ///     are kept as they are, the others (format and control characters, separators other than the ASCII
    ///     space, private-use, unassigned and lone surrogate code points) are escaped. A surrogate pair is one
    ///     code point, as it is in a Python <c>str</c>. The verdict comes from .NET's Unicode tables, so a
    ///     character assigned after the Unicode version of the running .NET can differ from CPython's.
    /// </remarks>
    internal static string StringRepr(string value)
    {
        char quote = '\'';
        if (value.IndexOf('\'') >= 0 && value.IndexOf('"') < 0)
            quote = '"';

        var sb = new StringBuilder(value.Length + 2);
        sb.Append(quote);
        for (int i = 0; i < value.Length; i++)
        {
            char c = value[i];
            switch (c)
            {
                case '\\':
                    sb.Append("\\\\");
                    continue;
                case '\n':
                    sb.Append("\\n");
                    continue;
                case '\r':
                    sb.Append("\\r");
                    continue;
                case '\t':
                    sb.Append("\\t");
                    continue;
            }
            if (c == quote)
            {
                sb.Append('\\').Append(c);
                continue;
            }
            if (c < 0x20 || c == 0x7f)
            {
                sb.Append("\\x").Append(((int)c).ToString("x2", CultureInfo.InvariantCulture));
                continue;
            }
            if (c < 0x7f)
            {
                sb.Append(c);
                continue;
            }

            // Python strings hold code points, so a surrogate pair is one character there; a lone surrogate
            // stays a code point of its own (category Cs) and is escaped below.
            int codePoint = c;
            int width = 1;
            if (char.IsHighSurrogate(c) && i + 1 < value.Length && char.IsLowSurrogate(value[i + 1]))
            {
                codePoint = char.ConvertToUtf32(c, value[i + 1]);
                width = 2;
            }
            if (IsPrintable(codePoint))
                sb.Append(value, i, width);
            else if (codePoint <= 0xff)
                sb.Append("\\x").Append(codePoint.ToString("x2", CultureInfo.InvariantCulture));
            else if (codePoint <= 0xffff)
                sb.Append("\\u").Append(codePoint.ToString("x4", CultureInfo.InvariantCulture));
            else
                sb.Append("\\U").Append(codePoint.ToString("x8", CultureInfo.InvariantCulture));
            i += width - 1;
        }
        sb.Append(quote);
        return sb.ToString();
    }

    /// <summary>
    ///     CPython's <c>Py_UNICODE_ISPRINTABLE</c> for a non-ASCII code point: everything except the
    ///     "Other" (Cc, Cf, Cs, Co, Cn) and "Separator" (Zs, Zl, Zp) categories.
    /// </summary>
    /// <param name="codePoint">The Unicode code point to classify; ASCII is handled by the caller.</param>
    /// <returns><see langword="true" /> when <c>repr()</c> writes the character as it is.</returns>
    private static bool IsPrintable(int codePoint)
        => CharUnicodeInfo.GetUnicodeCategory(codePoint) switch
        {
            UnicodeCategory.Control or UnicodeCategory.Format or UnicodeCategory.Surrogate
                or UnicodeCategory.PrivateUse or UnicodeCategory.OtherNotAssigned
                or UnicodeCategory.SpaceSeparator or UnicodeCategory.LineSeparator
                or UnicodeCategory.ParagraphSeparator => false,
            _ => true,
        };

    /// <summary>CPython <c>repr(value)</c> for the JSON-ish object model OptunaSharp carries around.</summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>The Python-style diagnostic representation of the supplied value.</returns>
    internal static string Repr(object? value)
    {
        switch (value)
        {
            case null:
                return "None";
            case bool b:
                return b ? "True" : "False";
            case string s:
                return StringRepr(s);
            case double d:
                return FloatRepr(d);
            case float f:
                return FloatRepr(f);
            case sbyte or byte or short or ushort or int or uint or long:
                return Convert.ToInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture);
            case ulong ul:
                return ul.ToString(CultureInfo.InvariantCulture);
            case CategoricalChoice choice:
                return Repr(choice.Value);
            case IDictionary dict:
                return DictRepr(dict);
            case IEnumerable seq:
                return ListRepr(seq);
            default:
                return value.ToString() ?? "None";
        }
    }

    /// <summary>CPython <c>str(value)</c>: like <see cref="Repr" /> but raw for strings.</summary>
    /// <param name="value">The value to convert, format, or compare using the operation's stated convention.</param>
    /// <returns>The Python-style user-facing text for the supplied value.</returns>
    internal static string Str(object? value)
        => value is string s ? s : value is CategoricalChoice c && c.Value is string cs ? cs : Repr(value);

    /// <summary>Python list repr: <c>[a, b]</c>.</summary>
    /// <param name="values">The ordered values to aggregate or format.</param>
    /// <returns>A bracketed comma-separated Python list representation.</returns>
    internal static string ListRepr(IEnumerable values)
    {
        var sb = new StringBuilder("[");
        bool first = true;
        foreach (var item in values)
        {
            if (!first)
                sb.Append(", ");
            sb.Append(Repr(item));
            first = false;
        }
        return sb.Append(']').ToString();
    }

    /// <summary>Python tuple repr: <c>(a, b)</c>, with the single-element trailing comma <c>(a,)</c>.</summary>
    /// <param name="values">The ordered values to aggregate or format.</param>
    /// <returns>A parenthesized Python tuple representation, including the singleton comma when needed.</returns>
    internal static string TupleRepr(IEnumerable values)
    {
        var sb = new StringBuilder("(");
        int count = 0;
        foreach (var item in values)
        {
            if (count > 0)
                sb.Append(", ");
            sb.Append(Repr(item));
            count++;
        }
        if (count == 1)
            sb.Append(',');
        return sb.Append(')').ToString();
    }

    /// <summary>Python dict repr: <c>{'a': 1, 'b': 2}</c> in insertion order.</summary>
    /// <param name="dict">The dictionary whose insertion-ordered keys and values are processed.</param>
    /// <returns>A Python dictionary representation preserving enumeration order.</returns>
    internal static string DictRepr(IDictionary dict)
    {
        var sb = new StringBuilder("{");
        bool first = true;
        foreach (DictionaryEntry entry in dict)
        {
            if (!first)
                sb.Append(", ");
            sb.Append(Repr(entry.Key)).Append(": ").Append(Repr(entry.Value));
            first = false;
        }
        return sb.Append('}').ToString();
    }

    /// <summary>Python set repr over string elements: <c>{'a', 'b'}</c> (or <c>set()</c> when empty).</summary>
    /// <param name="values">The ordered values to aggregate or format.</param>
    /// <returns>A Python set representation, with the empty-set spelling when needed.</returns>
    internal static string SetRepr(IEnumerable values)
    {
        var sb = new StringBuilder("{");
        bool first = true;
        foreach (var item in values)
        {
            if (!first)
                sb.Append(", ");
            sb.Append(Repr(item));
            first = false;
        }
        if (first)
            return "set()";
        return sb.Append('}').ToString();
    }
}
