using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using DObj = DynamicObj.DynamicObj;

namespace OptunaSharp.Visualization.Plotly.Internal;

/// <summary>
///     Keeps text from a study out of the script of a chart's page. A page holds the figure as JSON inside a <c>&lt;script&gt;</c>
///     element, and Plotly.NET writes it there without escaping, so a study, a parameter, a category or an attribute named
///     <c>&lt;/script&gt;&lt;script&gt;…</c> ends the element and runs as a script of its own in the browser of everybody who
///     opens the page.
/// </summary>
/// <remarks>
///     <para>
///         The figure itself is made safe rather than the page, because the page is mostly written by Plotly.NET's own
///         <c>SaveHtml</c>, <c>Show</c> or <c>toEmbeddedHTML</c>. A text that could end or nest a script is replaced by the same
///         text in JSON's escaped spelling (<c>\u003c</c>), which every reader of the JSON turns back: the chart shows the
///         name as it is. plotly.py escapes in the same way.
///     </para>
///     <para>
///         Only the three sequences by which HTML leaves or re-enters a script are touched, so the figure of an ordinary study,
///         with its <c>&lt;br&gt;</c> and <c>&lt;extra&gt;</c> tags, stays exactly as it was.
///     </para>
/// </remarks>
internal static class ScriptText
{
    /// <summary>Makes every text in a part of a figure safe, in place and to any depth.</summary>
    /// <param name="part">A trace, a layout, a configuration, or an object inside one of them.</param>
    internal static void Protect(DObj part)
    {
        // A copy of the list, because the values are replaced meanwhile.
        foreach (KeyValuePair<string, object> property in part.GetProperties(true).ToList())
        {
            object? safe = Protected(property.Value);
            if (!ReferenceEquals(safe, property.Value))
                part.SetValue(property.Key, safe);
        }
    }

    /// <summary>A value with every text in it made safe.</summary>
    /// <param name="value">A property's value or a list's element.</param>
    /// <returns>The same object when nothing had to change; an object inside a figure is changed in place.</returns>
    private static object? Protected(object? value)
    {
        switch (value)
        {
            case string text when LeavesAScript(text):
                return new JRaw(JsonConvert.ToString(text, '"', StringEscapeHandling.EscapeHtml));
            case null or string or JToken:
                return value;
            case DObj part:
                Protect(part);
                return part;
            case IEnumerable list when MayHoldText(list):
                object?[] items = list.Cast<object?>().ToArray();
                bool changed = false;
                for (int i = 0; i < items.Length; i++)
                {
                    object? safe = Protected(items[i]);
                    changed |= !ReferenceEquals(safe, items[i]);
                    items[i] = safe;
                }
                return changed ? items : value;
            default:
                return value;
        }
    }

    /// <summary>
    ///     Whether a text holds one of the sequences that HTML's rules for script elements react to: the end tag, a comment's
    ///     beginning, and a start tag, which after a comment's beginning makes the page swallow everything up to the end tag
    ///     after next.
    /// </summary>
    /// <param name="text">The text.</param>
    /// <returns><c>true</c> when it must not stand in a script as it is.</returns>
    private static bool LeavesAScript(string text)
        => text.Contains('<')
           && (text.Contains("</script", StringComparison.OrdinalIgnoreCase)
               || text.Contains("<script", StringComparison.OrdinalIgnoreCase)
               || text.Contains("<!--", StringComparison.Ordinal));

    /// <summary>Whether a list could hold text. A list of numbers can be long, and its type tells without a look at the elements.</summary>
    /// <param name="list">The list.</param>
    /// <returns><c>false</c> for lists of numbers, truth values and times.</returns>
    private static bool MayHoldText(IEnumerable list)
    {
        Type? element = list.GetType() is { IsArray: true } array
            ? array.GetElementType()
            : list.GetType().GetInterfaces().FirstOrDefault(i => i.IsGenericType && i.GetGenericTypeDefinition() == typeof(IEnumerable<>))
                ?.GetGenericArguments()[0];
        if (element is null)
            return true;
        element = Nullable.GetUnderlyingType(element) ?? element;
        return !element.IsPrimitive && element != typeof(decimal) && element != typeof(DateTime);
    }
}
