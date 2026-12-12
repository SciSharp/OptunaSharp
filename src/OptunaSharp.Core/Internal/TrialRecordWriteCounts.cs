using System;

namespace OptunaSharp.Internal;

/// <summary>
///     The groups of a trial record's dictionaries that one storage write replaces together in Optuna's copy-on-write
///     storages (<c>InMemoryStorage</c>, <c>JournalStorage</c>), and that <see cref="Trial" /> updates in place on its
///     own record. Which groups a cached record still shares with the trial decides what the trial's later writes show
///     in the per-ask trial cache (QA-105).
/// </summary>
/// <remarks>
///     Python's <c>set_trial_param</c> replaces <c>params</c> and <c>distributions</c> at once, so they form one group;
///     each of the other writes replaces exactly one dictionary. A state change (<c>set_trial_state_values</c>) replaces
///     none of them, so it has no group.
/// </remarks>
[Flags]
internal enum TrialRecordGroups
{
    /// <summary>No group: a cached record that shares nothing with the trial shows none of its later writes.</summary>
    None = 0,

    /// <summary>The <c>params</c> and <c>distributions</c> dictionaries, replaced together by a parameter write.</summary>
    Params = 1,

    /// <summary>The <c>user_attrs</c> dictionary, replaced by a user-attribute write.</summary>
    UserAttrs = 2,

    /// <summary>The <c>system_attrs</c> dictionary, replaced by a system-attribute write (constraints included).</summary>
    SystemAttrs = 4,

    /// <summary>The <c>intermediate_values</c> dictionary, replaced by a report.</summary>
    IntermediateValues = 8,

    /// <summary>Every group: a cached record fetched before any write since the trial was created shares them all.</summary>
    All = Params | UserAttrs | SystemAttrs | IntermediateValues,
}

/// <summary>
///     How many writes a stored trial record's lineage has taken in each <see cref="TrialRecordGroups" /> group, carried
///     from one stored version of the record to the next by <see cref="FrozenTrial.ShallowCopy" /> (QA-105).
/// </summary>
/// <remarks>
///     <para>Optuna's storages copy a record on every write and give a fresh dictionary only to the group written, so a
///     record version keeps sharing every other group with the object a <see cref="Trial" /> was created from, which the
///     <c>Trial</c> then updates in place. A version therefore shows the trial's later writes to a group exactly when no
///     write to that group happened between the trial's creation and the version: when the version's count for the group
///     still equals the count the trial read at creation.</para>
///     <para>Only the storages that hand out their own records (the in-memory and journal storages) count; every other
///     record keeps zeros, and <see cref="Trial" /> never compares those. A counter would have to wrap around
///     <see cref="int.MaxValue" /> writes to one group of one trial before a version could be mistaken for an older one.</para>
/// </remarks>
internal struct TrialRecordWriteCounts
{
    /// <summary>Parameter writes (<c>set_trial_param</c>), each replacing <c>params</c> and <c>distributions</c>.</summary>
    internal int Params;

    /// <summary>User-attribute writes, single or bulk; each replaces <c>user_attrs</c>.</summary>
    internal int UserAttrs;

    /// <summary>System-attribute writes, single or bulk; each replaces <c>system_attrs</c>.</summary>
    internal int SystemAttrs;

    /// <summary>Intermediate-value writes (reports); each replaces <c>intermediate_values</c>.</summary>
    internal int IntermediateValues;

    /// <summary>Counts one write to <paramref name="group" />.</summary>
    /// <param name="group">Exactly one group: the one the write replaces. A combined or empty flag counts nothing.</param>
    /// <remarks>
    ///     Called by the storages under their own lock, on the record the write lands in (the stored object written in
    ///     place, or its fresh copy), so a record already handed to a reader never changes its counts.
    /// </remarks>
    internal void Count(TrialRecordGroups group)
    {
        switch (group)
        {
            case TrialRecordGroups.Params:
                Params++;
                break;
            case TrialRecordGroups.UserAttrs:
                UserAttrs++;
                break;
            case TrialRecordGroups.SystemAttrs:
                SystemAttrs++;
                break;
            case TrialRecordGroups.IntermediateValues:
                IntermediateValues++;
                break;
        }
    }

    /// <summary>
    ///     The groups this record version still shares with the trial object created when the lineage had
    ///     <paramref name="atCreation" /> counts: those with no write in between.
    /// </summary>
    /// <param name="atCreation">The counts of the record the trial was created from, read under the storage's lock.</param>
    /// <returns>The groups whose counts are unchanged; <see cref="TrialRecordGroups.All" /> for an unwritten record.</returns>
    internal readonly TrialRecordGroups SharedWith(in TrialRecordWriteCounts atCreation)
    {
        var shared = TrialRecordGroups.None;
        if (Params == atCreation.Params)
            shared |= TrialRecordGroups.Params;
        if (UserAttrs == atCreation.UserAttrs)
            shared |= TrialRecordGroups.UserAttrs;
        if (SystemAttrs == atCreation.SystemAttrs)
            shared |= TrialRecordGroups.SystemAttrs;
        if (IntermediateValues == atCreation.IntermediateValues)
            shared |= TrialRecordGroups.IntermediateValues;
        return shared;
    }
}
