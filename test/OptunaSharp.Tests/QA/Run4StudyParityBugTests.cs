using AwesomeAssertions;
using OptunaSharp.Storages;

namespace OptunaSharp.Tests.QA;

/// <summary>
///     Study-utility parity bugs found by QA run 4 (2026-12-11, <c>docs/qa/QA_RUN4_2026-12-11.md</c>). Expected values
///     are Optuna 5.0.0's (the vendored <c>refs/optuna</c>). Each test fails today and passes once fixed, at which point
///     its <c>[OpenBugs]</c> category should be removed and the test kept as a regression guard.
/// </summary>
[TestClass]
public class Run4StudyParityBugTests
{
    /// <summary>
    ///     QA-103: Optuna's <c>copy_study</c> names the copy <c>to_study_name or from_study_name</c>, so an empty
    ///     <c>to_study_name</c> (falsy in Python) copies the study under its source name. The port's <c>CopyStudy</c>
    ///     uses <c>toStudyName ?? fromStudyName</c>, which only replaces <see langword="null" />, and creates a study
    ///     whose name is the empty string.
    /// </summary>
    /// <remarks>
    ///     Observed 2026-12-11 with Optuna 5.0.0 on two in-memory storages: <c>copy_study(from_study_name="src", ...,
    ///     to_study_name="")</c> leaves <c>get_all_study_names(dst) == ['src']</c>; the port leaves <c>['']</c>. The same
    ///     Python-truthiness-vs-<c>??</c> class as QA-100 (the LightGBM tuner's <c>eval_at</c>).
    /// </remarks>
    [TestMethod]
    [OpenBugs]
    public void CopyStudy_EmptyTargetName_CopiesUnderTheSourceName()
    {
        var src = new InMemoryStorage();
        var dst = new InMemoryStorage();
        var study = Optuna.CreateStudy(studyName: "src", storage: src);
        study.Optimize(t => t.SuggestFloat("x", 0, 1), nTrials: 2);

        Optuna.CopyStudy(fromStudyName: "src", fromStorage: src, toStorage: dst, toStudyName: "");

        Optuna.GetAllStudyNames(dst).Should().Equal(new[] { "src" },
            "Optuna treats an empty to_study_name as absent (`to_study_name or from_study_name`)");
    }
}
