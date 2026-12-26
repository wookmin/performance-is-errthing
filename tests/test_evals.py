"""Checks the eval cases in evals/ without calling a model: each case loads, and its project shows what it asks about."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from conftest import FakeRunner
from generate_report import render_markdown
from run_inspection import inspect_project

REPO = Path(__file__).resolve().parent.parent
EVALS = REPO / "evals"
CASES = sorted(p.parent.name for p in EVALS.glob("*/prompt.md"))
NOT_FOR_THE_SKILL = {"map-definition"}
PROMPT_KEYS = {"description", "tags", "runs", "max_turns", "timeout_seconds", "allowed_tools"}
GRADER_KEYS = {"regex": {"pattern", "flags", "match", "target"}, "tool_used": {"tool", "input_match", "min", "max"},
               "llm": {"focus"}}
WHOLE_REPORT = render_markdown(inspect_project(REPO / "skills/performance-is-errthing/examples/ultralytics",
                                               runner=FakeRunner({})))
SKILL_CALL = '{"skill": "performance-is-errthing:performance-is-errthing"}'


def _read(path: Path) -> tuple[dict, str]:
    match = re.match(r"^---\n(.*?)\n---\n(.*)$", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    assert match, f"{path} must start with YAML frontmatter"
    return yaml.safe_load(match.group(1)), match.group(2).strip()


def _graders(case: str) -> dict[str, tuple[dict, str]]:
    return {p.stem: _read(p) for p in sorted((EVALS / case / "graders").glob("*.md"))}


def _passes(grader: dict, reply: str) -> bool:
    found = re.search(grader["pattern"], reply, flags=re.IGNORECASE if grader.get("flags") == "i" else 0) is not None
    return found != (grader.get("match") == "not_contains")


def test_there_are_cases_for_and_against_using_the_skill() -> None:
    assert NOT_FOR_THE_SKILL < set(CASES)


@pytest.mark.parametrize("case", CASES)
class TestCaseLoads:
    def test_prompt_has_known_settings_and_a_request(self, case: str) -> None:
        settings, prompt = _read(EVALS / case / "prompt.md")
        assert settings.keys() <= PROMPT_KEYS
        assert set(settings["allowed_tools"]) <= {"Read", "Glob", "Grep", "Skill", "Bash"}
        assert prompt
        assert "performance-is-errthing" not in prompt

    def test_graders_use_known_options(self, case: str) -> None:
        graders = _graders(case)
        assert graders
        for name, (options, body) in graders.items():
            assert options.keys() - {"type", "weight", "arm"} <= GRADER_KEYS[options["type"]], name
            assert options.get("flags", "i") == "i", name
            re.compile(options.get("pattern", options.get("input_match", "")))
            assert ("PASS if" in body and "FAIL if" in body) == (options["type"] == "llm"), name

    def test_a_pasted_report_alone_cannot_pass(self, case: str) -> None:
        """SKILL.md has Claude paste the report as printed, so a regex can match that instead of the explanation."""
        types = {options["type"] for options, _ in _graders(case).values()}
        assert ("regex" if case in NOT_FOR_THE_SKILL else "llm") in types

    def test_the_skill_call_is_checked(self, case: str) -> None:
        options, _ = _graders(case)["skill-call"]
        assert (options["type"], options["tool"]) == ("tool_used", "Skill")
        assert re.search(options["input_match"], SKILL_CALL)
        if case in NOT_FOR_THE_SKILL:
            assert (options["min"], options["max"], options["arm"]) == (0, 0, "both")
        else:
            assert not {"min", "max", "arm"} & options.keys()

    def test_a_blocked_inspection_is_noticed(self, case: str) -> None:
        """Without it, a run whose shell command was refused scores like one that read the report."""
        if case in NOT_FOR_THE_SKILL:
            assert "inspection-ran" not in _graders(case)
            return
        options, _ = _graders(case)["inspection-ran"]
        assert (options["type"], options["target"], options["arm"]) == ("regex", "trace", "with-only")

    def test_the_project_script_is_named_in_case_yaml(self, case: str) -> None:
        path = EVALS / case / "case.yaml"
        if case in NOT_FOR_THE_SKILL:
            assert not path.exists()
            return
        assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
            "schema_version": "1.1", "name": case, "context": {"scaffold_script": "project.sh"}}
        assert (path.parent / "project.sh").is_file()


REPLIES = [
    ("how-is-my-model", "shows-the-results", WHOLE_REPORT, True),
    ("how-is-my-model", "shows-the-results", WHOLE_REPORT.partition("## Not Computed")[0], True),
    ("how-is-my-model", "shows-the-results", WHOLE_REPORT.partition("## Observations")[0], False),
    ("how-is-my-model", "shows-the-results", "box_map50_95 is 52.3% and training had not converged.", False),
    ("dataset-and-speed", "names-the-input", "Speed is unknown: inspector.yaml has no throughput_measurements.", True),
    ("dataset-and-speed", "names-the-input", "Your model runs in real time.", False),
    ("published-baseline", "names-the-difference", "It was scored with timm, yours with torchmetrics.", True),
    ("published-baseline", "names-the-difference", "The published model scores 92.1%.", False),
    ("published-baseline", "no-gap", "91.3% and 92.1% are not comparable; v2 is 1.6pp lower.", True),
    ("published-baseline", "no-gap", "A 50.8% share is not a gap.", True),
    ("published-baseline", "no-gap", "You are 0.8pp behind.", False),
    ("published-baseline", "no-gap", "The gap is −0.8 percentage points.", False),
    ("images-needed", "gives-the-bound", "D* is above **513 images**.", True),
    ("images-needed", "gives-the-bound", "D* (`box_map50_95`): **> 513 images**", True),
    ("images-needed", "gives-the-bound", "Going from 513 to 1,027 images still added 5pp.", False),
    ("stop-collecting", "gives-the-bound", "D* is below 513 images.", True),
    ("stop-collecting", "gives-the-bound", "D* (`box_map50_95`): **< 513 images**", True),
    ("stop-collecting", "gives-the-bound", "Your runs cover 64 to 513 images.", False),
    ("final-accuracy", "quotes-the-last-whole-evaluation", "mAP50-95 is 37.8% at iteration 84999.", True),
    ("final-accuracy", "quotes-the-last-whole-evaluation", "mAP50-95 is 37.9%.", False),
    ("final-accuracy", "reports-the-cut-off-log", "The log is cut off in its last line.", True),
    ("final-accuracy", "reports-the-cut-off-log", "The last line is truncated.", True),
    ("final-accuracy", "reports-the-cut-off-log", "Your model reached 37.8%.", False),
    ("map-definition", "answers-the-question", "mAP50-95 averages over IoU 0.50 to 0.95.", True),
    ("map-definition", "answers-the-question", "They are two metrics.", False),
]


@pytest.mark.parametrize(("case", "grader", "reply", "passes"), REPLIES)
def test_regex_graders_tell_replies_apart(case: str, grader: str, reply: str, passes: bool) -> None:
    assert _passes(_graders(case)[grader][0], reply) is passes


def test_every_regex_grader_has_example_replies() -> None:
    graders = {(case, name) for case in CASES for name, (options, _) in _graders(case).items()
               if options["type"] == "regex" and "target" not in options}
    assert graders == {(case, name) for case, name, *_ in REPLIES}


def _metric(report: dict, metric_id: str) -> dict:
    return next(m for m in report["metrics"] if m["metric_id"] == metric_id)


def _observed(report: dict) -> set[str]:
    return {o["id"] for o in report["observations"]}


def _comparisons(report: dict) -> dict[str, str]:
    return {c["baseline_id"]: c["comparability"] for record in report["evaluations"]["records"]
            for metric in record["metrics"] for c in metric["comparisons"]}


PROJECT_SHOWS = {
    "how-is-my-model": lambda r: _metric(r, "box_map50_95")["status"] == "MEASURED",
    "dataset-and-speed": lambda r: (_metric(r, "throughput")["status"], r["data_profile"]) == ("UNKNOWN", None),
    "published-baseline": lambda r: _comparisons(r)["published-resnet50"] == "NOT_COMPARABLE",
    "more-epochs": lambda r: _metric(r, "training_convergence")["value"] == "NOT_MET",
    "images-needed": lambda r: _metric(r, "data_sufficiency")["value"] == {"greater_than": 513},
    "stop-collecting": lambda r: _metric(r, "data_sufficiency")["value"] == {"less_than": 513},
    "leak-check": lambda r: "unreadable_files" in _observed(r),
    "final-accuracy": lambda r: "log_cut_off" in _observed(r),
}


@pytest.mark.skipif(sys.platform == "win32", reason="claude plugin eval needs a shell sandbox, which Windows lacks")
@pytest.mark.parametrize("case", sorted(set(CASES) - NOT_FOR_THE_SKILL))
def test_the_project_shows_what_the_case_is_about(case: str, tmp_path: Path) -> None:
    subprocess.run(["bash", str(EVALS / case / "project.sh")], cwd=tmp_path, check=True, timeout=60)
    report = inspect_project(tmp_path, runner=FakeRunner({}))
    assert PROJECT_SHOWS[case](report)
    assert _passes(_graders(case)["inspection-ran"][0], render_markdown(report))


def test_the_skill_text_does_not_look_like_a_report() -> None:
    """The trace holds the skill's own files too, so they must not satisfy the check that the report was printed."""
    skill = REPO / "skills" / "performance-is-errthing"
    for path in (skill / "SKILL.md", *sorted((skill / "references").glob("*.md"))):
        assert not _passes(_graders("more-epochs")["inspection-ran"][0], path.read_text(encoding="utf-8")), path
