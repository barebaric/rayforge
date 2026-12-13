import importlib.util
from datetime import UTC, datetime
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_pr_template.py"
TEMPLATE = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"

spec = importlib.util.spec_from_file_location("check_pr_template", SCRIPT)
assert spec is not None and spec.loader is not None
check_pr_template = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_pr_template)

find_problems = check_pr_template.find_problems

WARNING_MARKER = check_pr_template.WARNING_MARKER
LABEL = check_pr_template.LABEL

COMPLIANT_BODY = """\
**PRs that do not fill out this template are rejected without review.**

**What does this PR change?**

Minor addition to docs to troubleshoot snap permissions with Wayland when
starting rayforge fails on Ubuntu 26.04 under Wayland display server.

https://github.com/rayforge-org/rayforge/issues/978

**Why did you choose this specific architectural approach?**

Documentation change only

**How did you manually test this locally?**

Documented the exact command line I used to fix the problem.

**Checklist**

- [X] I am not an AI. I have manually read the code and understand it.
- [X] I take full responsibility for the quality and architectural fit of
      this code.
- [X] I agree to publish this code under the MIT license.
"""


def test_short_but_substantive_answer_is_accepted():
    assert find_problems(COMPLIANT_BODY) == []


def test_blank_template_is_reported():
    problems = find_problems(TEMPLATE.read_text())
    assert len(problems) == 6
    assert any("What does this PR change?" in p for p in problems)
    assert any("architectural approach" in p for p in problems)
    assert any("manually test" in p for p in problems)


def test_missing_section_is_reported():
    body = COMPLIANT_BODY.replace(
        "**How did you manually test this locally?**\n\n"
        "Documented the exact command line I used to fix the problem.\n\n",
        "",
    )
    problems = find_problems(body)
    assert problems == [
        'section "**How did you manually test this locally?**" is missing'
    ]


def test_one_word_answer_is_reported():
    body = COMPLIANT_BODY.replace("Documentation change only", "n/a")
    problems = find_problems(body)
    expected = (
        'section "**Why did you choose this specific architectural '
        'approach?**" is not filled out'
    )
    assert problems == [expected]


def test_unticked_checkbox_is_reported():
    body = COMPLIANT_BODY.replace(
        "- [X] I agree to publish this code under the MIT license.",
        "- [ ] I agree to publish this code under the MIT license.",
    )
    problems = find_problems(body)
    expected = (
        'checklist item "I agree to publish this code under the MIT '
        'license." is not ticked'
    )
    assert problems == [expected]


class FakeGitHub:
    def __init__(self, pr, comments=()):
        self.pr = pr
        self.comments = list(comments)
        self.calls = []

    def api(self, *args, data=None):
        self.calls.append(("api", args, data))
        if "pulls/" in str(args):
            return self.pr
        return {}

    def run(self, *args, stdin=None):
        self.calls.append(("run", args, stdin))

    def ran(self, *args):
        return any(
            kind == "run" and all(arg in call_args for arg in args)
            for kind, call_args, _ in self.calls
        )


BAD_BODY = "**What does this PR change?**\n\nx\n"


def make_pr(body=BAD_BODY, state="open", labels=(), draft=False):
    return {
        "state": state,
        "draft": draft,
        "body": body,
        "labels": [{"name": name} for name in labels],
        "user": {"login": "contributor"},
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def make_warning():
    return {
        "id": 7,
        "created_at": "2026-12-13T15:46:52Z",
        "body": f"{WARNING_MARKER}\n\nold",
    }


@pytest.fixture
def github(monkeypatch):
    def install(pr, comments=()):
        fake = FakeGitHub(pr, comments)
        monkeypatch.setattr(check_pr_template, "gh_api", fake.api)
        monkeypatch.setattr(check_pr_template, "gh_run", fake.run)
        monkeypatch.setattr(
            check_pr_template,
            "fetch_comments",
            lambda repo, number: fake.comments,
        )
        monkeypatch.setattr(
            check_pr_template, "has_write_access", lambda repo, login: False
        )
        return fake

    return install


def test_new_violation_is_warned(github):
    fake = github(make_pr())
    check_pr_template.process_pull_request("o/r", 1)
    assert any(
        kind == "api" and "POST" in args for kind, args, _ in fake.calls
    )
    assert fake.ran("--add-label")


def test_existing_warning_is_updated(github):
    fake = github(make_pr(labels=(LABEL,)), [make_warning()])
    check_pr_template.process_pull_request("o/r", 1)
    assert any(
        kind == "api" and "PATCH" in args for kind, args, _ in fake.calls
    )
    assert not any(
        kind == "api" and "POST" in args for kind, args, _ in fake.calls
    )


def test_compliant_open_pr_removes_label(github):
    fake = github(
        make_pr(body=COMPLIANT_BODY, labels=(LABEL,)), [make_warning()]
    )
    check_pr_template.process_pull_request("o/r", 1)
    assert fake.ran("--remove-label")
    assert not fake.ran("reopen")


def test_closed_violation_is_left_alone(github):
    fake = github(make_pr(state="closed"))
    check_pr_template.process_pull_request("o/r", 1)
    assert not any(
        kind == "api" and "POST" in args for kind, args, _ in fake.calls
    )
    assert not fake.ran("--add-label")


def test_draft_is_suspended(github):
    fake = github(make_pr(draft=True, labels=(LABEL,)), [make_warning()])
    check_pr_template.process_pull_request("o/r", 1)
    assert fake.ran("--remove-label")
    assert any(
        kind == "api" and "PATCH" in args for kind, args, _ in fake.calls
    )


def test_compliant_closed_pr_is_not_reopened(github):
    fake = github(
        make_pr(body=COMPLIANT_BODY, state="closed", labels=(LABEL,))
    )
    check_pr_template.process_pull_request("o/r", 1)
    assert fake.ran("--remove-label")
    assert not fake.ran("reopen")
