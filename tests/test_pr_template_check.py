import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".github" / "scripts" / "check_pr_template.py"
TEMPLATE = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"

spec = importlib.util.spec_from_file_location("check_pr_template", SCRIPT)
assert spec is not None and spec.loader is not None
check_pr_template = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_pr_template)

find_problems = check_pr_template.find_problems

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
