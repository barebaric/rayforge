#!/usr/bin/env python3
"""Check that a pull request description follows the PR template.

Pull requests that leave template sections empty or the checklist
unticked get a warning comment listing what is missing and an
invalid-template label. Editing the description into compliance
removes the label and resolves the warning. Drafts, bots, and users
with write access to the repository are exempt. Only pull requests
opened after the check was introduced are subject to it.
"""

import argparse
import json
import os
import re
import subprocess

WARNING_MARKER = "<!-- pr-template-check-bot:warning -->"
RESOLVED_MARKER = "<!-- pr-template-check-bot:resolved -->"
PAUSED_MARKER = "<!-- pr-template-check-bot:paused -->"
LABEL = "invalid-template"
MIN_ANSWER_CHARS = 20
ENFORCED_SINCE = "2026-10-15T11:12:21Z"

BOT_LOGINS = ("dependabot[bot]", "github-actions[bot]")

HEADING_RE = re.compile(r"^\s*\*\*(.+?)\*\*\s*$", re.MULTILINE)

SECTION_HEADINGS = (
    "What does this PR change?",
    "Why did you choose this specific architectural approach?",
    "How did you manually test this locally?",
    "Checklist",
)

SECTION_PLACEHOLDERS = {
    "What does this PR change?": (
        (
            "A clear and concise description of the change and the "
            "problem it solves."
        ),
    ),
    "Why did you choose this specific architectural approach?": (
        (
            "Explain your reasoning in terms of Rayforge's existing "
            "architecture. Which alternatives did you consider, and why "
            "did you reject them?"
        ),
    ),
    "How did you manually test this locally?": (
        (
            "Describe the exact steps you performed to verify the change, "
            "so a maintainer can reproduce them:"
        ),
        "1. 2. 3.",
    ),
}

CHECKBOX_STATEMENTS = (
    "I am not an AI. I have manually read the code and understand it.",
    (
        "I take full responsibility for the quality and architectural "
        "fit of this code."
    ),
    "I agree to publish this code under the MIT license.",
)


def gh_api(*args, data=None):
    proc = subprocess.run(
        ["gh", "api", *args],
        input=data,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh api {args}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def gh_run(*args, stdin=None):
    proc = subprocess.run(
        ["gh", *args], input=stdin, capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh {args}: {proc.stderr.strip()}")
    return proc.stdout


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def split_sections(body):
    matches = list(HEADING_RE.finditer(body))
    sections = {}
    for index, match in enumerate(matches):
        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(body)
        heading = normalize(match.group(1))
        sections[heading] = normalize(body[match.end() : end])
    return sections


def answer_text(text, heading):
    for placeholder in SECTION_PLACEHOLDERS.get(heading, ()):
        text = text.replace(normalize(placeholder), "")
    return text.strip()


def check_checklist(text):
    problems = []
    for statement in CHECKBOX_STATEMENTS:
        pattern = re.compile(
            r"[-*+] \[([x ])\] " + re.escape(statement), re.IGNORECASE
        )
        match = pattern.search(text)
        if not match:
            problems.append(f'checklist item "{statement}" is missing')
        elif match.group(1).lower() != "x":
            problems.append(f'checklist item "{statement}" is not ticked')
    return problems


def find_problems(body):
    sections = split_sections(body)
    problems = []
    for heading in SECTION_HEADINGS:
        if heading not in sections:
            problems.append(f'section "**{heading}**" is missing')
            continue
        if heading == "Checklist":
            problems.extend(check_checklist(sections[heading]))
            continue
        answer = answer_text(sections[heading], heading)
        if len(answer) < MIN_ANSWER_CHARS:
            problems.append(f'section "**{heading}**" is not filled out')
    return problems


def template_url(repo):
    return (
        f"https://github.com/{repo}/blob/main/.github/PULL_REQUEST_TEMPLATE.md"
    )


def contributing_url(repo):
    return f"https://github.com/{repo}/blob/main/CONTRIBUTING.md"


def problem_list(problems):
    return "\n".join(f"- {problem}" for problem in problems)


def warning_comment(repo, problems):
    return (
        f"{WARNING_MARKER}\n\n"
        "This pull request's description does not follow the "
        f"[pull request template]({template_url(repo)}). Problems found:"
        f"\n\n{problem_list(problems)}\n\n"
        "Please edit the description to answer every section and to tick "
        "every checkbox. The `invalid-template` label is removed "
        "automatically once the description complies. See "
        f"[CONTRIBUTING.md]({contributing_url(repo)})."
    )


def resolved_comment(repo):
    return (
        f"{RESOLVED_MARKER}\n\n"
        "The description now follows the "
        f"[pull request template]({template_url(repo)}), so the "
        "`invalid-template` label was removed. Thank you!"
    )


def paused_comment():
    return (
        f"{PAUSED_MARKER}\n\n"
        "The pull request template check does not apply to this pull "
        "request, so the earlier warning no longer applies. If the check "
        "applies again, a new warning is posted."
    )


def fetch_comments(repo, number):
    pages = gh_api(
        "--paginate",
        "--slurp",
        f"repos/{repo}/issues/{number}/comments",
    )
    return [comment for page in pages for comment in page]


def find_comment(comments, marker):
    for comment in comments:
        if (comment.get("body") or "").startswith(marker):
            return comment
    return None


def update_comment(repo, comment_id, body):
    gh_api(
        "--method",
        "PATCH",
        f"repos/{repo}/issues/comments/{comment_id}",
        "--input",
        "-",
        data=json.dumps({"body": body}),
    )


def has_write_access(repo, login):
    response = gh_api(f"repos/{repo}/collaborators/{login}/permission")
    return response.get("permission") in ("admin", "write")


def has_label(pr, name):
    return any(label.get("name") == name for label in pr.get("labels", []))


def is_enforced(pr):
    return pr.get("created_at", "") >= ENFORCED_SINCE


def is_exempt(repo, pr):
    if pr.get("draft"):
        return True
    login = pr.get("user", {}).get("login", "")
    if not login:
        return True
    return login in BOT_LOGINS or has_write_access(repo, login)


def ensure_label(repo, number):
    gh_run(
        "label",
        "create",
        LABEL,
        "--repo",
        repo,
        "--force",
        "--color",
        "E99695",
        "--description",
        "Does not follow the pull request template",
    )
    gh_run("pr", "edit", str(number), "--repo", repo, "--add-label", LABEL)


def suspend(repo, number, pr):
    if not has_label(pr, LABEL):
        return
    warning = find_comment(fetch_comments(repo, number), WARNING_MARKER)
    gh_run("pr", "edit", str(number), "--repo", repo, "--remove-label", LABEL)
    if warning:
        update_comment(repo, warning["id"], paused_comment())


def warn(repo, number, problems):
    gh_api(
        "--method",
        "POST",
        f"repos/{repo}/issues/{number}/comments",
        "--input",
        "-",
        data=json.dumps({"body": warning_comment(repo, problems)}),
    )
    ensure_label(repo, number)


def update_warning(repo, warning, problems):
    body = warning_comment(repo, problems)
    if normalize(warning.get("body")) != normalize(body):
        update_comment(repo, warning["id"], body)


def resolve(repo, number, pr):
    if not has_label(pr, LABEL):
        return
    warning = find_comment(fetch_comments(repo, number), WARNING_MARKER)
    gh_run("pr", "edit", str(number), "--repo", repo, "--remove-label", LABEL)
    if warning:
        update_comment(repo, warning["id"], resolved_comment(repo))


def process_pull_request(repo, number):
    pr = gh_api(f"repos/{repo}/pulls/{number}")
    if is_exempt(repo, pr):
        suspend(repo, number, pr)
        return

    problems = find_problems(pr.get("body") or "")
    if not problems:
        resolve(repo, number, pr)
        return
    if pr.get("state") != "open" or not is_enforced(pr):
        return

    warning = find_comment(fetch_comments(repo, number), WARNING_MARKER)
    if warning is None:
        warn(repo, number, problems)
        return
    if not has_label(pr, LABEL):
        ensure_label(repo, number)
    update_warning(repo, warning, problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pr-number", type=int, required=True)
    args = parser.parse_args()

    process_pull_request(os.environ["GITHUB_REPOSITORY"], args.pr_number)


if __name__ == "__main__":
    main()
