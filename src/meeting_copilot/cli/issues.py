"""``mc issues``: post-call HITL agent for converting action items into GitHub Issues."""

from __future__ import annotations

import argparse
import sys

from meeting_copilot.config import Mode, Settings


def _ask_yes_no(prompt: str) -> bool:
    try:
        reply = input(prompt)
    except EOFError:
        return False
    return reply.strip().lower() in {"y", "yes"}


def _print_issue(issue: dict[str, object]) -> None:
    labels = issue["labels"]
    label_str = ", ".join(labels) if isinstance(labels, list) and labels else "-"
    repo = issue["repo"] or "(unset)"
    num = f" #{issue['issue_number']}" if issue.get("issue_number") else ""
    url = f" -> {issue['issue_url']}" if issue.get("issue_url") else ""
    print(
        f"#{issue['id']} [meeting {issue['meeting_id']}] [{issue['status']}]"
        f" {repo}{num}: {issue['title']} (labels: {label_str}){url}"
    )
    if issue.get("error_message"):
        print(f"    error: {issue['error_message']}")


def cmd_issues(settings: Settings, args: argparse.Namespace) -> int:
    if settings.mode is Mode.DEMO:
        print("GitHub Issues agent is disabled in demo mode (MC_MODE=demo).", file=sys.stderr)
        return 2

    from meeting_copilot.agents.github_issues import (
        ALLOWED_STATUSES,
        GitHubIssueError,
        IssueConflictError,
        confirm_and_create,
        generate_drafts,
        get_issue,
        list_issues,
        parse_labels,
        rollback_issue,
        update_draft,
    )
    from meeting_copilot.cli.common import open_conn
    from meeting_copilot.kb.store import NotFoundError

    conn = open_conn(settings)
    try:
        if args.action == "draft":
            issues, skipped = generate_drafts(conn, args.meeting_id, settings)
            if skipped:
                print(
                    f"Skipped {skipped} action item(s): their quotes are not in the transcript."
                    " A new summary will quote it as it is now.",
                    file=sys.stderr,
                )
            if not issues:
                print(f"No verified action items found for meeting #{args.meeting_id}.")
            for issue in issues:
                _print_issue(issue)
            return 0

        if args.action == "list":
            if args.status and args.status not in ALLOWED_STATUSES:
                print(
                    f"Error: invalid status {args.status!r}; "
                    f"choose from {', '.join(sorted(ALLOWED_STATUSES))}",
                    file=sys.stderr,
                )
                return 1
            issues = list_issues(conn, meeting_id=args.meeting, status=args.status)
            if not issues:
                print("No issue drafts found.")
            for issue in issues:
                _print_issue(issue)
            return 0

        if args.action == "edit":
            labels = parse_labels(args.labels) if args.labels is not None else None
            updated = update_draft(
                conn,
                args.issue_id,
                title=args.title,
                body=args.body,
                labels=labels,
                repo=args.repo,
            )
            _print_issue(updated)
            return 0

        if args.action == "confirm":
            issue = get_issue(conn, args.issue_id)
            if not args.yes:
                target_repo = issue["repo"] or settings.github_repo or "(unset)"
                print(f"Draft #{issue['id']} -> {target_repo}: {issue['title']}")
                if not _ask_yes_no("Create this GitHub issue? [y/N]: "):
                    print("Aborted.", file=sys.stderr)
                    return 1
            result = confirm_and_create(conn, args.issue_id, settings, confirm=True)
            _print_issue(result["issue"])
            if result["already_created"]:
                print("Already created (idempotent).")
            return 0

        if args.action == "rollback":
            issue = get_issue(conn, args.issue_id)
            if not args.yes:
                num = issue.get("issue_number") or "?"
                print(f"Issue #{issue['id']} ({issue['repo']} #{num}): {issue['title']}")
                if not _ask_yes_no("Close this GitHub issue as not planned? [y/N]: "):
                    print("Aborted.", file=sys.stderr)
                    return 1
            result = rollback_issue(conn, args.issue_id, settings, confirm=True, reason=args.reason)
            _print_issue(result["issue"])
            if result["already_rolled_back"]:
                print("Already rolled back (idempotent).")
            return 0
    except (NotFoundError, IssueConflictError, GitHubIssueError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    raise AssertionError(args.action)  # pragma: no cover - argparse restricts the choices


def add_parsers(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("issues", help="manage GitHub Issue drafts for meeting action items")
    isub = p.add_subparsers(dest="action", required=True)

    d = isub.add_parser("draft", help="generate GitHub Issue drafts from a meeting summary")
    d.add_argument("meeting_id", type=int)

    ls = isub.add_parser("list", help="list GitHub Issue drafts")
    ls.add_argument("--meeting", type=int, default=None, help="filter by meeting id")
    ls.add_argument("--status", default=None, help="filter by status")

    ed = isub.add_parser("edit", help="edit a draft before confirmation")
    ed.add_argument("issue_id", type=int)
    ed.add_argument("--title", default=None)
    ed.add_argument("--body", default=None)
    ed.add_argument("--labels", default=None, help="comma-separated label list")
    ed.add_argument("--repo", default=None, help="target repository (owner/repo)")

    cf = isub.add_parser("confirm", help="confirm and create a GitHub Issue")
    cf.add_argument("issue_id", type=int)
    cf.add_argument("--yes", action="store_true", help="skip interactive confirmation prompt")

    rb = isub.add_parser("rollback", help="comment and close a created GitHub Issue")
    rb.add_argument("issue_id", type=int)
    rb.add_argument("--reason", default="", help="optional rollback reason")
    rb.add_argument("--yes", action="store_true", help="skip interactive confirmation prompt")

    p.set_defaults(func=cmd_issues)
