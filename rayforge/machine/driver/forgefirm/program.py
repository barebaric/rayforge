"""Preparing a G-code program for ForgeFIRM's job runner (POST /job).

The runner checks a program whole before a line of it goes out: no `$`
line, no realtime character, nothing but printable ASCII, and no line
longer than JOBRUN_LINE_MAX once comments are stripped. It drops blank
and comment-only lines and counts the rest (its `lines`, `sent` and
`acked`). This module does the same stripping on our side, so `acked`
counts exactly the lines we sent, and keeps where each one came from so
progress maps back to Rayforge's operations.

Nothing here imports Rayforge, so it can be tested on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

LINE_MAX = 250  # forgectrl's JOBRUN_LINE_MAX
PROGRAM_MAX_BYTES = 16 * 1024 * 1024  # forgectrl's upload limit
REALTIME = set("?!~\x18") | {chr(c) for c in range(0x80, 0x100)}


class ProgramError(ValueError):
    """The program would be refused by the machine."""


@dataclass
class PreparedProgram:
    text: str  # what is uploaded: one kept line per line
    source_lines: list[
        int
    ]  # source_lines[i]: the encoded line kept line i came from

    @property
    def line_count(self) -> int:
        return len(self.source_lines)


def strip_comments(line: str) -> str:
    """The line with ( ) and ; comments removed, and trimmed."""
    out, depth = [], 0
    for ch in line:
        if depth:
            if ch == ")":
                depth -= 1
            continue
        if ch == "(":
            depth += 1
            continue
        if ch == ";":
            break
        out.append(ch)
    return "".join(out).strip()


def prepare(gcode: str) -> PreparedProgram:
    kept: list[str] = []
    source: list[int] = []
    size = 0
    for index, raw in enumerate(gcode.splitlines()):
        line = strip_comments(raw)
        if not line:
            continue
        where = f"line {index + 1}"
        if line.startswith("$"):
            raise ProgramError(
                f"{where}: '{line[:40]}' is a controller system command, "
                "which a "
                "ForgeFIRM job may not carry (check the G-code dialect's "
                "preamble and postscript)"
            )
        bad = next(
            (c for c in line if c in REALTIME or not (" " <= c <= "~")), None
        )
        if bad is not None:
            raise ProgramError(
                f"{where}: character {bad!r} is not allowed in a ForgeFIRM job"
            )
        if len(line) > LINE_MAX:
            raise ProgramError(
                f"{where}: {len(line)} characters, more than the machine's "
                f"{LINE_MAX}"
            )
        kept.append(line)
        source.append(index)
        size += len(line) + 1
        if size > PROGRAM_MAX_BYTES:
            raise ProgramError(
                "the program is larger than the machine's 16 MiB limit"
            )
    if not kept:
        raise ProgramError("the program has no G-code")
    return PreparedProgram("\n".join(kept) + "\n", source)
