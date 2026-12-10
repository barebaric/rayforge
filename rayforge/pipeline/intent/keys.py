"""Node-key formats, builders, and parsers for the intent pipeline.

A key is a kind followed by its ids, joined by a separator that cannot
appear in a uid. The separator is a NUL byte rather than a readable
colon: uids are opaque strings, and a uid containing the separator
would produce a key that fails to parse, silently discarding the node.
NUL cannot appear in a uid the app writes, so a parse failure now means
a genuinely malformed key.

Keys stay plain ``str`` so they work as raygeo node keys and as dict
keys directly.
"""

from __future__ import annotations

#: Joins the parts of a key. Chosen because no uid contains it.
SEP = "\x00"

JOB_KEY = "job"
JOB_ENCODE_KEY = "job:encode"
JOB_MACHINEXFORM_KEY = "job:machinexform"

_KIND_WORKPIECE = "workpiece"
_KIND_STEP = "step"
_KIND_COMMAND = "command"
_KIND_STOCK = "stock"


def workpiece_key(wp_uid: str, step_uid: str) -> str:
    return SEP.join((_KIND_WORKPIECE, wp_uid, step_uid))


def parse_workpiece_key(key: str) -> tuple[str, str] | None:
    """Parse a workpiece compute key into ``(wp_uid, step_uid)``.

    Returns ``None`` when the key is not a workpiece key, does not carry
    exactly two ids, or either id is empty.
    """
    parts = key.split(SEP)
    if len(parts) != 3 or parts[0] != _KIND_WORKPIECE:
        return None
    if not parts[1] or not parts[2]:
        return None
    return (parts[1], parts[2])


def step_key(step_uid: str, run_index: int = 0) -> str:
    """The aggregate node key of one run of a step.

    A workflow may run the same step once per target, so the key carries
    the run's position among that step's runs. The first run is index
    zero, which is the only run a step-by-step workflow has.
    """
    return SEP.join((_KIND_STEP, step_uid, str(run_index)))


def command_key(step_uid: str) -> str:
    """The compute node key of a geometry-less (workpiece-free) step."""
    return SEP.join((_KIND_COMMAND, step_uid))


def job_key() -> str:
    return JOB_KEY


def job_encode_key() -> str:
    return JOB_ENCODE_KEY


def job_machinexform_key() -> str:
    return JOB_MACHINEXFORM_KEY


def stock_key(stock_uid: str) -> str:
    return SEP.join((_KIND_STOCK, stock_uid))


def parse_stock_key(key: str) -> str | None:
    """Parse a stock fold key into its stock uid."""
    parts = key.split(SEP)
    if len(parts) != 2 or parts[0] != _KIND_STOCK or not parts[1]:
        return None
    return parts[1]


def parse_step_key(key: str) -> str | None:
    """Parse a step aggregate key into its step uid.

    The run index is not part of the answer: every run of a step belongs
    to the same step. Two-part keys are accepted as the form written
    before a step could run more than once.
    """
    parts = key.split(SEP)
    if len(parts) not in (2, 3) or parts[0] != _KIND_STEP or not parts[1]:
        return None
    if len(parts) == 3 and not parts[2].isdigit():
        return None
    return parts[1]


def parse_command_key(key: str) -> str | None:
    """Parse a geometry-less compute key into its step uid."""
    parts = key.split(SEP)
    if len(parts) != 2 or parts[0] != _KIND_COMMAND or not parts[1]:
        return None
    return parts[1]


def key_kind(key: str) -> str:
    """The kind a node key starts with, for prefix dispatch.

    Returns the whole key when it carries no separator, which is how the
    exact (non-prefixed) keys such as ``job`` are matched.
    """
    return key.split(SEP, 1)[0]
