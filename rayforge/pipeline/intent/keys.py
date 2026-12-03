"""Node-key formats, builders, and parsers for the intent pipeline."""

from __future__ import annotations

WORKPIECE_KEY_FMT = "workpiece:{wp_uid}:{step_uid}"
STEP_KEY_FMT = "step:{step_uid}"
COMMAND_KEY_FMT = "command:{step_uid}"
JOB_KEY = "job"
JOB_ENCODE_KEY = "job:encode"
JOB_MACHINEXFORM_KEY = "job:machinexform"
STOCK_KEY_FMT = "stock:{stock_uid}"


def workpiece_key(wp_uid: str, step_uid: str) -> str:
    return WORKPIECE_KEY_FMT.format(wp_uid=wp_uid, step_uid=step_uid)


def parse_workpiece_key(key: str) -> tuple[str, str] | None:
    """Parse a ``workpiece:{wp_uid}:{step_uid}`` key.

    Returns ``(wp_uid, step_uid)`` or ``None`` if the key does not
    match the expected format.
    """
    if not key.startswith("workpiece:"):
        return None
    rest = key[len("workpiece:") :]
    idx = rest.find(":")
    if idx == -1 or rest.find(":", idx + 1) != -1:
        return None
    return (rest[:idx], rest[idx + 1 :])


def step_key(step_uid: str, index: int | None = None) -> str:
    """The aggregate node key of a step.

    A step that the execution plan visits several times gets one
    aggregate per visit, distinguished by *index*.
    """
    if index is None:
        return STEP_KEY_FMT.format(step_uid=step_uid)
    return f"{STEP_KEY_FMT.format(step_uid=step_uid)}:{index}"


def command_key(step_uid: str) -> str:
    """The compute node key of a geometry-less (workpiece-free) step."""
    return COMMAND_KEY_FMT.format(step_uid=step_uid)


def job_key() -> str:
    return JOB_KEY


def job_encode_key() -> str:
    return JOB_ENCODE_KEY


def job_machinexform_key() -> str:
    return JOB_MACHINEXFORM_KEY


def stock_key(stock_uid: str) -> str:
    return STOCK_KEY_FMT.format(stock_uid=stock_uid)


def parse_stock_key(key: str) -> str | None:
    """Parse a ``stock:{stock_uid}`` key.

    Returns the stock uid, or ``None`` if *key* does not match the
    expected format.
    """
    if not key.startswith("stock:"):
        return None
    rest = key[len("stock:") :]
    if not rest or ":" in rest:
        return None
    return rest


def parse_step_key(key: str) -> str | None:
    """Parse a ``step:{step_uid}`` or ``step:{step_uid}:{index}`` key.

    Returns the step uid regardless of the occurrence index.
    """
    if not key.startswith("step:"):
        return None
    rest = key[len("step:") :]
    if not rest:
        return None
    step_uid, _, index = rest.partition(":")
    if index and not index.isdigit():
        return None
    return step_uid


def parse_command_key(key: str) -> str | None:
    """Parse a ``command:{step_uid}`` key."""
    if not key.startswith("command:"):
        return None
    rest = key[len("command:") :]
    if not rest or ":" in rest:
        return None
    return rest
