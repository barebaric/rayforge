import pytest

from rayforge.machine.driver.driver import DriverPrecheckError
from rayforge.machine.driver.forgefirm import ForgeFirmDriver
from rayforge.machine.driver.forgefirm.program import (
    LINE_MAX,
    ProgramError,
    prepare,
    strip_comments,
)


def test_strip_comments():
    assert strip_comments("G1 X1 (move) Y2 ; tail") == "G1 X1  Y2"
    assert strip_comments("  ; only a comment") == ""
    assert strip_comments("(a)(b)") == ""


def test_prepare_keeps_source_line_numbers():
    p = prepare("; header\nG21\n\n(setup)\nG0 X1\nM4 S0 ; laser mode\n")
    assert p.text == "G21\nG0 X1\nM4 S0\n"
    assert p.source_lines == [1, 4, 5]
    assert p.line_count == 3


@pytest.mark.parametrize(
    "bad, words",
    [
        ("$H", "system command"),
        ("G1 X1 ?", "not allowed"),
        ("G1 X1 é", "not allowed"),
        ("G1 X" + "1" * LINE_MAX, "characters"),
        ("; nothing\n", "no G-code"),
    ],
)
def test_prepare_refuses_what_the_machine_refuses(bad, words):
    with pytest.raises(ProgramError, match=words):
        prepare(bad)


def test_driver_precheck():
    ok = {
        "host": "forgefirm-f373.iot",
        "token": "fft_" + "0" * 32,
        "tls_fingerprint": "AB" * 32,
    }
    ForgeFirmDriver.precheck(**ok)
    for bad in (
        {"token": "abc"},
        {"tls_fingerprint": "zz"},
        {"host": "not a host!"},
    ):
        with pytest.raises(DriverPrecheckError):
            ForgeFirmDriver.precheck(**{**ok, **bad})
