"""Machine and driver configuration validation for intent building."""

from __future__ import annotations

import logging
from gettext import gettext as _
from typing import TYPE_CHECKING

from ...machine.driver import find_driver_cls, get_driver_cls
from ...machine.driver.dummy import NoDeviceDriver

if TYPE_CHECKING:
    from ...core.doc import Doc
    from ...machine.driver.driver import Driver
    from ...machine.models.machine import Machine

logger = logging.getLogger(__name__)


class PipelineConfigurationError(ValueError):
    """Job generation is impossible because of the machine or document
    configuration."""


class UnsupportedRotaryPanelOrientationError(PipelineConfigurationError):
    """Raised when rotary output is requested from a rotated panel.

    Raygeo's rotary stage maps the unrolled cylinder's Y coordinate
    before the world-to-machine transform. A rotated flat panel
    therefore cannot be composed with rotary mapping without changing
    which coordinate is treated as the circumference.
    """


class UnavailableDriverError(PipelineConfigurationError):
    """Raised when the machine's configured driver is not installed.

    Machines refer to their driver by class name. When that driver is
    unavailable, for example in a project saved with an add-on that is
    no longer installed or in a build without a built-in driver, job
    generation must fail: substituting the dummy driver would silently
    encode G-code for a machine that cannot consume it.
    """


def resolve_driver_cls(machine: Machine) -> type[Driver]:
    """Return the class of the machine's configured driver.

    Raises :class:`UnavailableDriverError` when the machine names a
    driver that is not registered, instead of silently substituting
    :class:`NoDeviceDriver`, which would make the machine a G-code
    machine with the wrong dialect.
    """
    driver_name = machine.driver_name
    if not driver_name:
        return NoDeviceDriver
    driver_cls = find_driver_cls(driver_name)
    if driver_cls is None:
        raise UnavailableDriverError(
            _(
                "The driver '{driver}' configured for machine '{machine}' "
                "is not available. Select an available driver for this "
                "machine."
            ).format(driver=driver_name, machine=machine.name)
        )
    return driver_cls


def validate_panel_configuration(machine: Machine, doc: Doc) -> None:
    """Reject combinations whose coordinate semantics are ambiguous."""
    if machine.panel.supports_rotary:
        return
    if not any(setup.rotary_enabled for setup in doc.setups):
        return
    raise UnsupportedRotaryPanelOrientationError(
        "Rotary setups require the Native panel orientation. "
        "Set Machine → Hardware → Panel Orientation to Native."
    )


def validate_machine_configuration(machine: Machine, doc: Doc) -> None:
    """Reject machine configurations that cannot produce a job."""
    resolve_driver_cls(machine)
    validate_panel_configuration(machine, doc)


def _driver_uses_gcode(machine: Machine) -> bool:
    """Return True if the machine's driver consumes G-code.

    Mirrors the driver resolution of the Python encoder callable:
    an unset or unresolvable driver name falls back to
    :class:`NoDeviceDriver`, which is a G-code driver.
    """
    if not machine.driver_name:
        return NoDeviceDriver.uses_gcode
    try:
        driver_cls = get_driver_cls(machine.driver_name)
    except (ValueError, ImportError):
        return NoDeviceDriver.uses_gcode
    return driver_cls.uses_gcode
