from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from raygeo.geo.types import Rect
from raygeo.ops import Ops

from ..models.zone import Zone
from .result import CheckMode, SanityReport

if TYPE_CHECKING:
    from ..models.machine import Machine

from .checks.extent_2d import ExtentCheck2D
from .checks.nogo_zones_2d import NoGoZoneCheck2D
from .checks.workarea_2d import WorkareaCheck2D


@dataclass
class SanityContext:
    """
    Inputs shared by the sanity checks.

    ``ops`` and ``work_area`` are both expressed in WORLD space.
    """

    ops: Ops
    machine: Machine
    work_area: Rect
    axis_extents: tuple[float, float]
    enabled_zones: dict[str, Zone]


class SanityChecker:
    FAST_CHECKS: ClassVar[list[type]] = [
        WorkareaCheck2D,
        ExtentCheck2D,
        NoGoZoneCheck2D,
    ]
    COMPLETE_CHECKS: ClassVar[list[type]] = [
        WorkareaCheck2D,
        ExtentCheck2D,
        NoGoZoneCheck2D,
    ]

    def __init__(self, machine: Machine):
        self._machine = machine

    def check(
        self, ops: Ops, mode: CheckMode = CheckMode.FAST
    ) -> SanityReport:
        ctx = self._build_context(ops)
        classes = (
            self.FAST_CHECKS
            if mode == CheckMode.FAST
            else self.COMPLETE_CHECKS
        )
        report = SanityReport(mode=mode)
        for cls in classes:
            report.issues.extend(cls().run(ctx))
        return report

    def _build_context(self, ops: Ops) -> SanityContext:
        # Ops are in WORLD space (the job artifact holds document-space
        # operations), so the bounds must be the world-space work area
        # rather than the machine-space rectangle from Machine.work_area.
        space = self._machine.get_coordinate_space()
        return SanityContext(
            ops=ops,
            machine=self._machine,
            work_area=space.get_workarea_world_rect(),
            axis_extents=self._machine.axis_extents,
            enabled_zones={
                k: v for k, v in self._machine.nogo_zones.items() if v.enabled
            },
        )
