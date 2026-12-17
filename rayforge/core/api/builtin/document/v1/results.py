"""Result values for the ``document`` v1 API."""

from dataclasses import dataclass

from ...models import WorkflowInfo


@dataclass(frozen=True)
class ItemInfo:
    """One part or group with its machine position and size."""

    uid: str
    name: str
    type: str
    x: float
    y: float
    width: float
    height: float
    angle: float
    visible: bool
    source_file: str | None = None
    children: tuple["ItemInfo", ...] = ()


@dataclass(frozen=True)
class MachineInfo:
    """The active machine and its work area."""

    name: str
    work_area_mm: tuple[float, float]
    x_axis_right: bool
    y_axis_down: bool


@dataclass(frozen=True)
class SetupInfo:
    """One setup in the document."""

    uid: str
    name: str
    active: bool
    rotary_enabled: bool
    stock_uids: tuple[str, ...]


@dataclass(frozen=True)
class StockInfo:
    """One stock item in the document."""

    uid: str
    name: str
    enabled: bool
    material_uid: str | None
    thickness: float | None


@dataclass(frozen=True)
class DocumentSnapshot:
    """The open document as a whole."""

    file: str
    saved: bool
    machine: MachineInfo | None
    setups: tuple[SetupInfo, ...]
    items: tuple[ItemInfo, ...]
    stock: tuple[StockInfo, ...]
    workflows: tuple[WorkflowInfo, ...]


@dataclass(frozen=True)
class DeletedItems:
    """The items that were deleted."""

    deleted: tuple[str, ...]
