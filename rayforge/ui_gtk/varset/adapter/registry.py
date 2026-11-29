import logging
from gettext import gettext as _

from gi.repository import Adw

from ....core.varset import Var

# Trigger @register_adapter decorators. Every adapter module must be
# imported here so that its class registers itself in _ADAPTER_REGISTRY.
from .angle import AngleRowAdapter
from .appkey import AppKeyAdapter
from .base import _ADAPTER_REGISTRY, RowAdapter, escape_title
from .bluetooth import BluetoothAddressAdapter
from .code import CodeAreaAdapter
from .combo import BaudRateAdapter, ComboAdapter, SerialPortAdapter
from .entry import EntryAdapter, HostnameAdapter
from .flags import FlagsAdapter
from .length import LengthRowAdapter
from .oauth import OAuthFlowAdapter
from .remote_device import RemoteDeviceAdapter
from .slider import SliderFloatAdapter, SliderIntAdapter
from .speed import SpeedRowAdapter
from .spin_row import SpinRowAdapter
from .switch import SwitchAdapter
from .textarea import TextAreaAdapter

_ALL_ADAPTERS = (
    AngleRowAdapter,
    AppKeyAdapter,
    BaudRateAdapter,
    BluetoothAddressAdapter,
    CodeAreaAdapter,
    ComboAdapter,
    SerialPortAdapter,
    HostnameAdapter,
    FlagsAdapter,
    LengthRowAdapter,
    OAuthFlowAdapter,
    RemoteDeviceAdapter,
    SliderFloatAdapter,
    SliderIntAdapter,
    SpeedRowAdapter,
    TextAreaAdapter,
)

logger = logging.getLogger(__name__)

_FALLBACK_MAP: dict[type, type[RowAdapter]] = {
    int: SpinRowAdapter,
    float: SpinRowAdapter,
    bool: SwitchAdapter,
    str: EntryAdapter,
}


def create_row_for_var(
    var: Var, target_property: str = "value"
) -> tuple[Adw.PreferencesRow, RowAdapter | None]:
    """
    Creates a PreferencesRow and RowAdapter for the given Var.

    Walks the Var's MRO to find the most specific registered adapter.
    Falls back to var.var_type if no adapter is registered for any
    class in the hierarchy.
    """
    adapter_cls: type[RowAdapter] | None = None

    for cls in type(var).__mro__:
        if cls in _ADAPTER_REGISTRY:
            adapter_cls = _ADAPTER_REGISTRY[cls]
            break

    if adapter_cls is None:
        adapter_cls = _FALLBACK_MAP.get(var.var_type)

    if adapter_cls is not None:
        return adapter_cls.create(var, target_property)

    logger.warning(
        "No UI widget defined for Var with key '%s' and type %s",
        var.key,
        type(var),
    )
    row = Adw.ActionRow(
        title=escape_title(var.label),
        subtitle=_("Unsupported type: {t}").format(t=type(var).__name__),
        sensitive=False,
    )
    return row, None
