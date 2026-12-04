"""The row for one stock item."""

from gettext import gettext as _

from ...core.stock import StockItem
from .node import NodeRow
from .specs import NodeSpec

_STOCK_ICON = "stock-symbolic"


class StockNode(NodeRow):
    """The row for one stock item placed in the document."""

    SPEC_KIND = "stock"
    has_twisty = False
    multi_selectable = True

    @property
    def stock(self):
        return self.item

    @classmethod
    def build_spec(cls, stock: StockItem, depth: int, context) -> NodeSpec:
        return cls.make_spec(
            uid=stock.uid,
            depth=depth,
            label=stock.name,
            icon=_STOCK_ICON,
            detail=_thickness_detail(stock),
            eye=True,
            on=stock.visible,
            disabled=not stock.enabled,
            multi_selectable=True,
            selected=stock.uid in context.selected,
        )

    def menu_items(self) -> list:
        host = self._callbacks
        stock = self.stock
        return [
            (
                _("Stock Settings…"),
                lambda: host.stock_settings_requested.send(host, stock=stock),
            ),
            (
                _("Disable Stock") if stock.enabled else _("Enable Stock"),
                lambda: host.stock_enabled_toggled.send(
                    host, stock=stock, enabled=not stock.enabled
                ),
            ),
            (_("Rename"), self.start_rename),
        ]

    def on_activate(self, double: bool) -> None:
        self._callbacks.stock_settings_requested.send(
            self._callbacks, stock=self.stock
        )


def _thickness_detail(stock: StockItem) -> str:
    if stock.thickness is None:
        return ""
    return f"{stock.thickness:.1f} mm"
