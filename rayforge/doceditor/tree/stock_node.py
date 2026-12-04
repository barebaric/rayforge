"""The row for one stock item."""

from gettext import gettext as _

from .node import NodeRow


class StockNode(NodeRow):
    """The row for one stock item placed in the document."""

    has_twisty = False

    def menu_items(self):
        host = self._host
        stock = host.find_stock(self.spec.uid)
        if stock is None:
            return []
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
        stock = self._host.find_stock(self.spec.uid)
        if stock is not None:
            self._host.stock_settings_requested.send(self._host, stock=stock)
