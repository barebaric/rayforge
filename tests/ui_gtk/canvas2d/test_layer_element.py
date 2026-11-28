"""Tests for the canvas layer element's child ordering."""

from unittest.mock import MagicMock

import pytest

from rayforge.core.layer import Layer
from rayforge.core.stock import StockItem
from rayforge.core.workpiece import WorkPiece
from rayforge.ui_gtk.canvas2d.elements.layer import LayerElement
from rayforge.ui_gtk.canvas2d.elements.stock import StockElement
from rayforge.ui_gtk.canvas2d.elements.workpiece import WorkPieceElement


@pytest.mark.ui
def test_stock_sorts_below_parts(ui_context_initializer):
    layer = Layer("Layer")
    stock = StockItem(stock_asset_uid="asset", name="Stock")
    workpiece = WorkPiece("Part")
    layer.add_child(stock)
    layer.add_child(workpiece)
    element = LayerElement(layer)

    stock_element = MagicMock(spec=StockElement)
    stock_element.data = stock
    workpiece_element = MagicMock(spec=WorkPieceElement)
    workpiece_element.data = workpiece
    element.children = [workpiece_element, stock_element]

    element.sort_children_by_z_order()

    assert element.children[0] is stock_element
