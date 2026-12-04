"""Context menus for the document tree.

Each menu is a list of (label, callback) pairs handed to
:func:`~rayforge.doceditor.tree.node.show_row_menu`. The controller
turns them into a menu; the callbacks send the tree's request signals
rather than editing anything, so the undoable commands stay in
:class:`~rayforge.doceditor.tree.sidebar.Sidebar`.
"""

from __future__ import annotations

from collections.abc import Callable
from gettext import gettext as _

from ...core.step import Step
from ...core.stock import StockItem
from ...core.workflow import Workflow
from ..tree.node import CheckMenuItem

MenuItem = tuple[str, Callable[[], object]] | CheckMenuItem


def setup_items(host, setup) -> list[MenuItem]:
    """The menu for a setup row."""
    items: list[MenuItem] = [
        CheckMenuItem(
            _("Active Setup"),
            lambda: host.active_setup_requested.send(host, setup=setup),
            host.doc is not None and host.doc.active_setup_uid == setup.uid,
        ),
        (
            _("Setup Settings…"),
            lambda: host.setup_settings_requested.send(host, setup=setup),
        ),
        (
            _("Rename"),
            lambda: host.start_rename(setup.uid),
        ),
    ]
    if not setup.workflows:
        items.append(
            (
                _("Delete"),
                lambda: host.setup_delete_requested.send(host, setup=setup),
            )
        )
    return items


def stock_items(host, stock: StockItem) -> list[MenuItem]:
    """The menu for a stock row."""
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
        (
            _("Rename"),
            lambda: host.start_rename(stock.uid),
        ),
    ]


def workflow_items(host, workflow: Workflow) -> list[MenuItem]:
    """The menu for a workflow row."""
    return [
        (
            _("Workflow Settings…"),
            lambda: host.workflow_settings_requested.send(
                host, workflow=workflow
            ),
        ),
        (
            _("Disable Workflow")
            if workflow.enabled
            else _("Enable Workflow"),
            lambda: host.workflow_enabled_toggled.send(
                host, workflow=workflow, enabled=not workflow.enabled
            ),
        ),
        (
            _("Rename"),
            lambda: host.start_rename(workflow.uid),
        ),
        (
            _("Delete"),
            lambda: host.workflow_delete_requested.send(
                host, workflow=workflow
            ),
        ),
    ]


def step_items(host, step: Step) -> list[MenuItem]:
    """The menu for a step row."""
    return [
        (
            _("Disable Step") if step.enabled else _("Enable Step"),
            lambda: host.step_enabled_toggled.send(
                host, step=step, enabled=not step.enabled
            ),
        ),
        (
            _("Step Settings…"),
            lambda: host.step_settings_requested.send(host, step=step),
        ),
        (
            _("Rename"),
            lambda: host.start_rename(step.uid),
        ),
        (
            _("Delete"),
            lambda: host.step_delete_requested.send(host, step=step),
        ),
    ]


def part_items(host, spec, row) -> list[MenuItem]:
    """The menu for a part row, including its step assignment."""
    items: list[MenuItem] = [
        (_("Rename"), lambda: host.start_rename(spec.uid)),
    ]
    if row.step is not None:
        remaining = [uid for uid in row.step.workpiece_uids if uid != spec.uid]
        items.append(
            (
                _("Remove from Step"),
                lambda: host.step_parts_changed.send(
                    host, step=row.step, workpiece_uids=remaining
                ),
            )
        )
    workpiece = host.find_item(spec.uid)
    if workpiece is not None:
        items.append(
            (
                _("Delete"),
                lambda: host.part_delete_requested.send(
                    host, workpiece=workpiece
                ),
            )
        )
    return items
