import logging
import uuid
from abc import ABC, abstractmethod
from gettext import gettext as _
from typing import TYPE_CHECKING, Any

from raygeo.geo import Geometry

from ..core.item import DocItem
from ..core.undo import ChangePropertyCommand, ListItemCommand
from ..core.workpiece import WorkPiece

if TYPE_CHECKING:
    from ..core.layer import Layer
    from ..core.step import Step
    from ..core.workflow import Workflow
    from .editor import DocEditor

logger = logging.getLogger(__name__)


class SplitStrategy(ABC):
    """
    Abstract base class for strategies that determine how to split a
    WorkPiece's geometry into multiple fragments.
    """

    @abstractmethod
    def calculate_fragments(self, workpiece: "WorkPiece") -> list[Geometry]:
        """
        Calculates the geometric fragments for the split operation.

        Args:
            workpiece: The WorkPiece to split.

        Returns:
            A list of Geometry objects. Each geometry should represent a
            fragment in the same normalized coordinate space (0-1 box, Y-up)
            as the original workpiece's boundaries.
        """


class ConnectivitySplitStrategy(SplitStrategy):
    """
    Splits a workpiece by separating disjoint vector components (islands).
    This is the standard "Split" behavior for vector shapes.
    """

    def calculate_fragments(self, workpiece: "WorkPiece") -> list[Geometry]:
        if not workpiece.boundaries or workpiece.boundaries.is_empty():
            return []
        return workpiece.boundaries.split_into_components()


class ContourSplitStrategy(SplitStrategy):
    """
    Splits a workpiece into one fragment per contour ("Break Apart").
    Unlike the connectivity split, holes become separate pieces and open
    paths are kept.
    """

    def calculate_fragments(self, workpiece: "WorkPiece") -> list[Geometry]:
        if not workpiece.boundaries or workpiece.boundaries.is_empty():
            return []
        return workpiece.boundaries.split_drawn_contours()


class SplitCmd:
    """Handles splitting of document items."""

    def __init__(self, editor: "DocEditor"):
        self._editor = editor

    def split_items(
        self,
        items: list[WorkPiece],
        strategy: SplitStrategy | None = None,
        name: str | None = None,
    ) -> list[DocItem]:
        """
        Splits the provided items into multiple fragments based on the given
        strategy. Replaces the original items with the new fragments in the
        document.

        Args:
            items: The list of items to split.
            strategy: The strategy to use for calculating fragments.
                      Defaults to splitting disjoint components.
            name: The name of the undo step. Defaults to "Split item(s)".

        Returns:
            A list of the newly created items.
        """
        if strategy is None:
            strategy = ConnectivitySplitStrategy()
        if not items:
            return []

        history = self._editor.history_manager
        newly_created_items = []

        with history.transaction(name or _("Split item(s)")) as t:
            for item in items:
                # Capture the parent before any modification/removal occurs.
                # Executing remove_cmd may set item.parent to None.
                parent = item.parent
                if not isinstance(item, WorkPiece) or not parent:
                    continue

                layer = item.layer
                old_uid = item.uid
                fragments = strategy.calculate_fragments(item)
                new_pieces = item.apply_split(fragments)

                # If splitting didn't produce multiple pieces, do nothing for
                # this item.
                if len(new_pieces) <= 1:
                    continue

                # Remove the original
                remove_cmd = ListItemCommand(
                    owner_obj=parent,
                    item=item,
                    undo_command="add_child",
                    redo_command="remove_child",
                    name=_("Remove original item"),
                )
                t.execute(remove_cmd)

                # Add the new pieces
                for piece in new_pieces:
                    # Assign a unique ID to each new piece
                    piece.uid = str(uuid.uuid4())

                add_cmd = ListItemCommand(
                    owner_obj=parent,
                    item=new_pieces,
                    undo_command="remove_children",
                    redo_command="add_children",
                    name=_("Add split fragments"),
                )
                t.execute(add_cmd)
                newly_created_items.extend(new_pieces)

                if layer is not None:
                    self._update_part_filters(
                        layer,
                        old_uid,
                        [piece.uid for piece in new_pieces],
                        t,
                    )

        return newly_created_items

    def _update_part_filters(
        self,
        layer: "Layer",
        old_uid: str,
        new_uids: list[str],
        transaction: Any,
    ) -> None:
        """Points workflow and step part filters at the split pieces.

        Workflows imported from a file scope themselves to explicit
        part uids. Once the original part is replaced, those filters
        would otherwise match nothing.
        """
        for workflow in layer.workflows:
            self._replace_part_uid(
                workflow,
                old_uid,
                new_uids,
                transaction,
                _("Update workflow parts"),
            )
            for step in workflow.steps:
                self._replace_part_uid(
                    step,
                    old_uid,
                    new_uids,
                    transaction,
                    _("Update step parts"),
                )

    @staticmethod
    def _replace_part_uid(
        target: "Workflow | Step",
        old_uid: str,
        new_uids: list[str],
        transaction: Any,
        name: str,
    ) -> None:
        """Replaces one part uid in a workflow's or step's filter."""
        if old_uid not in target.workpiece_uids:
            return
        updated: list[str] = []
        for uid in target.workpiece_uids:
            if uid == old_uid:
                updated.extend(new_uids)
            else:
                updated.append(uid)
        transaction.execute(
            ChangePropertyCommand(
                target=target,
                property_name="workpiece_uids",
                new_value=updated,
                old_value=list(target.workpiece_uids),
                setter_method_name="set_workpiece_uids",
                name=name,
            )
        )
