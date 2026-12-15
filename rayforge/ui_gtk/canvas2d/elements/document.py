import logging
from typing import TYPE_CHECKING, cast

from ....core.group import Group
from ....core.item import (
    DocItem,
    VisibleMixin,
    is_item_keep_on_top,
    is_item_locked,
)
from ....core.workpiece import WorkPiece
from ...canvas.element import CanvasElement
from .group import GroupElement
from .step import StepElement
from .workpiece import WorkPieceElement

if TYPE_CHECKING:
    from ....core.doc import Doc
    from ..surface import WorkSurface


logger = logging.getLogger(__name__)


class DocumentElement(CanvasElement):
    """
    A non-selectable container for the document's visible content.

    It creates and manages child elements for WorkPieces, Groups, and
    the steps of all workflows. Stock items are rendered separately by
    the surface.
    """

    def __init__(self, doc: "Doc", **kwargs):
        super().__init__(
            x=0,
            y=0,
            width=0,
            height=0,
            selectable=False,
            background=(0, 0, 0, 0),
            clip=False,
            data=doc,
            **kwargs,
        )
        self.data: Doc = doc
        self.data.updated.connect(self.sync_with_model)
        self.data.descendant_added.connect(self.sync_with_model)
        self.data.descendant_removed.connect(self.sync_with_model)
        self.data.descendant_updated.connect(self.sync_with_model)
        self.sync_with_model(self.data)

    def remove(self):
        """Disconnects signals before removing the element."""
        self.data.updated.disconnect(self.sync_with_model)
        self.data.descendant_added.disconnect(self.sync_with_model)
        self.data.descendant_removed.disconnect(self.sync_with_model)
        self.data.descendant_updated.disconnect(self.sync_with_model)
        super().remove()

    def set_size(self, width: float, height: float):
        """Sets the size and propagates it to child StepElements."""
        if self.width == width and self.height == height:
            return
        super().set_size(width, height)

        for elem in self.children:
            if isinstance(elem, StepElement):
                elem.set_size(width, height)

    def sort_children_by_z_order(self):
        """Sorts child elements to maintain correct drawing order."""
        model_visual_items = [
            c for c in self.data.children if isinstance(c, (WorkPiece, Group))
        ]
        model_order = {
            id(item): i for i, item in enumerate(model_visual_items)
        }

        def sort_key(element: CanvasElement):
            if isinstance(element, (WorkPieceElement, GroupElement)):
                return (
                    0,
                    1 if is_item_keep_on_top(element.data) else 0,
                    model_order.get(id(element.data), len(model_visual_items)),
                )
            if isinstance(element, StepElement):
                return (1, 0, 0)
            return (2, 0, 0)

        self.children.sort(key=sort_key)

    def _create_workpiece_element(
        self, workpiece: WorkPiece
    ) -> WorkPieceElement:
        """
        Creates the element that renders a workpiece.

        Subclasses override this to customize how workpieces are drawn.
        """
        work_surface = cast("WorkSurface", self.canvas)
        new_elem = WorkPieceElement(
            workpiece=workpiece,
            view_manager=work_surface.editor.view_manager,
            canvas=self.canvas,
            selectable=workpiece.visible and not self._is_locked(workpiece),
        )
        new_elem.set_base_image_visible(work_surface.are_workpieces_visible())
        return new_elem

    @staticmethod
    def _is_locked(item: DocItem) -> bool:
        """Whether *item* or anything it moves with is locked."""
        if is_item_locked(item):
            return True
        if isinstance(item, Group):
            return any(is_item_locked(desc) for desc in item.get_descendants())
        return False

    def sync_with_model(
        self,
        sender,
        origin: DocItem | None = None,
        parent_of_origin: DocItem | None = None,
    ):
        """
        Reconciles all child elements with the state of the document model.
        """
        if not self.data or not self.canvas:
            return

        logger.debug(
            "DocumentElement sync_with_model executing, called by %s.",
            origin or sender,
        )

        # Keep child visibility and selectability in sync with their
        # own model visibility.
        selection_cleared = False
        for element in self.get_all_children_recursive():
            if element is self or not isinstance(element.data, VisibleMixin):
                continue
            if isinstance(element, StepElement):
                # Step visibility also depends on its workflow; the
                # StepElement owns that decision.
                continue
            visible = element.data.visible
            if isinstance(element, (WorkPieceElement, GroupElement)):
                # Hiding a part hides its base image, not its ops
                # overlay: the workpiece element reads the model flag
                # when it draws and has to stay visible to keep the
                # overlay. Hiding a group works the same way through
                # the ancestor chain of its parts. Locked items stay
                # visible but are skipped by canvas transforms.
                element.selectable = visible and not self._is_locked(
                    element.data
                )
                if not element.selectable and element.selected:
                    element.selected = False
                    selection_cleared = True
                continue
            element.set_visible(visible)
            element.selectable = visible

        if selection_cleared:
            finalize = getattr(self.canvas, "_finalize_selection_state", None)
            if callable(finalize):
                finalize()

        # Reconcile visual elements (workpieces and groups).
        model_items = {
            c for c in self.data.children if isinstance(c, (WorkPiece, Group))
        }
        current_visual_elements = [
            elem
            for elem in self.children
            if isinstance(elem, (WorkPieceElement, GroupElement))
        ]

        # Remove elements for items no longer in the document.
        for elem in current_visual_elements[:]:
            if elem.data not in model_items:
                logger.debug("Removing visual element: %s", elem)
                elem.remove()

        # Add elements for new items in the document.
        current_item_data = {elem.data for elem in self.children}
        items_to_add = model_items - current_item_data
        for item_data in items_to_add:
            new_elem = None
            if isinstance(item_data, WorkPiece):
                new_elem = self._create_workpiece_element(item_data)
            elif isinstance(item_data, Group):
                new_elem = GroupElement(
                    group=item_data,
                    canvas=self.canvas,
                    selectable=item_data.visible
                    and not self._is_locked(item_data),
                )
            if new_elem:
                self.add(new_elem)

        # Reconcile StepElements (lifecycle managers) across all
        # workflows.
        current_step_elements = [
            elem for elem in self.children if isinstance(elem, StepElement)
        ]
        workpiece_views = [
            elem
            for elem in self.children
            if isinstance(elem, WorkPieceElement)
        ]
        model_steps = {
            step for workflow in self.data.workflows for step in workflow.steps
        }

        # Remove StepElements for steps that are no longer in the model.
        for elem in current_step_elements:
            if elem.data not in model_steps:
                removed_step_uid = elem.data.uid
                logger.debug(
                    "DocumentElement detected removal of step '%s'; "
                    "cleaning up visuals for UID %s.",
                    elem.data.name,
                    removed_step_uid,
                )
                # Instruct all workpiece views to clear the surface.
                for wp_view in workpiece_views:
                    wp_view.clear_ops_surface(removed_step_uid)
                elem.remove()

        # Add StepElements for new steps.
        current_step_data = {
            elem.data
            for elem in self.children
            if isinstance(elem, StepElement)
        }
        steps_to_add = model_steps - current_step_data
        work_surface = cast("WorkSurface", self.canvas)
        for step_data in steps_to_add:
            step_elem = StepElement(
                step=step_data,
                pipeline=work_surface.editor.pipeline,
                canvas=self.canvas,
            )
            self.add(step_elem)

        # After all children are added/removed, ensure every StepElement
        # broadcasts its current visibility to every WorkPieceElement. This
        # guarantees that newly created elements get the correct initial state.
        for elem in self.children:
            if isinstance(elem, StepElement):
                elem._update_sibling_ops_visibility()

        self.sort_children_by_z_order()
        self.canvas.queue_draw()
