import logging
from typing import TYPE_CHECKING, cast

from ....core.group import Group
from ....core.item import DocItem, VisibleMixin
from ....core.stock import StockItem
from ....core.workpiece import WorkPiece
from ...canvas.element import CanvasElement
from .group import GroupElement
from .step import StepElement
from .stock import StockElement
from .workpiece import WorkPieceElement

if TYPE_CHECKING:
    from ....core.layer import Layer


logger = logging.getLogger(__name__)


class LayerElement(CanvasElement):
    """
    A non-selectable container that corresponds to the active Layer
    model. It creates and manages child elements for WorkPieces,
    Groups, StockItems, and the steps of all its workflows.
    """

    def __init__(self, layer: "Layer", **kwargs):
        super().__init__(
            x=0,
            y=0,
            width=0,
            height=0,
            selectable=False,
            background=(0, 0, 0, 0),
            clip=False,
            data=layer,
            **kwargs,
        )
        self.data: Layer = layer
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
            c
            for c in self.data.children
            if isinstance(c, (WorkPiece, Group, StockItem))
        ]
        model_order = {
            id(item): i for i, item in enumerate(model_visual_items)
        }

        def sort_key(element: CanvasElement):
            if isinstance(element, StockElement):
                return (
                    0,
                    model_order.get(id(element.data), len(model_visual_items)),
                )
            if isinstance(element, (WorkPieceElement, GroupElement)):
                return (
                    1,
                    model_order.get(id(element.data), len(model_visual_items)),
                )
            if isinstance(element, StepElement):
                return (2, 0)
            return (3, 0)

        self.children.sort(key=sort_key)

    def sync_with_model(
        self,
        sender,
        origin: DocItem | None = None,
        parent_of_origin: DocItem | None = None,
    ):
        """
        Reconciles all child elements with the state of the Layer model.
        """
        if not self.data or not self.canvas:
            return

        logger.debug(
            f"LayerElement for '{self.data.name}': sync_with_model is"
            f" executing, called by {origin or sender}."
        )
        self.set_visible(self.data.visible)

        # Keep child visibility and selectability in sync with the
        # layer and their own model visibility.
        for element in self.get_all_children_recursive():
            if element is self or not isinstance(element.data, VisibleMixin):
                continue
            visible = self.data.visible and element.data.visible
            element.set_visible(visible)
            element.selectable = visible
        from ..surface import WorkSurface

        work_surface = cast(WorkSurface, self.canvas)

        # Reconcile Visual Elements (WorkPieces, Groups, StockItems)
        model_items = {
            c
            for c in self.data.children
            if isinstance(c, (WorkPiece, Group, StockItem))
        }
        current_visual_elements = [
            elem
            for elem in self.children
            if isinstance(elem, (WorkPieceElement, GroupElement, StockElement))
        ]

        # Remove elements for items no longer in the layer
        for elem in current_visual_elements[:]:
            if elem.data not in model_items:
                logger.debug(f"Removing visual element: {elem}")
                elem.remove()

        # Add elements for new items in the layer.
        current_item_data = {elem.data for elem in self.children}
        items_to_add = model_items - current_item_data
        for item_data in items_to_add:
            new_elem = None
            if isinstance(item_data, WorkPiece):
                new_elem = WorkPieceElement(
                    workpiece=item_data,
                    view_manager=work_surface.editor.view_manager,
                    canvas=self.canvas,
                    selectable=self.data.visible,
                )
                new_elem.set_base_image_visible(
                    work_surface.are_workpieces_visible()
                )
            elif isinstance(item_data, Group):
                new_elem = GroupElement(
                    group=item_data,
                    canvas=self.canvas,
                    selectable=self.data.visible,
                )
            elif isinstance(item_data, StockItem):
                new_elem = StockElement(
                    stock_item=item_data,
                    canvas=self.canvas,
                    # Stock is potentially selectable, but its get_elem_hit
                    # method will make the final decision based on layer
                    # state.
                    selectable=True,
                )
                new_elem.set_view_visible(work_surface.are_stock_visible())

            if new_elem:
                self.add(new_elem)

        # Reconcile StepElements (Lifecycle Managers) across all the
        # layer's workflows.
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

        # Remove StepElements for steps that are no longer in the model
        for elem in current_step_elements:
            if elem.data not in model_steps:
                removed_step_uid = elem.data.uid
                logger.debug(
                    "LayerElement detected removal of step "
                    f"'{elem.data.name}'. "
                    f"Cleaning up visuals for UID {removed_step_uid}."
                )
                # Instruct all workpiece views in this layer to clear the
                # surface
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
        for step_data in steps_to_add:
            step_elem = StepElement(
                step=step_data,
                pipeline=work_surface.editor.pipeline,
                canvas=self.canvas,
            )
            self.add(step_elem)

        # After all children are added/removed, we ensure every StepElement
        # broadcasts its current visibility to every WorkPieceElement. This
        # guarantees that newly created elements get the correct initial state.
        for elem in self.children:
            if isinstance(elem, StepElement):
                elem._update_sibling_ops_visibility()

        self.sort_children_by_z_order()
        self.canvas.queue_draw()
