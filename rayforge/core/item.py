from __future__ import annotations

import logging
import uuid
import weakref
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeVar,
    overload,
    runtime_checkable,
)

import numpy as np
from blinker import Signal
from raygeo.geo import Matrix
from raygeo.geo.types import Point, Rect

if TYPE_CHECKING:
    from .asset import IAsset
    from .doc import Doc

logger = logging.getLogger(__name__)

# For generic type hinting in add_child, etc.
T = TypeVar("T", bound="DocItem")
# For generic type hinting in get_descendants
T_Desc = TypeVar("T_Desc", bound="DocItem")


@runtime_checkable
class IContentItem(Protocol):
    """Anything a step can target: a WorkPiece or a Group.

    A step's ``target_uids`` name content, so the code that inspects a
    step's targets can rely on this shape without knowing which of the
    two it holds.
    """

    uid: str
    name: str

    @property
    def has_fills(self) -> bool:
        """Whether this item draws any fill geometry."""
        ...

    @property
    def source_color(self) -> str | None:
        """The color the source file gives this item's layer.

        Only items whose source identifies layers by color report one. A
        group has no color of its own, so it reports ``None``.
        """
        ...


class _RevisionSignal(Signal):
    """
    A :class:`~blinker.Signal` subclass that bumps a revision counter on
    its owning :class:`DocItem` every time :meth:`send` is invoked.

    The bump happens *before* receivers fire, so any handler that reads
    ``owner.geometry_revision`` / ``owner.transform_revision`` sees the
    post-bump value.

    The owner is held via a :class:`weakref.ref` so the signal never
    keeps a DocItem alive. ``send`` is a no-op for the bump when the
    owner has been garbage-collected.
    """

    def __init__(
        self,
        owner_ref: weakref.ref,
        bump: Callable[[DocItem], None],
    ):
        super().__init__()
        self._owner_ref = owner_ref
        self._bump = bump

    def send(self, sender: Any = None, *, _async_wrapper=None, **kwargs):
        owner = self._owner_ref()
        if owner is not None:
            self._bump(owner)
        return super().send(sender, _async_wrapper=_async_wrapper, **kwargs)


class DocItem(ABC):
    """
    An abstract base class for any item that can exist in a document's
    hierarchy. Implements the Composite design pattern for tree management
    and automatic signal bubbling.
    """

    def __init__(self, name: str = ""):
        self.uid: str = str(uuid.uuid4())
        self._name: str = name
        self._parent: DocItem | None = None
        self.children: list[DocItem] = []
        self._matrix: Matrix = Matrix.identity()

        # Monotonic revision counters bumped whenever the corresponding
        # signal fires.  Callers that cache derived data (e.g. raygeo's
        # NodeRequest version_token) read these to detect changes.
        # ``geometry_revision`` tracks ``updated`` emissions (geometry,
        # step parameters, etc.); ``transform_revision`` tracks
        # ``transform_changed`` emissions (matrix edits).
        self._geometry_revision: int = 0
        self._transform_revision: int = 0

        # Signals — wrapped so each ``send`` bumps the matching
        # revision counter before notifying receivers.  Subclasses and
        # external code continue to use ``self.updated.send(self)`` and
        # ``self.transform_changed.send(self, ...)`` exactly as before;
        # the bump is transparent.
        owner_ref = weakref.ref(self)
        self.updated = _RevisionSignal(
            owner_ref, lambda o: o._bump_geometry_revision()
        )
        self.transform_changed = _RevisionSignal(
            owner_ref, lambda o: o._bump_transform_revision()
        )
        # Fired when only the item's name changes. A rename is a pure
        # label change: it must not bump revision counters or trigger
        # re-rendering, so it gets a dedicated signal instead of riding
        # on ``updated``.
        self.renamed = Signal()

        # Bubbled Signals
        # Fired when a descendant is added anywhere in the subtree.
        self.descendant_added = Signal()
        # Fired when a descendant is removed anywhere in the subtree.
        self.descendant_removed = Signal()
        # Fired when a descendant's `updated` signal is fired.
        self.descendant_updated = Signal()
        # Fired when a descendant's `transform_changed` signal is fired.
        self.descendant_transform_changed = Signal()
        # Fired when a descendant's `renamed` signal is fired.
        self.descendant_renamed = Signal()

        self._natural_size: tuple[float, float] = (0.0, 0.0)

        super().__init__()

    # -- Revision counters ------------------------------------------------

    def _bump_geometry_revision(self) -> None:
        """Increment ``geometry_revision`` (called by the signal)."""
        self._geometry_revision += 1

    def _bump_transform_revision(self) -> None:
        """Increment ``transform_revision`` (called by the signal)."""
        self._transform_revision += 1

    @property
    def geometry_revision(self) -> int:
        """
        Monotonic counter bumped every time ``updated`` is sent.

        Starts at ``0`` for a freshly constructed item and increments by
        one on each emission.  Used by the pipeline to build stable
        ``version_token`` values for raygeo :class:`NodeRequest` objects
        without hashing geometry payloads.
        """
        return self._geometry_revision

    @property
    def transform_revision(self) -> int:
        """
        Monotonic counter bumped every time ``transform_changed`` is
        sent.

        Folded into a workpiece compute token only when the owning step
        declares a position-sensitive transformer (e.g. ``CropSpec``);
        otherwise the token omits this revision entirely.
        """
        return self._transform_revision

    @property
    def name(self) -> str:
        """The user-facing name of the item."""
        return self._name

    @name.setter
    def name(self, new_name: str):
        """
        Sets the item name and sends the ``renamed`` signal if changed.

        A rename is a pure label change. It deliberately does not fire
        ``updated`` so receivers keep render caches and pipeline
        rebuilds untouched.
        """
        if self._name != new_name:
            self._name = new_name
            self.renamed.send(self)

    def depends_on_asset(self, asset: IAsset) -> bool:
        """
        Checks if this item has a direct dependency on the given asset.
        Subclasses should override this to check their specific asset links.
        By default, items have no asset dependencies.
        """
        return False

    @property
    def bbox(self) -> Rect:
        """
        The world-space bounding box of the item as (x, y, width, height).
        """
        x, y = self.pos
        w, h = self.size
        return x, y, w, h

    @abstractmethod
    def to_dict(self) -> dict:
        """Serializes the item to a dictionary."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> DocItem:
        """Deserializes the item from a dictionary."""
        raise NotImplementedError

    @staticmethod
    def create_from_dict(data: dict) -> DocItem:
        """
        Factory method that deserializes a dictionary into the appropriate
        DocItem subclass based on the 'type' field.
        """
        item_type = data.get("type")

        if item_type == "group":
            from .group import Group

            return Group.from_dict(data)
        elif item_type == "stockitem":
            from .stock import StockItem

            return StockItem.from_dict(data)
        elif item_type == "workpiece" or item_type is None:
            from .workpiece import WorkPiece

            return WorkPiece.from_dict(data)
        else:
            raise ValueError(f"Unknown item type: {item_type}")

    def duplicate(self) -> DocItem:
        """
        Creates a deep copy of this item with new UIDs.

        Subclasses can override this method if they need custom duplication
        logic, but the default implementation using serialization should
        work for most cases.
        """
        item_dict = self.to_dict()
        new_item = self.__class__.from_dict(item_dict)

        def assign_new_uids(item: DocItem):
            item.uid = str(uuid.uuid4())
            for child in item.children:
                assign_new_uids(child)

        assign_new_uids(new_item)
        return new_item

    def __iter__(self):
        """
        Provides a non-recursive iterator over the item's direct children.
        """
        return iter(self.children)

    @property
    def parent(self) -> DocItem | None:
        """The parent DocItem in the hierarchy."""
        return self._parent

    @parent.setter
    def parent(self, new_parent: DocItem | None):
        """
        Sets the parent of this item. This is typically managed by the
        parent's add/remove_child methods and should not be set directly.
        """
        self._parent = new_parent

    @property
    def doc(self) -> Doc | None:
        """The root Doc object, accessed via the parent hierarchy."""
        if self.parent:
            return self.parent.doc
        return None

    @property
    def pos(self) -> Point:
        """
        The position (in mm) of the items's top-left corner in world space.
        """
        # The position is the world-space location of the local origin (0,0).
        return self.get_world_transform().transform_point((0.0, 0.0))

    @pos.setter
    def pos(self, new_pos_world: Point):
        """
        Sets the world-space position of the items's top-left corner
        by manipulating the matrix's translation component.
        """
        world_transform_old = self.get_world_transform()
        current_pos_world = world_transform_old.transform_point((0.0, 0.0))
        delta_x = new_pos_world[0] - current_pos_world[0]
        delta_y = new_pos_world[1] - current_pos_world[1]

        if abs(delta_x) < 1e-9 and abs(delta_y) < 1e-9:
            return

        # Create the translation in world coordinates
        translate_transform_world = Matrix.translation(delta_x, delta_y)

        # Calculate the new desired world transform
        world_transform_new = translate_transform_world @ world_transform_old

        # Back-calculate the new local matrix
        if self.parent:
            parent_world_transform = self.parent.get_world_transform()
            try:
                parent_world_inv = parent_world_transform.invert()
                new_local_matrix = parent_world_inv @ world_transform_new
            except np.linalg.LinAlgError:
                logger.warning(
                    "Cannot set pos: parent transform is not invertible."
                )
                return
        else:
            new_local_matrix = world_transform_new

        self.matrix = new_local_matrix

    @property
    def size(self) -> tuple[float, float]:
        """
        The world-space size (width, height) in mm, as absolute values,
        decomposed from the world transformation matrix.
        """
        return self.get_world_transform().get_abs_scale()

    def set_size(
        self,
        width_mm: float,
        height_mm: float,
        anchor: tuple[float, float] = (0.5, 0.5),
    ):
        """
        Sets the item size in mm while keeping the item's local ``anchor``
        point (in the normalized 0-1 space) at its current world position.
        Defaults to the center point. This manipulates the existing matrix.
        """
        # Guard against zero dimensions to prevent singular matrices in Cairo
        width_mm = max(abs(width_mm), 1e-9)
        height_mm = max(abs(height_mm), 1e-9)

        world_transform_old = self.get_world_transform()
        current_w, current_h = world_transform_old.get_abs_scale()

        if (
            abs(width_mm - current_w) < 1e-9
            and abs(height_mm - current_h) < 1e-9
        ):
            return

        # Decompose the existing world transform to preserve its properties
        _, _, angle, sx, sy, skew = world_transform_old.decompose()

        # Preserve any reflection by checking the sign of the original scale
        new_sx = width_mm * (1 if sx >= 0 else -1)
        new_sy = height_mm * (1 if sy >= 0 else -1)

        # Compose a new world matrix with the new scale, but without its
        # translation corrected yet.
        # We use (0,0) for translation initially, as we will correct the
        # anchor point manually.
        world_transform_new_uncorrected = Matrix.compose(
            0, 0, angle, new_sx, new_sy, skew
        )

        # The old position of the anchor point that we must maintain
        anchor_world_old = world_transform_old.transform_point(anchor)

        # The anchor point of our newly composed matrix (before translation)
        anchor_world_new_uncorrected = (
            world_transform_new_uncorrected.transform_point(anchor)
        )

        # Calculate the required translation to move the new anchor to the
        # old anchor's position.
        final_tx = anchor_world_old[0] - anchor_world_new_uncorrected[0]
        final_ty = anchor_world_old[1] - anchor_world_new_uncorrected[1]

        # Create the final desired world matrix
        world_transform_new = world_transform_new_uncorrected.set_translation(
            final_tx, final_ty
        )

        # Back-calculate the new local matrix
        if self.parent:
            parent_world_transform = self.parent.get_world_transform()
            try:
                parent_world_inv = parent_world_transform.invert()
                new_local_matrix = parent_world_inv @ world_transform_new
            except np.linalg.LinAlgError:
                logger.warning(
                    "Cannot set size: parent transform is not invertible."
                )
                return
        else:
            new_local_matrix = world_transform_new

        self.matrix = new_local_matrix

    @property
    def natural_size(self) -> tuple[float, float]:
        """
        Returns the natural size (untransformed width and height) of this item.

        For generic items (like Groups), this is the size of the bounding box
        that encloses all children in the item's local coordinate space,
        calculated at the time of the last structural change (adding or
        removing children).

        If an item has no children and provides no intrinsic size (like
        WorkPiece or StockItem do), this returns None.
        """
        return self._natural_size

    def get_local_bbox(self) -> Rect | None:
        """
        Returns the bounding box of the item in its own local coordinate space
        (before the local matrix is applied).

        Returns:
            (min_x, min_y, width, height) or None
        """
        if self.natural_size:
            return (0.0, 0.0, self.natural_size[0], self.natural_size[1])
        return None

    def _recalculate_natural_size(self):
        """
        Recalculates the natural size based on the current children.
        """
        if not self.children:
            self._natural_size = (0.0, 0.0)
            return

        min_x, min_y = float("inf"), float("inf")
        max_x, max_y = float("-inf"), float("-inf")
        has_valid_children = False

        for child in self.children:
            child_bbox = child.get_local_bbox()
            if child_bbox is None:
                continue

            bx, by, bw, bh = child_bbox
            # The child's local bounds.
            # We transform these corners to the parent's (self) local space.
            corners = [
                (bx, by),
                (bx + bw, by),
                (bx + bw, by + bh),
                (bx, by + bh),
            ]
            transformed_corners = [
                child.matrix.transform_point(c) for c in corners
            ]

            has_valid_children = True
            for x, y in transformed_corners:
                min_x = min(min_x, x)
                max_x = max(max_x, x)
                min_y = min(min_y, y)
                max_y = max(max_y, y)

        if has_valid_children:
            self._natural_size = (max_x - min_x, max_y - min_y)
        else:
            self._natural_size = (0.0, 0.0)

    def get_current_aspect_ratio(self) -> float | None:
        w, h = self.size
        return w / h if h else None

    @property
    def angle(self) -> float:
        """
        The rotation angle (in degrees) of the item.
        This is decomposed from the local transformation matrix.
        """
        return self.matrix.get_rotation()

    @angle.setter
    def angle(self, new_angle_deg: float):
        """
        Sets the local rotation angle to a new value, preserving the item's
        world-space center point.
        """
        current_angle = self.angle
        delta_angle = new_angle_deg - current_angle

        if abs(delta_angle - round(delta_angle / 360.0) * 360.0) < 1e-9:
            return

        # Get the current world transform and the world-space center point
        # around which the rotation should occur.
        world_transform_old = self.get_world_transform()
        center_world = world_transform_old.transform_point((0.5, 0.5))

        # Create a rotation transformation that will be applied in world space
        rotate_transform_world = Matrix.rotation(
            delta_angle, center=center_world
        )

        # Calculate the new desired world transform by applying the rotation
        # to the old one.
        world_transform_new = rotate_transform_world @ world_transform_old

        # Now, back-calculate the new local matrix that will result in this
        # new world transform.
        if self.parent:
            parent_world_transform = self.parent.get_world_transform()
            try:
                parent_world_inv = parent_world_transform.invert()
                new_local_matrix = parent_world_inv @ world_transform_new
            except np.linalg.LinAlgError:
                logger.warning(
                    "Cannot set angle: parent transform is not invertible."
                )
                return
        else:
            # If there's no parent, the local matrix is the world matrix.
            new_local_matrix = world_transform_new

        self.matrix = new_local_matrix

    @property
    def shear(self) -> float:
        """
        The shear angle (in degrees) of the item.
        This is decomposed from the local transformation matrix.
        """
        # decompose returns (tx, ty, angle_deg, sx, sy, skew_angle_deg)
        return self.matrix.decompose()[5]

    @shear.setter
    def shear(self, new_shear_deg: float):
        """
        Sets the local shear angle to a new value, preserving the item's
        world-space center point.
        """
        old_shear_deg = self.shear
        if abs(new_shear_deg - old_shear_deg) < 1e-9:
            return

        # Get world center before change
        world_transform_old = self.get_world_transform()
        center_world_old = world_transform_old.transform_point((0.5, 0.5))

        # Decompose local matrix to get its non-shear components
        tx, ty, angle, sx, sy, _ = self.matrix.decompose()

        # Recompose local matrix with the new shear value
        new_local_matrix = Matrix.compose(tx, ty, angle, sx, sy, new_shear_deg)

        # Calculate the new world center based on the temporary new matrix
        parent_world_transform = (
            self.parent.get_world_transform()
            if self.parent
            else Matrix.identity()
        )
        world_transform_new_uncorrected = (
            parent_world_transform @ new_local_matrix
        )
        center_world_new = world_transform_new_uncorrected.transform_point(
            (0.5, 0.5)
        )

        # Calculate the world-space correction needed to restore the center
        delta_x = center_world_old[0] - center_world_new[0]
        delta_y = center_world_old[1] - center_world_new[1]

        # If there's no significant change, just set the matrix
        if abs(delta_x) < 1e-9 and abs(delta_y) < 1e-9:
            self.matrix = new_local_matrix
            return

        # To correct the center point, we apply a world-space translation
        # *after* the uncorrected new world transform. Then we back-calculate
        # the final local matrix.
        translate_transform_world = Matrix.translation(delta_x, delta_y)
        world_transform_new_corrected = (
            translate_transform_world @ world_transform_new_uncorrected
        )

        # Back-calculate final local matrix
        if self.parent:
            try:
                parent_world_inv = parent_world_transform.invert()
                final_local_matrix = (
                    parent_world_inv @ world_transform_new_corrected
                )
            except np.linalg.LinAlgError:
                logger.warning(
                    "Cannot set shear: parent transform is not invertible."
                )
                return
        else:
            final_local_matrix = world_transform_new_corrected

        self.matrix = final_local_matrix

    def can_contain(self, child: DocItem) -> bool:
        """Whether this item may take *child* as a direct child.

        False when doing so would form a cycle, which a drag can request
        by naming a row that sits inside the item it is moving. The move
        would detach the item and re-attach it below itself, so
        `get_descendants` and every walk built on it would recurse until
        it hits the recursion limit.
        """
        if child is self:
            return False
        ancestor: DocItem | None = self
        while ancestor is not None:
            if ancestor is child:
                return False
            ancestor = ancestor.parent
        return True

    def add_child(self, child: T, index: int | None = None) -> T:
        if child in self.children:
            return child
        if not self.can_contain(child):
            return child

        if child.parent:
            child.parent.remove_child(child)

        if index is None:
            self.children.append(child)
        else:
            self.children.insert(index, child)

        child.parent = self
        self._connect_child_signals(child)
        self._recalculate_natural_size()
        self.descendant_added.send(self, origin=child, parent_of_origin=self)
        return child

    def remove_child(self, child: DocItem):
        if child not in self.children:
            return

        self.children.remove(child)
        child.parent = None
        self.descendant_removed.send(self, origin=child, parent_of_origin=self)
        self._disconnect_child_signals(child)
        self._recalculate_natural_size()

    def add_children(
        self, children_to_add: Iterable[DocItem], index: int | None = None
    ):
        """
        Adds multiple children in a bulk operation to improve performance,
        sending a single `updated` signal after completion. It quietly
        re-parents the children if they already belong to another parent.

        Args:
            children_to_add: An iterable of DocItems to add.
            index: The index at which to insert the children. If None, they
                   are appended.
        """
        children_list = list(children_to_add)
        if not children_list:
            return

        # Quietly detach from any existing parents first.
        for child in children_list:
            if child.parent:
                try:
                    # Manually remove from old parent's list without signals
                    child.parent.children.remove(child)
                    child.parent._disconnect_child_signals(child)
                    child.parent._recalculate_natural_size()
                except (ValueError, AttributeError):
                    pass  # Failsafe if tree is in an inconsistent state
            child.parent = None

        # Add to self's children list
        if index is None:
            self.children.extend(children_list)
        else:
            self.children[index:index] = children_list

        # Update parent pointers and connect signals
        for child in children_list:
            child.parent = self
            self._connect_child_signals(child)

        self._recalculate_natural_size()
        self.updated.send(self)

    def remove_children(self, children_to_remove: Iterable[DocItem]):
        """
        Removes multiple children in a bulk operation to improve performance,
        sending a single `updated` signal after all are removed.
        """
        # Use UIDs for safe comparison in the set
        to_remove_uids = {c.uid for c in children_to_remove}
        if not to_remove_uids:
            return

        removed_items = [c for c in self.children if c.uid in to_remove_uids]
        if not removed_items:
            return

        # Rebuild the list, excluding the removed items
        self.children = [
            c for c in self.children if c.uid not in to_remove_uids
        ]

        # Update parent pointers and disconnect signals for removed items
        for child in removed_items:
            child.parent = None
            self._disconnect_child_signals(child)

        self._recalculate_natural_size()
        self.updated.send(self)

    def set_children(self, new_children: Iterable[DocItem]):
        """
        Correctly updates the list of children by mutating state first,
        then sending notifications.
        """
        old_children = list(self.children)
        new_children_list = list(new_children)

        # 1. Mutate the state immediately.
        self.children = new_children_list

        # 2. Calculate differences based on the old and new states.
        old_set = set(old_children)
        new_set = set(new_children_list)

        # 3. Process removals and notify.
        for child in old_set - new_set:
            child.parent = None
            self.descendant_removed.send(
                self, origin=child, parent_of_origin=self
            )
            self._disconnect_child_signals(child)

        # 4. Process additions and notify.
        for child in new_set - old_set:
            if child.parent:
                child.parent.remove_child(child)
            child.parent = self
            self._connect_child_signals(child)
            self.descendant_added.send(
                self, origin=child, parent_of_origin=self
            )

        self._recalculate_natural_size()

        if old_set == new_set and old_children != new_children_list:
            self.updated.send(self)

    def get_depth(self) -> int:
        """
        Calculates the depth of this item in the document hierarchy by
        counting its DocItem ancestors.

        A direct child has a depth of 1.
        An item inside that item would have a depth of 2, and so on.

        Returns:
            The integer depth of the item.
        """
        depth = 0
        current_item = self
        while current_item.parent and isinstance(current_item.parent, DocItem):
            depth += 1
            current_item = current_item.parent
        return depth

    @overload
    def get_descendants(self) -> list[DocItem]: ...

    @overload
    def get_descendants(self, of_type: type[T_Desc]) -> list[T_Desc]: ...

    def get_descendants(self, of_type: type[T_Desc] | None = None) -> list:
        """
        Recursively finds and returns a flattened list of all descendant
        DocItems, optionally filtered by type.
        """
        all_descendants: list[DocItem] = []
        for child in self.children:
            all_descendants.append(child)
            # This recursive call unambiguously matches the first overload.
            all_descendants.extend(child.get_descendants())

        if of_type:
            # The list comprehension correctly narrows the type for the return.
            return [
                item for item in all_descendants if isinstance(item, of_type)
            ]

        return all_descendants

    def get_child_by_uid(self, uid: str) -> DocItem | None:
        """
        Finds a direct child of this item by its unique identifier.

        Args:
            uid: The unique identifier to search for.

        Returns:
            The DocItem if found, otherwise None.
        """
        for child in self.children:
            if child.uid == uid:
                return child
        return None

    def find_descendant_by_uid(self, uid: str) -> DocItem | None:
        """
        Recursively searches the subtree for a descendant with a matching UID.

        Args:
            uid: The unique identifier to search for.

        Returns:
            The DocItem if found, otherwise None.
        """
        for child in self.children:
            if child.uid == uid:
                return child
            found = child.find_descendant_by_uid(uid)
            if found:
                return found
        return None

    def _connect_child_signals(self, child: DocItem):
        child.updated.connect(self._on_child_updated)
        child.transform_changed.connect(self._on_child_transform_changed)
        child.renamed.connect(self._on_child_renamed)
        child.descendant_added.connect(self._on_descendant_added)
        child.descendant_removed.connect(self._on_descendant_removed)
        child.descendant_updated.connect(self._on_descendant_updated)
        child.descendant_transform_changed.connect(
            self._on_descendant_transform_changed
        )
        child.descendant_renamed.connect(self._on_descendant_renamed)

    def _disconnect_child_signals(self, child: DocItem):
        child.updated.disconnect(self._on_child_updated)
        child.transform_changed.disconnect(self._on_child_transform_changed)
        child.renamed.disconnect(self._on_child_renamed)
        child.descendant_added.disconnect(self._on_descendant_added)
        child.descendant_removed.disconnect(self._on_descendant_removed)
        child.descendant_updated.disconnect(self._on_descendant_updated)
        child.descendant_transform_changed.disconnect(
            self._on_descendant_transform_changed
        )
        child.descendant_renamed.disconnect(self._on_descendant_renamed)

    def _on_child_updated(self, sender: DocItem):
        self.descendant_updated.send(
            self, origin=sender, parent_of_origin=self
        )

    def _on_child_transform_changed(
        self, sender: DocItem, *, old_matrix: Matrix | None = None
    ):
        self.descendant_transform_changed.send(
            self, origin=sender, parent_of_origin=self, old_matrix=old_matrix
        )

    def _on_child_renamed(self, sender: DocItem):
        self.descendant_renamed.send(
            self, origin=sender, parent_of_origin=self
        )

    def _on_descendant_added(
        self, sender: DocItem, *, origin: DocItem, parent_of_origin: DocItem
    ):
        self.descendant_added.send(
            self, origin=origin, parent_of_origin=parent_of_origin
        )

    def _on_descendant_removed(
        self, sender: DocItem, *, origin: DocItem, parent_of_origin: DocItem
    ):
        self.descendant_removed.send(
            self, origin=origin, parent_of_origin=parent_of_origin
        )

    def _on_descendant_updated(
        self, sender: DocItem, *, origin: DocItem, parent_of_origin: DocItem
    ):
        self.descendant_updated.send(
            self, origin=origin, parent_of_origin=parent_of_origin
        )

    def _on_descendant_renamed(
        self, sender: DocItem, *, origin: DocItem, parent_of_origin: DocItem
    ):
        self.descendant_renamed.send(
            self, origin=origin, parent_of_origin=parent_of_origin
        )

    def _on_descendant_transform_changed(
        self,
        sender: DocItem,
        *,
        origin: DocItem,
        parent_of_origin: DocItem,
        old_matrix: Matrix | None = None,
    ):
        self.descendant_transform_changed.send(
            self,
            origin=origin,
            parent_of_origin=parent_of_origin,
            old_matrix=old_matrix,
        )

    @property
    def matrix(self) -> Matrix:
        """The 3x3 local transformation matrix for this item."""
        return self._matrix

    @matrix.setter
    def matrix(self, value: Matrix):
        if self._matrix == value:
            return
        old_matrix = self._matrix
        self._matrix = value
        self.transform_changed.send(self, old_matrix=old_matrix)

    def get_world_transform(self) -> Matrix:
        """
        Calculates the cumulative transformation matrix for this item,
        which transforms it from its local coordinate space into the
        document's world space.
        """
        if self.parent:
            parent_transform = self.parent.get_world_transform()
            return parent_transform @ self.matrix
        return self.matrix

    def get_ancestor_by_type(self, ancestor_type: type) -> DocItem | None:
        """
        Traverses the parent hierarchy to find the first ancestor of the
        specified type.

        Args:
            ancestor_type: The class type to search for.

        Returns:
            The first ancestor matching the type, or None if not found.
        """
        p = self.parent
        while p:
            if isinstance(p, ancestor_type):
                return p
            p = p.parent
        return None


class VisibleMixin:
    """
    A mixin for items that can be hidden from the job output.

    Subclasses list ``DocItem`` before this mixin; ``DocItem.__init__``
    cooperates so the mixin initializes its state. ``set_visible()`` sends
    ``visibility_changed`` followed by ``updated``. Serialization is
    not touched: classes read and write the ``visible`` key in their
    own ``to_dict`` / ``from_dict``.
    """

    # Provided by DocItem; declared for type checkers.
    updated: Signal

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.visible = True
        self.visibility_changed = Signal()

    def set_visible(self, visible: bool) -> None:
        if self.visible == visible:
            return
        self.visible = visible
        self.visibility_changed.send(self)
        self.updated.send(self)


class LockableMixin:
    """
    A mixin for items whose position can be locked against edits.

    Locked items stay selectable in the sidebar but are skipped by canvas
    transforms. ``set_locked()`` sends ``lock_changed`` followed by
    ``updated``. Serialization is not touched: classes read and write the
    ``locked`` key in their own ``to_dict`` / ``from_dict``.
    """

    updated: Signal

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.locked = False
        self.lock_changed = Signal()

    def set_locked(self, locked: bool) -> None:
        if self.locked == locked:
            return
        self.locked = locked
        self.lock_changed.send(self)
        self.updated.send(self)


class KeepOnTopMixin:
    """
    A mixin for items that can always be drawn above the other items.

    ``set_keep_on_top()`` sends ``keep_on_top_changed`` followed by
    ``updated``. Serialization is not touched: classes read and write the
    ``keep_on_top`` key in their own ``to_dict`` / ``from_dict``.
    """

    updated: Signal

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_on_top = False
        self.keep_on_top_changed = Signal()

    def set_keep_on_top(self, keep_on_top: bool) -> None:
        if self.keep_on_top == keep_on_top:
            return
        self.keep_on_top = keep_on_top
        self.keep_on_top_changed.send(self)
        self.updated.send(self)


def is_item_locked(item: "DocItem") -> bool:
    """Whether *item* or any ancestor is locked."""
    node: DocItem | None = item
    while node is not None:
        if isinstance(node, LockableMixin) and node.locked:
            return True
        node = node.parent
    return False


def is_item_keep_on_top(item: "DocItem") -> bool:
    """Whether *item* or any ancestor is kept on top."""
    node: DocItem | None = item
    while node is not None:
        if isinstance(node, KeepOnTopMixin) and node.keep_on_top:
            return True
        node = node.parent
    return False
