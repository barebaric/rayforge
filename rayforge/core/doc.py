import logging
from collections.abc import Iterable, Sequence
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
    TypeVar,
    cast,
)

from blinker import Signal
from raygeo.template import placeholder_names

from ..core.undo import HistoryManager
from .asset import IAsset, UnknownAsset
from .color import pick_contrasting_color
from .doc_schema import CURRENT_DOC_SCHEMA_VERSION, migrate
from .group import Group
from .image_edit import ImageEditStep, missing_image_edit_ops
from .item import DocItem
from .job_counter import JobCounter
from .setup import Setup
from .source_asset import SourceAsset
from .step import Step
from .stock import StockItem
from .workflow import Workflow, default_workflow
from .workpiece import WorkPiece, workpieces_in

if TYPE_CHECKING:
    from ..machine.models.machine import Machine
    from .stock_asset import StockAsset

logger = logging.getLogger(__name__)

# For generic type hinting in add_child
T = TypeVar("T", bound="DocItem")

# Top-level keys ``Doc`` handles itself. Anything else in a loaded file
# is kept in ``Doc.extra`` so a save round-trips it.
_DOC_KEYS = frozenset(
    {
        "uid",
        "type",
        "schema_version",
        "active_setup_uid",
        "children",
        "assets",
        "job_counter",
    }
)


class Doc(DocItem):
    """
    Represents a loaded Rayforge document. Serves as the root of the
    document's object tree.
    """

    def __init__(self):
        super().__init__()
        self.history_manager = HistoryManager()
        self.job_assembly_invalidated = Signal()

        # Monotonic counter bumped on every mutation signal the document
        # bubbles. The intent build reads the document from a worker
        # thread while the main thread may still be editing it; a build
        # captures this value before it starts and compares afterwards.
        # A mismatch means the result was derived from a torn read.
        self._mutation_revision: int = 0
        self.descendant_added.connect(self._bump_mutation_revision)
        self.descendant_removed.connect(self._bump_mutation_revision)
        self.descendant_updated.connect(self._bump_mutation_revision)
        self.descendant_transform_changed.connect(self._bump_mutation_revision)
        self.job_assembly_invalidated.connect(self._bump_mutation_revision)

        # Asset Management
        self.assets: dict[str, IAsset] = {}
        self.asset_order: list[str] = []
        self._loading = False
        self._known_workpiece_keys: set[str] = set()
        # Set when the loaded file uses a newer schema than this app
        # supports; the loader warns the user in that case.
        self.newer_schema_version: int | None = None

        # Forward compatibility: keys a newer build wrote that this one
        # does not understand. Preserved so saving does not drop them,
        # matching how child items keep their ``extra`` dict.
        self.extra: dict[str, Any] = {}

        # The job counter, passed to text templates as {counter}
        self._job_counter = JobCounter()
        self._job_counter.changed.connect(self._on_job_counter_changed)
        self.descendant_added.connect(self._on_item_added_for_templates)

        self.active_setup_uid: str | None = None

        # A new document starts with one setup and one workflow using it.
        setup = Setup(_("Setup {}").format(1))
        self.add_child(setup)
        self.active_setup_uid = setup.uid
        workflow = default_workflow(_("Workflow 1"))
        workflow.setup_uid = setup.uid
        self.add_child(workflow)

    @classmethod
    def from_dict(cls, data: dict) -> "Doc":
        """Deserializes the document from a dictionary."""
        from .asset_registry import asset_type_registry

        # --- Polymorphic Deserialization Factories ---
        item_class_map = {
            "setup": Setup,
            "workflow": Workflow,
            "stockitem": StockItem,
            "workpiece": WorkPiece,
            "group": Group,
        }

        def _deserialize_asset(asset_data: dict) -> IAsset:
            asset_type = asset_data.get("type")
            if not asset_type:
                raise TypeError("Asset data missing 'type' field")
            asset_class = asset_type_registry.get(asset_type)
            if not asset_class:
                logger.warning(
                    f"Unknown asset type '{asset_type}', creating UnknownAsset"
                )
                return UnknownAsset.from_dict(asset_data)
            return asset_class.from_dict(asset_data)

        def _deserialize_item(item_data: dict) -> DocItem:
            item_type = item_data.get("type")
            item_class = None
            if item_type:
                item_class = item_class_map.get(item_type)
            if not item_class:
                raise TypeError(f"Unknown document item type '{item_type}'")
            return item_class.from_dict(item_data)

        original_version = data.get("schema_version", 0)
        data = migrate(data)

        doc = cls()
        if (
            isinstance(original_version, int)
            and original_version > CURRENT_DOC_SCHEMA_VERSION
        ):
            doc.newer_schema_version = original_version
        doc._loading = True
        doc.uid = data.get("uid", doc.uid)
        doc.job_counter = JobCounter.from_dict(data.get("job_counter"))
        doc.extra = {
            key: value for key, value in data.items() if key not in _DOC_KEYS
        }

        # Clear the default setup and workflow created by __init__
        doc.set_children([])

        # Load assets first from unified list
        for asset_data in data.get("assets", []):
            doc.add_asset(_deserialize_asset(asset_data))

        # Load the flat document children.
        children = []
        children_data = data.get("children", [])
        for d in children_data:
            children.append(_deserialize_item(d))

        doc.set_children(children)
        doc._ensure_default_setup()
        active_uid = data.get("active_setup_uid")
        if any(setup.uid == active_uid for setup in doc.setups):
            doc.active_setup_uid = active_uid
        doc._assign_orphan_stock()
        doc.adopt_legacy_image_edits()
        doc._loading = False
        doc._known_workpiece_keys = {
            _workpiece_key(wp) for wp in doc.all_workpieces
        }

        return doc

    def _ensure_default_setup(self) -> None:
        """Ensures the document has a setup and every workflow uses one."""
        if not self.setups:
            self.add_child(
                Setup(_("Setup {}").format(1)),
                0,
            )
        default_setup = self.setups[0]
        if not any(
            setup.uid == self.active_setup_uid for setup in self.setups
        ):
            self.active_setup_uid = default_setup.uid
        setup_uids = {setup.uid for setup in self.setups}
        for workflow in self.workflows:
            if workflow.setup_uid not in setup_uids:
                workflow.setup_uid = default_setup.uid
        if not self.workflows:
            workflow = default_workflow(_("Workflow 1"))
            workflow.setup_uid = default_setup.uid
            self.add_child(workflow)

    def _assign_orphan_stock(self) -> None:
        """Assigns stock not referenced by any setup to the first setup."""
        if not self.setups or not self.stock_items:
            return
        referenced = {uid for setup in self.setups for uid in setup.stock_uids}
        setup = self.setups[0]
        for item in self.stock_items:
            if item.uid not in referenced:
                setup.add_stock_uid(item.uid)

    @property
    def setups(self) -> list[Setup]:
        """Returns the document's setups."""
        return [child for child in self.children if isinstance(child, Setup)]

    @property
    def stock_items(self) -> list[StockItem]:
        """Returns the document's stock items."""
        return [
            child for child in self.children if isinstance(child, StockItem)
        ]

    @property
    def content_items(self) -> list[DocItem]:
        """The document's parts and groups, excluding setup data."""
        return [
            child
            for child in self.children
            if isinstance(child, (WorkPiece, Group))
        ]

    def get_source_asset_by_uid(self, uid: str) -> SourceAsset | None:
        """
        Retrieves a SourceAsset from the document's registry by its UID.
        """
        return self.source_assets.get(uid)

    def to_dict(self) -> dict:
        """Serializes the document and its children to a dictionary."""
        result = {
            "uid": self.uid,
            "type": "doc",
            "schema_version": CURRENT_DOC_SCHEMA_VERSION,
            "active_setup_uid": self.active_setup_uid,
            "children": [child.to_dict() for child in self.children],
            "assets": [asset.to_dict() for asset in self.get_all_assets()],
            "job_counter": self._job_counter.to_dict(),
        }
        # Re-emit keys written by newer app versions so a save never
        # drops fields this version does not understand.
        result.update(self.extra)
        return result

    @property
    def job_counter(self) -> JobCounter:
        """The document's job counter."""
        return self._job_counter

    @job_counter.setter
    def job_counter(self, value: JobCounter) -> None:
        self._job_counter.changed.disconnect(self._on_job_counter_changed)
        self._job_counter = value
        value.changed.connect(self._on_job_counter_changed)
        self._on_job_counter_changed(value)

    def job_counter_copies(self, machine=None) -> int:
        """
        How many consecutive counter values one job uses.

        This is the highest variable offset of a workpiece that reads
        the counter plus one, or 0 if no workpiece and no G-code
        template reads it. When only G-code templates use the counter,
        every workpiece in the job counts.
        """
        readers = self._counter_readers(self.all_workpieces)
        if readers:
            return max(wp.variable_offset for wp in readers) + 1
        if machine is not None and _machine_uses_counter(machine):
            offsets = [wp.variable_offset for wp in self.all_workpieces]
            if offsets:
                return max(offsets) + 1
        return 0

    def _counter_readers(
        self, workpieces: Iterable[WorkPiece]
    ) -> list[WorkPiece]:
        """The workpieces whose geometry provider reads the counter."""
        names = self._job_counter.names
        readers = []
        for wp in workpieces:
            provider = wp.get_geometry_provider()
            if provider is None:
                continue
            if names & provider.variables_used():
                readers.append(wp)
        return readers

    def _on_job_counter_changed(self, sender: JobCounter) -> None:
        for wp in self._counter_readers(self.all_workpieces):
            wp.refresh_template_values()

    def _on_item_added_for_templates(
        self, sender: DocItem, *, origin: DocItem, parent_of_origin: DocItem
    ) -> None:
        if self._loading:
            return
        new_workpieces = workpieces_in(origin)
        keys = {_workpiece_key(wp) for wp in new_workpieces}
        added_keys = keys - self._known_workpiece_keys
        self._known_workpiece_keys.update(keys)
        self._number_new_counter_copies(new_workpieces, added_keys)

    def _number_new_counter_copies(
        self,
        new_workpieces: list[WorkPiece],
        added_keys: set[str],
    ) -> None:
        """
        Numbers a newly added copy automatically.

        A genuinely new workpiece whose provider reads the counter gets
        the next offset, so placing a second instance of a numbered
        sketch shows the next number without a manual step. Array copies
        already have their offset set by the array command. Workpieces
        re-added by undo or a move keep their offset.
        """
        new_readers = self._counter_readers(new_workpieces)
        if not new_readers:
            return
        new_ids = {id(wp) for wp in new_workpieces}
        existing = [
            wp
            for wp in self._counter_readers(self.all_workpieces)
            if id(wp) not in new_ids
        ]
        next_offset = (
            max(wp.variable_offset for wp in existing) + 1
            if existing
            else None
        )
        for wp in new_readers:
            if (
                _workpiece_key(wp) in added_keys
                and next_offset is not None
                and wp.variable_offset == 0
            ):
                wp.variable_offset = next_offset
            else:
                wp.refresh_template_values()

    def add_asset(
        self, asset: IAsset, index: int | None = None, silent: bool = False
    ):
        """
        Adds or updates an asset in the document's unified registry and
        maintains its order.
        """
        if not isinstance(asset, IAsset):
            raise TypeError("Only IAsset objects can be added.")
        if asset.uid in self.assets:
            return  # Asset already exists

        self.assets[asset.uid] = asset
        if index is None:
            self.asset_order.append(asset.uid)
        else:
            self.asset_order.insert(index, asset.uid)

        if not silent:
            self.updated.send(self)

    def remove_asset_by_uid(self, uid: str, silent: bool = False):
        """Removes an asset from the document by its UID."""
        if self.assets.pop(uid, None):
            try:
                self.asset_order.remove(uid)
            except ValueError:
                logger.warning(
                    f"Asset UID {uid} was in asset dict but not in order list."
                )
            if not silent:
                self.updated.send(self)

    def remove_asset(self, asset: "IAsset"):
        """Removes an asset from the document."""
        self.remove_asset_by_uid(asset.uid)

    def get_asset_by_uid(self, uid: str) -> IAsset | None:
        """Retrieves any asset from the document's registry by its UID."""
        return self.assets.get(uid)

    def set_asset_order(self, new_order_uids: list[str]):
        """Sets the canonical order for all assets."""
        if set(new_order_uids) != set(self.assets.keys()):
            raise ValueError(
                "New order list must contain all and only existing asset UIDs."
            )
        self.asset_order = new_order_uids
        self.updated.send(self)

    def get_all_assets(self) -> list[IAsset]:
        """Returns a unified list of all assets in the canonical order."""
        return [
            self.assets[uid] for uid in self.asset_order if uid in self.assets
        ]

    def get_assets_by_type(self, type_name: str) -> dict[str, IAsset]:
        """
        Returns a dictionary of all assets of a specific type.

        Args:
            type_name: The asset type name (e.g., "sketch", "stock", "source")

        Returns:
            Dictionary mapping UIDs to assets of the specified type.
        """
        return {
            uid: asset
            for uid, asset in self.assets.items()
            if asset.asset_type_name == type_name
        }

    @property
    def source_assets(self) -> dict[str, "SourceAsset"]:
        """
        Returns a dictionary of all SourceAssets for compatibility.
        NOTE: The order of this dictionary is not guaranteed.
        """
        return {
            uid: cast(SourceAsset, asset)
            for uid, asset in self.assets.items()
            if asset.asset_type_name == "source"
        }

    @property
    def stock_assets(self) -> dict[str, "StockAsset"]:
        """
        Returns a dictionary of all StockAssets for compatibility.
        NOTE: The order of this dictionary is not guaranteed.
        """
        from .stock_asset import StockAsset

        return {
            uid: cast(StockAsset, asset)
            for uid, asset in self.assets.items()
            if asset.asset_type_name == "stock"
        }

    @property
    def doc(self) -> "Doc":
        """The root Doc object is itself."""
        return self

    @property
    def workflows(self) -> list[Workflow]:
        """All workflows in run order."""
        return [
            child for child in self.children if isinstance(child, Workflow)
        ]

    def next_workflow_name(self, reserved: Iterable[str] = ()) -> str:
        """A "Workflow N" name no workflow uses yet.

        ``reserved`` names workflows a caller is about to add, so a
        batch of new workflows gets distinct names before any of them
        is in the document.
        """
        used = {workflow.name for workflow in self.workflows}
        used.update(reserved)
        number = len(self.workflows) + 1
        while True:
            name = _("Workflow {number}").format(number=number)
            if name not in used:
                return name
            number += 1

    def _bump_mutation_revision(self, *_args: object, **_kwargs: object):
        """Advance the mutation counter (connected to bubbling signals)."""
        self._mutation_revision += 1

    @property
    def mutation_revision(self) -> int:
        """Monotonic counter of document mutations.

        Incremented by every mutation the document bubbles. A consumer
        that reads the document from another thread captures this value
        first and compares it afterwards; an unchanged value means no
        edit landed during the read.
        """
        return self._mutation_revision

    @property
    def enabled_workflows(self) -> list[Workflow]:
        """All enabled workflows in run order."""
        return [workflow for workflow in self.workflows if workflow.enabled]

    @property
    def steps(self) -> list["Step"]:
        """All steps of all workflows, in run order."""
        return [step for workflow in self.workflows for step in workflow.steps]

    def color_uncolored_steps(self, *, replace_duplicates: bool = False):
        """Gives every step a color, telling the steps apart.

        Coloring at the document rather than per workflow is what makes
        distinctness possible: an import creates one workflow per source
        layer, so each workflow on its own sees only its single step and
        would pick the same first color.

        An uncolored step gets one. ``replace_duplicates`` also
        recolors a step whose color another step already uses, which is
        what an import wants: the source layer's color describes the
        operation, so two layers that name the same color are not a
        choice worth preserving.
        """
        used: set[str] = set()
        for step in self.steps:
            if not step.needs_workpieces:
                continue
            keep = step.color and (
                not replace_duplicates or step.color not in used
            )
            if not keep:
                # The setter, not a plain assignment: the tree and the
                # canvas read this through signals, so a silent write
                # would leave the rows showing the old color.
                step.set_color(pick_contrasting_color(used))
            if step.color:
                used.add(step.color)

    def workflows_in(
        self, setup_uids: Iterable[str] | None = None
    ) -> list[Workflow]:
        """The enabled workflows that use the given setups, in run order.

        ``None`` selects every workflow; used to scope a job to a subset
        of the document's setups.
        """
        if setup_uids is None:
            return self.enabled_workflows
        uids = set(setup_uids)
        return [
            workflow
            for workflow in self.workflows
            if workflow.enabled and workflow.setup_uid in uids
        ]

    @staticmethod
    def is_default_setup_name(name: str) -> bool:
        """
        Returns True for names produced by this document's auto-naming
        scheme, such as "Setup 1".

        Setups created by :meth:`Doc.__init__` are named this way. They
        were never manually renamed, so their names may be overwritten
        with imported setup names.
        """
        base = _("Setup")
        if name == base:
            return True
        if not name.startswith(base):
            return False
        return name[len(base) :].strip().isdigit()

    @property
    def has_rotary_setup(self) -> bool:
        """Whether any setup has rotary mode enabled.

        Doc-level fact used to skip the per-setup kinematic walk in
        :meth:`KinematicMapping.apply_to_job_ops` for flat jobs, since
        that walk forces a copy-on-write clone of the command array for
        every setup even when the callback does nothing.
        """
        return any(setup.rotary_enabled for setup in self.setups)

    @property
    def active_setup(self) -> Setup | None:
        """The setup the canvas and framing follow."""
        for setup in self.setups:
            if setup.uid == self.active_setup_uid:
                return setup
        return self.setups[0] if self.setups else None

    def set_active_setup(self, setup: Setup):
        """Makes *setup* the document's active setup."""
        if setup not in self.setups:
            return
        if self.active_setup_uid == setup.uid:
            return
        self.active_setup_uid = setup.uid
        self.updated.send(self)

    @property
    def frame_setup(self) -> Setup | None:
        """The setup to use for framing the machine."""
        return self.active_setup

    @property
    def all_workpieces(self) -> list[WorkPiece]:
        """
        Recursively finds and returns a flattened list of all WorkPiece
        objects contained within this document.
        """
        return self.get_descendants(of_type=WorkPiece)

    def add_workpiece(self, workpiece: WorkPiece):
        """Adds a workpiece to the document."""
        self.add_child(workpiece)

    def remove_workpiece(self, workpiece: WorkPiece):
        """Removes a workpiece from the document."""
        if workpiece.parent:
            workpiece.parent.remove_child(workpiece)

    def get_top_level_items(self) -> list["DocItem"]:
        """Returns the document's top-level parts and groups."""
        return list(self.content_items)

    def _on_workflow_per_step_transformer_changed(self, sender):
        """Special-case bubbling for a non-standard signal."""
        self.job_assembly_invalidated.send(self)

    def add_child(self, child: T, index: int | None = None) -> T:
        if isinstance(child, Workflow):
            child.per_step_transformer_changed.connect(
                self._on_workflow_per_step_transformer_changed
            )
        super().add_child(child, index)
        return child

    def remove_child(self, child: DocItem):
        if isinstance(child, Workflow):
            child.per_step_transformer_changed.disconnect(
                self._on_workflow_per_step_transformer_changed
            )
        super().remove_child(child)
        if isinstance(child, Setup) and child.uid == self.active_setup_uid:
            remaining = [setup for setup in self.setups if setup is not child]
            self.active_setup_uid = remaining[0].uid if remaining else None

    def set_children(self, new_children: Iterable[DocItem]):
        new_children_list = list(new_children)

        for workflow in self.workflows:
            workflow.per_step_transformer_changed.disconnect(
                self._on_workflow_per_step_transformer_changed
            )

        new_workflows = [
            c for c in new_children_list if isinstance(c, Workflow)
        ]
        for workflow in new_workflows:
            workflow.per_step_transformer_changed.connect(
                self._on_workflow_per_step_transformer_changed
            )
        super().set_children(new_children_list)
        if not any(
            setup.uid == self.active_setup_uid for setup in self.setups
        ):
            self.active_setup_uid = self.setups[0].uid if self.setups else None

    def add_setup(self, setup: Setup):
        """Adds a setup to the document."""
        self.add_child(setup, len(self.setups))

    def remove_setup(self, setup: Setup):
        """Removes a setup and points its workflows at a remaining setup."""
        if setup not in self.setups:
            return

        remaining = [item for item in self.setups if item is not setup]
        if remaining:
            replacement = remaining[0]
        else:
            replacement = Setup(_("Setup {}").format(len(self.setups)))
            self.add_setup(replacement)

        for workflow in self.workflows:
            if workflow.setup_uid == setup.uid:
                workflow.setup_uid = replacement.uid
        self.remove_child(setup)

    def set_setups(self, setups: list[Setup]):
        """Replaces the document's setups, keeping other items in order."""
        new_setups = list(setups)
        if not new_setups:
            raise ValueError("A document must have at least one setup.")

        insert_at = 0
        for child in self.children:
            if isinstance(child, Setup):
                break
            insert_at += 1

        others = [
            child for child in self.children if not isinstance(child, Setup)
        ]
        self.set_children(others[:insert_at] + new_setups + others[insert_at:])

        valid = {setup.uid for setup in new_setups}
        if self.active_setup_uid not in valid:
            self.active_setup_uid = new_setups[0].uid
        for workflow in self.workflows:
            if workflow.setup_uid not in valid:
                workflow.setup_uid = new_setups[0].uid

    def add_workflow(
        self, workflow: Workflow, setup: Setup | None = None
    ) -> Workflow:
        """Adds a workflow, defaulting it to a document setup."""
        if workflow.setup_uid is None:
            target = setup or (self.setups[0] if self.setups else None)
            if target is not None:
                workflow.setup_uid = target.uid
        self.add_child(workflow)
        return workflow

    def remove_workflow(self, workflow: Workflow):
        """Removes a workflow from the document."""
        self.remove_child(workflow)

    def reorder_workflows(self, new_order: list[Workflow]):
        """Reorders workflows while keeping every other item in place."""
        order = iter(new_order)
        children: list[DocItem] = []
        for child in self.children:
            if isinstance(child, Workflow):
                workflow = next(order, None)
                if workflow is not None:
                    children.append(workflow)
            else:
                children.append(child)
        self.set_children(children)

    def reorder_content_items(self, new_order: list[DocItem]):
        """Reorders parts and groups, keeping other items in place."""
        order = iter(new_order)
        children: list[DocItem] = []
        for child in self.children:
            if isinstance(child, (WorkPiece, Group)):
                item = next(order, None)
                if item is not None:
                    children.append(item)
            else:
                children.append(child)
        self.set_children(children)

    def has_workpiece(self):
        return bool(self.all_workpieces)

    def has_result(self) -> bool:
        """Whether any workflow could produce a job.

        This is the document-level answer to the same question the
        pipeline asks before running, and it delegates so the two can
        never disagree: enabled workflow, enabled step, and either a
        geometry-less step or one whose targets resolve.
        """
        return any(
            workflow.has_runnable_steps()
            for workflow in self.enabled_workflows
        )

    def get_laser_uid_for_step(self, step_uid: str) -> str | None:
        """
        Look up the laser_uid for a step by its UID.

        Args:
            step_uid: The unique identifier of the step.

        Returns:
            The selected_head_uid for the step, or None if not found.
        """
        for workflow in self.workflows:
            for step in workflow.steps:
                if step.uid == step_uid:
                    return step.selected_head_uid
        return None

    def get_workflow_uid_for_step(self, step_uid: str) -> str | None:
        """
        Look up the workflow uid for a step by its UID.

        Args:
            step_uid: The unique identifier of the step.

        Returns:
            The uid of the workflow containing the step, or None if
            not found.
        """
        for workflow in self.workflows:
            for step in workflow.steps:
                if step.uid == step_uid:
                    return workflow.uid
        return None

    @property
    def missing_image_edit_ops(self) -> set[str]:
        """Image edit op names used by workpieces but not registered."""
        missing: set[str] = set()
        for wp in self.all_workpieces:
            missing |= missing_image_edit_ops(wp.image_edits)
        return missing

    def adopt_legacy_image_edits(self) -> None:
        """
        Moves image edits that older files kept as step settings onto
        the document's workpieces. Steps hand them over only once, so
        this is safe to call after every load.
        """
        for workflow in self.workflows:
            for step in workflow.steps:
                edits = step.pop_legacy_image_edits()
                if edits:
                    _append_image_edits(self.all_workpieces, edits)

    @property
    def missing_step_types(self) -> set[str]:
        """Step type names referenced but not registered in step_registry.

        Reports the stored type name, not the display label: the label
        is translated, so it would name a different string in every
        language and could not be matched against what a user is asked
        to install.
        """
        from .step_registry import step_registry

        missing: set[str] = set()
        for workflow in self.workflows:
            for step in workflow.steps:
                name = type(step).__name__
                if step_registry.get(name) is None:
                    missing.add(step.original_step_type or name)
        return missing


def _append_image_edits(
    workpieces: Iterable[WorkPiece], edits: Sequence[ImageEditStep]
) -> None:
    for wp in workpieces:
        new = [e for e in edits if e not in wp.image_edits]
        if new:
            wp.image_edits = (*wp.image_edits, *new)


_COUNTER_PLACEHOLDERS = {"counter", "job.counter", "workpiece.counter"}


def _workpiece_key(workpiece: WorkPiece) -> str:
    """The stable uid a workpiece is tracked by."""
    return workpiece.uid


def _machine_uses_counter(machine: "Machine") -> bool:
    """Whether any G-code template of *machine* reads the counter."""
    templates: list[str] = []
    for macro in machine.macros.values():
        templates.extend(macro.code or ())
    for macro in machine.hookmacros.values():
        templates.extend(macro.code or ())
    dialect = machine.dialect
    if dialect is not None:
        templates.extend(dialect.preamble or ())
        templates.extend(dialect.postscript or ())
    return any(
        placeholder_names(line) & _COUNTER_PLACEHOLDERS
        for line in templates
        if line
    )
