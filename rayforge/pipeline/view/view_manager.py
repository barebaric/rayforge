from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from blinker import Signal

from ..artifact import (
    BaseArtifactHandle,
    WorkPieceArtifactHandle,
)
from ..artifact.workpiece_view import (
    RenderContext,
    WorkPieceViewArtifact,
    WorkPieceViewArtifactHandle,
)
from .view_compute import (
    calculate_render_dimensions,
    render_workpiece_view_in_process,
)

if TYPE_CHECKING:
    from ...core.step import Step
    from ...core.workpiece import WorkPiece
    from ...machine.models.machine import Machine
    from ...shared.tasker.task import Task
    from ..artifact.store import ArtifactStore
    from ..pipeline import Pipeline


logger = logging.getLogger(__name__)

MAX_CONCURRENT_VIEW_RENDERS = 3


@dataclass
class ViewEntry:
    """Holds state for a single view artifact."""

    bitmap: np.ndarray | None = None
    bbox_mm: tuple[float, float, float, float] | None = None
    workpiece_size_mm: tuple[float, float] | None = None
    handle: WorkPieceViewArtifactHandle | None = None
    render_context: RenderContext | None = None
    source_handle: WorkPieceArtifactHandle | None = None
    laser_uid: str | None = None
    workflow_uid: str | None = None


class ViewManager:
    """
    Manages view rendering for workpieces, decoupled from the data pipeline.

    The ViewManager is responsible for:
    - Maintaining the current RenderContext (from UI events like zoom/pan)
    - Tracking source WorkPieceArtifact handles it is displaying
    - Triggering rendering tasks when source data or render context changes
    - Managing view artifact lifecycle (retain/release handles)

    It indexes views by (workpiece_uid, step_uid) to support visualizing
    intermediate states of a workpiece across multiple steps.

    Shared Memory Lifecycle
    -----------------------
    The ViewManager retains handles for two purposes:

    1. Source artifact tracking: Handles in _source_artifact_handles are
       retained when stored and released in shutdown() or reconcile().

    2. Async task execution: Handles are retained before launching a task
       and released in the task's completion callback (e.g., when_done).

    Every retain() is paired with a release() to prevent memory leaks.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        artifact_store: ArtifactStore,
        machine: Machine | None,
    ):
        self._pipeline = pipeline
        self._store = artifact_store
        self._task_manager = pipeline.task_manager
        self._machine = machine
        self._current_view_context: RenderContext | None = None
        self._view_generation_id = 0
        self._is_shutdown = False
        self._render_semaphore = threading.Semaphore(
            MAX_CONCURRENT_VIEW_RENDERS
        )
        self._pending_render_queue: list[tuple[str, str]] = []
        self._pending_render_lock = threading.Lock()

        # Keys are (workpiece_uid, step_uid)
        self._source_artifact_handles: dict[
            tuple[str, str], WorkPieceArtifactHandle
        ] = {}
        self._view_entries: dict[tuple[str, str], ViewEntry] = {}

        # Stable task keys for view computation (deduplication/cancellation).
        self._view_task_keys: dict[tuple[str, str], str] = {}

        # Throttling state keyed by the composite key (workpiece_uid, step_uid)
        self._pending_updates: dict[tuple[str, str], bool] = {}
        self._last_update_time: dict[tuple[str, str], float] = {}
        self._throttle_timers: dict[tuple[str, str], threading.Timer] = {}

        self.view_artifact_created = Signal()
        self.view_artifact_updated = Signal()
        self.generation_finished = Signal()
        self.source_artifact_ready = Signal()

        self._connect_pipeline_signals()

    def _connect_pipeline_signals(self):
        """Connect to pipeline signals."""
        self._pipeline.workpiece_artifact_ready.connect(
            self.on_workpiece_artifact_ready
        )
        self._pipeline.workpiece_starting.connect(self.on_generation_starting)
        self._pipeline.step_assembly_starting.connect(
            self.on_workpiece_artifact_ready
        )
        if self._pipeline.doc:
            self._pipeline.doc.descendant_removed.connect(
                self._on_doc_item_removed
            )

    def _disconnect_pipeline_signals(self):
        """Disconnect from pipeline signals."""
        self._pipeline.workpiece_artifact_ready.disconnect(
            self.on_workpiece_artifact_ready
        )
        self._pipeline.workpiece_starting.disconnect(
            self.on_generation_starting
        )
        self._pipeline.step_assembly_starting.disconnect(
            self.on_workpiece_artifact_ready
        )
        if self._pipeline.doc:
            self._pipeline.doc.descendant_removed.disconnect(
                self._on_doc_item_removed
            )

    def _on_doc_item_removed(self, sender, *, origin, parent_of_origin):
        """Handle removal of workpieces and steps from the document."""
        from ...core.step import Step
        from ...core.workpiece import WorkPiece

        if isinstance(origin, WorkPiece):
            self._cleanup_views_for_workpiece(origin.uid)
        elif isinstance(origin, Step):
            self._cleanup_views_for_step(origin.uid)

    def _cleanup_views_for_workpiece(self, workpiece_uid: str):
        """Remove all view entries for a workpiece."""
        # Collect keys from both _view_entries and _source_artifact_handles
        all_keys = set(self._view_entries.keys()) | set(
            self._source_artifact_handles.keys()
        )
        keys_to_remove = [
            composite_id
            for composite_id in all_keys
            if composite_id[0] == workpiece_uid
        ]
        for composite_id in keys_to_remove:
            self._remove_view_entry(composite_id)

        if keys_to_remove:
            logger.debug(
                f"Cleaned up {len(keys_to_remove)} view entries for "
                f"workpiece {workpiece_uid}"
            )

    def _cleanup_views_for_step(self, step_uid: str):
        """Remove all view entries for a step."""
        # Collect keys from both _view_entries and _source_artifact_handles
        all_keys = set(self._view_entries.keys()) | set(
            self._source_artifact_handles.keys()
        )
        keys_to_remove = [
            composite_id
            for composite_id in all_keys
            if composite_id[1] == step_uid
        ]
        for composite_id in keys_to_remove:
            self._remove_view_entry(composite_id)

        if keys_to_remove:
            logger.debug(
                f"Cleaned up {len(keys_to_remove)} view entries for "
                f"step {step_uid}"
            )

    def _remove_view_entry(self, composite_id: tuple):
        """Remove a view entry and release its resources."""
        self._view_entries.pop(composite_id, None)

        source_handle = self._source_artifact_handles.pop(composite_id, None)
        if source_handle:
            self._store.release(source_handle)

        task_key = self._view_task_keys.pop(composite_id, None)
        if task_key:
            self._task_manager.cancel_task(task_key)

        timer = self._throttle_timers.pop(composite_id, None)
        if timer:
            timer.cancel()
        self._pending_updates.pop(composite_id, None)
        self._last_update_time.pop(composite_id, None)

    @property
    def current_view_context(self) -> RenderContext | None:
        """Returns the current render context."""
        return self._current_view_context

    @property
    def view_generation_id(self) -> int:
        """Returns the current view generation ID."""
        return self._view_generation_id

    @property
    def store(self) -> ArtifactStore:
        """Returns the artifact store."""
        return self._store

    def _get_task_key(self, workpiece_uid: str, step_uid: str) -> str:
        """
        Retrieves or creates a stable task key for managing tasks associated
        with a specific (workpiece, step) view.
        """
        composite_id = (workpiece_uid, step_uid)
        if composite_id not in self._view_task_keys:
            self._view_task_keys[composite_id] = str(uuid.uuid4())
        return self._view_task_keys[composite_id]

    def _is_view_stale(
        self,
        workpiece_uid: str,
        step_uid: str,
        new_context: RenderContext | None,
        source_handle: WorkPieceArtifactHandle | None,
        laser_uid: str | None = None,
        workflow_uid: str | None = None,
    ) -> bool:
        """Check if a view needs re-rendering."""
        composite_id = (workpiece_uid, step_uid)
        entry = self._view_entries.get(composite_id)

        if entry is None or entry.bitmap is None:
            logger.debug(f"_is_view_stale[{composite_id}]: no entry -> STALE")
            return True

        if new_context is not None:
            if entry.render_context is None:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: no context -> STALE"
                )
                return True
            if entry.render_context != new_context:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: context changed -> STALE"
                )
                return True

        if source_handle is not None:
            if entry.source_handle is None:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: no src handle -> STALE"
                )
                return True
            if entry.source_handle.key != source_handle.key:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: key changed -> STALE"
                )
                return True
            entry_gen_size = entry.source_handle.generation_size
            new_gen_size = source_handle.generation_size
            if entry_gen_size != new_gen_size:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: "
                    f"gen_size {entry_gen_size} -> {new_gen_size} -> STALE"
                )
                return True
            entry_src_dims = entry.source_handle.source_dimensions
            new_src_dims = source_handle.source_dimensions
            if entry_src_dims != new_src_dims:
                logger.debug(
                    f"_is_view_stale[{composite_id}]: "
                    f"src_dims {entry_src_dims} -> {new_src_dims} -> STALE"
                )
                return True

        if entry.laser_uid != laser_uid:
            logger.debug(
                f"_is_view_stale[{composite_id}]: laser_uid changed -> STALE"
            )
            return True

        if entry.workflow_uid != workflow_uid:
            logger.debug(
                f"_is_view_stale[{composite_id}]: "
                "workflow_uid changed -> STALE"
            )
            return True

        return False

    def update_render_context(
        self,
        context: RenderContext,
    ) -> None:
        """
        Updates the view context and triggers re-rendering for tracked
        workpieces if the context has changed significantly.

        Args:
            context: The new render context to apply.
        """
        if self._current_view_context == context:
            logger.debug("update_render_context: Context unchanged, skipping")
            return

        new_ppm = context.pixels_per_mm[0]

        logger.debug(
            f"update_render_context called with context "
            f"ppm={context.pixels_per_mm}, "
            f"show_travel_moves={context.show_travel_moves}"
        )

        self._current_view_context = context
        self._view_generation_id += 1

        # Re-render each view only if its rendered ppm differs from the
        # requested ppm by more than 25%. This avoids frequent re-renders
        # during small zoom adjustments.
        for key, entry in self._view_entries.items():
            old_ppm = 0.0
            old_show_travel = False
            if entry.render_context is not None:
                old_ppm = entry.render_context.pixels_per_mm[0]
                old_show_travel = entry.render_context.show_travel_moves

            ppm_changed = (
                old_ppm <= 0 or abs(new_ppm - old_ppm) / old_ppm > 0.25
            )
            travel_changed = old_show_travel != context.show_travel_moves
            logger.debug(
                f"update_render_context: key={key}, old_ppm={old_ppm:.2f}, "
                f"new_ppm={new_ppm:.2f}, ppm_changed={ppm_changed}, "
                f"travel_changed={travel_changed}"
            )
            if (
                ppm_changed
                or travel_changed
                or entry.render_context != context
            ):
                self.request_view_render(key[0], key[1])

    def _handles_represent_same_artifact(
        self,
        handle1: WorkPieceArtifactHandle | None,
        handle2: WorkPieceArtifactHandle | None,
    ) -> bool:
        """
        Check if two handles represent the same artifact.

        Two handles represent the same artifact if they point to the same
        shared memory (key), have the same generation_size, and the
        same source_dimensions.

        Returns True if both handles are None, or if they represent the
        same artifact.
        """
        if handle1 is None and handle2 is None:
            return True
        if handle1 is None or handle2 is None:
            return False
        return (
            handle1.key == handle2.key
            and handle1.generation_size == handle2.generation_size
            and handle1.source_dimensions == handle2.source_dimensions
        )

    def on_workpiece_artifact_ready(
        self,
        sender,
        *,
        step: Step,
        workpiece: WorkPiece,
        handle: BaseArtifactHandle,
        **kwargs,
    ) -> None:
        """
        Handler for the pipeline.workpiece_artifact_ready signal.

        This method manages the source artifact handles:
        - Releases any old handle for this workpiece (if not in use by tasks)
        - Retains the new handle
        - Triggers a view render

        If the handle represents the same artifact as the existing one
        (e.g., when step_assembly_starting is emitted during a
        position-only transform change), no signal is emitted to avoid
        unnecessary UI redraws.

        Args:
            sender: The signal sender.
            step: The step for which the artifact is ready.
            workpiece: The workpiece whose artifact is ready.
            handle: The artifact handle.
            **kwargs: Additional keyword arguments.
        """
        if self._is_shutdown:
            return

        doc = self._pipeline.doc
        if not doc:
            return

        workpiece_exists = any(
            wp.uid == workpiece.uid for wp in doc.all_workpieces
        )
        if not workpiece_exists:
            return

        step_exists = any(
            s.uid == step.uid
            for workflow in doc.workflows
            for s in workflow.steps
        )
        if not step_exists:
            return

        if not isinstance(handle, WorkPieceArtifactHandle):
            logger.warning(
                f"Expected WorkPieceArtifactHandle, got {type(handle)}"
            )
            return

        composite_id = (workpiece.uid, step.uid)

        old_handle = self._source_artifact_handles.get(composite_id)
        wp_handle = cast(WorkPieceArtifactHandle, handle)

        same_artifact = self._handles_represent_same_artifact(
            old_handle, wp_handle
        )

        logger.debug(
            f"on_workpiece_artifact_ready: composite_id={composite_id}, "
            f"old_handle={old_handle.key if old_handle else None}, "
            f"new_handle={wp_handle.key}, "
            f"same_artifact={same_artifact}"
        )

        if not same_artifact:
            if old_handle is not None:
                logger.debug(
                    f"Releasing old source artifact handle for {composite_id}"
                )
                self._store.release(old_handle)

            self._source_artifact_handles[composite_id] = wp_handle
            self._store.retain(wp_handle)
            logger.debug(
                f"Retained new source artifact handle for {composite_id}"
            )

            self.request_view_render(workpiece.uid, step_uid=step.uid)

            self.source_artifact_ready.send(
                self,
                step=step,
                workpiece=workpiece,
                handle=wp_handle,
            )
        else:
            laser_uid = doc.get_laser_uid_for_step(step.uid)
            workflow_uid = doc.get_workflow_uid_for_step(step.uid)
            entry = self._view_entries.get(composite_id)
            if entry and (
                entry.laser_uid != laser_uid
                or entry.workflow_uid != workflow_uid
            ):
                logger.debug(
                    f"Same artifact for {composite_id}, but "
                    f"laser/workflow uid changed -> requesting re-render"
                )
                self.request_view_render(workpiece.uid, step_uid=step.uid)
            else:
                logger.debug(
                    f"Same artifact already tracked for {composite_id}, "
                    "skipping signal emission"
                )

    def request_view_render(
        self,
        workpiece_uid: str,
        step_uid: str,
    ) -> None:
        """
        Requests an asynchronous render of a workpiece view for a specific
        step.

        Args:
            workpiece_uid: The unique identifier of the workpiece.
            step_uid: The unique identifier of the step (optional).
        """
        if self._current_view_context is None:
            logger.debug(
                f"Cannot render view for ({workpiece_uid}, {step_uid}): "
                "No render context set."
            )
            return

        if not self._render_semaphore.acquire(blocking=False):
            logger.debug(
                f"View render for ({workpiece_uid}, {step_uid}) "
                "queued: max concurrent renders reached."
            )
            with self._pending_render_lock:
                self._pending_render_queue.append((workpiece_uid, step_uid))
            return

        context = self._current_view_context
        view_id = self._view_generation_id

        task_key = self._get_task_key(workpiece_uid, step_uid)

        source_handle = self._source_artifact_handles.get(
            (workpiece_uid, step_uid)
        )
        if source_handle is None:
            self._render_semaphore.release()
            logger.warning(
                f"Cannot render view for ({workpiece_uid}, {step_uid}): "
                "No source artifact handle tracked."
            )
            return

        self._request_view_render_internal(
            task_key,
            context,
            view_id,
            source_handle,
            step_uid,
            workpiece_uid,
        )

    def _request_view_render_internal(
        self,
        key: str,
        context: RenderContext,
        view_id: int,
        source_handle: WorkPieceArtifactHandle,
        step_uid: str,
        workpiece_uid: str,
        drain: bool = True,
    ):
        """
        Internal method to request a view render.

        Args:
            key: The task key for the workpiece view.
            context: The render context to use.
            view_id: The view generation ID for this render.
            source_handle: The source WorkPieceArtifact handle.
            step_uid: The unique identifier of the step (optional).
            workpiece_uid: The unique identifier of the workpiece.
            drain: Whether to continue draining the pending render queue
                after the request completes.
        """
        logger.debug(
            f"_request_view_render_internal: workpiece_uid={workpiece_uid}, "
            f"step_uid={step_uid}, source_handle={source_handle.key}"
        )

        doc = self._pipeline.doc
        laser_uid = doc.get_laser_uid_for_step(step_uid) if doc else None
        workflow_uid = doc.get_workflow_uid_for_step(step_uid) if doc else None

        if not self._is_view_stale(
            workpiece_uid,
            step_uid,
            context,
            source_handle,
            laser_uid,
            workflow_uid,
        ):
            logger.debug(f"View for ({workpiece_uid}, {step_uid}) is valid.")
            self._render_semaphore.release()
            if drain:
                self._drain_pending_render_queue()
            return

        self._current_view_context = context

        task = self._task_manager.get_task(key)
        if task and not task.is_final():
            logger.debug(
                f"[{key}] View render already in progress. Cancelling."
            )
            self._task_manager.cancel_task(key)

        composite_id = (workpiece_uid, step_uid)
        entry = self._view_entries.get(composite_id)
        if entry is None:
            entry = ViewEntry()
            self._view_entries[composite_id] = entry
        entry.render_context = context
        entry.source_handle = source_handle
        entry.laser_uid = laser_uid
        entry.workflow_uid = workflow_uid

        # Retain source handle for the duration of this task
        self._store.retain(source_handle)
        task_source_handle = source_handle

        # Load the artifact before the thread starts so the thread is
        # pure computation — no store access.
        artifact = self._store.get(source_handle)

        def when_done_callback(task: Task):
            logger.debug(
                f"[{key}] when_done_callback called, "
                f"task_status={task.get_status()}"
            )
            self._render_semaphore.release()
            self._drain_pending_render_queue()
            if task.get_status() == "canceled":
                logger.debug(
                    f"[{key}] Task was cancelled, skipping "
                    "_on_render_complete signal."
                )
            elif task.result() is not None:
                bitmap, bbox_mm, workpiece_size_mm = task.result()
                entry.bitmap = bitmap
                entry.bbox_mm = bbox_mm
                entry.workpiece_size_mm = workpiece_size_mm
                self._on_render_complete(
                    task, key, view_id, workpiece_uid, step_uid
                )
            else:
                # Task completed but returned nothing — clear stale view.
                entry.bitmap = None
                entry.bbox_mm = None
                entry.workpiece_size_mm = None
            self._store.release(task_source_handle)

        self._task_manager.run_thread(
            render_workpiece_view_in_process,
            artifact,
            context,
            laser_uid,
            workflow_uid,
            key=key,
            when_done=when_done_callback,
        )

    def _drain_pending_render_queue(self):
        """Process queued render requests now that a slot is available."""
        while True:
            with self._pending_render_lock:
                if not self._pending_render_queue:
                    return
                workpiece_uid, step_uid = self._pending_render_queue.pop(0)

            if not self._render_semaphore.acquire(blocking=False):
                with self._pending_render_lock:
                    self._pending_render_queue.insert(
                        0, (workpiece_uid, step_uid)
                    )
                return

            context = self._current_view_context
            if context is None:
                self._render_semaphore.release()
                return

            view_id = self._view_generation_id
            task_key = self._get_task_key(workpiece_uid, step_uid)
            source_handle = self._source_artifact_handles.get(
                (workpiece_uid, step_uid)
            )
            if source_handle is None:
                self._render_semaphore.release()
                continue

            self._request_view_render_internal(
                task_key,
                context,
                view_id,
                source_handle,
                step_uid,
                workpiece_uid,
                drain=False,
            )

    def shutdown(self):
        """Cancels any active rendering tasks and releases held handles."""
        logger.debug("ViewManager shutting down.")
        self._is_shutdown = True

        self._disconnect_pipeline_signals()

        # Cancel all managed tasks
        for key in self._view_task_keys.values():
            self._task_manager.cancel_task(key)
        self._view_task_keys.clear()

        for entry in self._view_entries.values():
            if entry.handle is not None:
                self._store.release(entry.handle)
        self._view_entries.clear()

        for timer in self._throttle_timers.values():
            if timer:
                timer.cancel()
        self._throttle_timers.clear()
        self._pending_updates.clear()
        self._pending_render_queue.clear()
        self._last_update_time.clear()

        for handle in self._source_artifact_handles.values():
            self._store.release(handle)
        self._source_artifact_handles.clear()

    def _send_view_artifact_created_signals(
        self,
        step_uid: str,
        workpiece_uid: str,
        handle: WorkPieceViewArtifactHandle,
    ):
        """Sends signals when a view artifact is created."""
        logger.debug(
            f"_send_view_artifact_created_signals: step_uid={step_uid}, "
            f"workpiece_uid={workpiece_uid}"
        )
        self.view_artifact_created.send(
            self,
            step_uid=step_uid,
            workpiece_uid=workpiece_uid,
            handle=handle,
        )

    def _on_render_complete(
        self,
        task: Task,
        key: str,
        view_id: int,
        workpiece_uid: str,
        step_uid: str,
    ):
        """Callback for when a rendering task finishes."""
        self.generation_finished.send(
            self,
            key=key,
            workpiece_uid=workpiece_uid,
            step_uid=step_uid,
        )

    def _cancel_pending_throttled_update(self, composite_id: tuple[str, str]):
        """Cancels any pending throttled update for the given composite."""
        self._pending_updates.pop(composite_id, None)
        timer = self._throttle_timers.pop(composite_id, None)
        if timer:
            timer.cancel()

    def allocate_live_buffer(
        self,
        workpiece: WorkPiece,
        step_uid: str,
        view_id: int,
        generation_id: int,
        context: RenderContext,
    ) -> None:
        """
        Allocates a new blank view artifact based on the workpiece size and
        registers it as the live buffer for this generation.
        """
        workpiece_uid = workpiece.uid
        composite_id = (workpiece_uid, step_uid)

        w_mm, h_mm = workpiece.size
        bbox = (0.0, 0.0, w_mm, h_mm)

        dims = calculate_render_dimensions(bbox, context)
        if dims is None:
            return

        width_px, height_px, _, _ = dims
        logger.debug(
            f"[{composite_id}] Allocating live buffer: "
            f"{width_px}x{height_px} px"
        )

        try:
            bitmap = np.zeros(shape=(height_px, width_px, 4), dtype=np.uint8)
            view_artifact = WorkPieceViewArtifact(
                bitmap_data=bitmap,
                bbox_mm=bbox,
                workpiece_size_mm=(w_mm, h_mm),
                generation_id=generation_id,
            )

            handle = self._store.put(view_artifact, creator_tag="view_live")
            view_handle = cast(WorkPieceViewArtifactHandle, handle)

            entry = self._view_entries.get(composite_id)
            if entry is None:
                entry = ViewEntry()
                self._view_entries[composite_id] = entry
            if entry.handle is not None:
                self._store.release(entry.handle)
            self._cancel_pending_throttled_update(composite_id)
            entry.bitmap = bitmap
            entry.bbox_mm = bbox
            entry.workpiece_size_mm = (w_mm, h_mm)
            entry.handle = view_handle
            entry.render_context = context
            entry.source_handle = None
            entry.laser_uid = None
            entry.workflow_uid = None

            self._send_view_artifact_created_signals(
                step_uid, workpiece_uid, view_handle
            )

        except Exception:
            logger.exception(
                f"[{composite_id}] Failed to allocate live buffer"
            )

    def on_generation_starting(
        self,
        sender,
        *,
        step: Step,
        workpiece: WorkPiece,
        generation_id: int,
    ):
        """
        Called when workpiece generation starts.
        Pre-allocates the view buffer to enable progressive rendering.
        """
        composite_id = (workpiece.uid, step.uid)
        entry = self._view_entries.get(composite_id)
        existing_handle = entry.handle if entry else None

        task_key = self._get_task_key(workpiece.uid, step.uid)
        task = self._task_manager.get_task(task_key)
        if task and not task.is_final():
            self._task_manager.cancel_task(task_key)

        context = self._current_view_context
        if not context:
            return

        need_new_buffer = False
        if (
            existing_handle is None
            or entry is not None
            and entry.render_context != context
        ):
            need_new_buffer = True
        else:
            w_mm, h_mm = workpiece.size
            if existing_handle.workpiece_size_mm != (w_mm, h_mm):
                need_new_buffer = True

        if need_new_buffer:
            # Invalidate the old view bitmap so the canvas doesn't
            # display stale content at the wrong size while the new
            # generation is being computed.
            if entry is not None:
                entry.bitmap = None
                entry.bbox_mm = None
                entry.workpiece_size_mm = None
            self.allocate_live_buffer(
                workpiece=workpiece,
                step_uid=step.uid,
                view_id=self._view_generation_id,
                generation_id=self._view_generation_id,
                context=context,
            )

    def get_view_handle(
        self, workpiece_uid: str, step_uid: str
    ) -> WorkPieceViewArtifactHandle | None:
        """Get the view handle for a specific workpiece and step."""
        composite_id = (workpiece_uid, step_uid)
        entry = self._view_entries.get(composite_id)
        return entry.handle if entry else None

    def get_view_bitmap(
        self, workpiece_uid: str, step_uid: str
    ) -> (
        tuple[
            np.ndarray, tuple[float, float, float, float], tuple[float, float]
        ]
        | None
    ):
        """Get the view bitmap for a specific workpiece and step.

        Returns ``(bitmap, bbox_mm, workpiece_size_mm)`` or ``None``
        if no view is available.
        """
        composite_id = (workpiece_uid, step_uid)
        entry = self._view_entries.get(composite_id)
        if entry is None or entry.bitmap is None:
            return None
        if entry.bbox_mm is None or entry.workpiece_size_mm is None:
            return None
        return entry.bitmap, entry.bbox_mm, entry.workpiece_size_mm
