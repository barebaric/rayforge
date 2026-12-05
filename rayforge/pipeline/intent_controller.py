"""
Intent controller for the raygeo-backed pipeline.

The :class:`IntentController` listens to the same Doc signals that
:class:`~rayforge.pipeline.pipeline.Pipeline` already listens to
(``descendant_updated``, ``descendant_transform_changed``,
``descendant_added``, ``descendant_removed``, ``job_assembly_invalidated``)
and rebuilds a raygeo :class:`Intent` whenever the document changes.

On each debounced rebuild:

1. :class:`~rayforge.pipeline.intent_builder.IntentBuilder` is called
   to produce a fresh list of :class:`NodeRequest` objects from the
   current :class:`Doc`.
2. The new list is wrapped into a raygeo :class:`Intent` via
   :func:`create_intent_from_nodes`.
3. :meth:`Intent.update` diffs the previous intent against the new one
   using the ``version_token`` values and evicts any stale cache entries
   on the shared :class:`~raygeo.pipeline.execute.Pipeline`.
4. The new intent is executed via :func:`run_intent`; the
   ``on_completed`` callback performs the epoch filter (discarding
   results whose ``generation_id`` is older than the controller's
   current generation) and then marshals a DOM reattachment back to the
   application main thread via the shared task manager.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    runtime_checkable,
)

from blinker import Signal
from raygeo.cnc.execution.intent import (
    Intent,
    create_intent_from_nodes,
    run_intent,
)
from raygeo.pipeline.execute import Pipeline as RaygeoPipeline
from raygeo.pipeline.request import NodeRequest

from .intent.keys import (
    JOB_ENCODE_KEY,
    JOB_KEY,
    key_kind,
    parse_command_key,
    parse_step_key,
    parse_stock_key,
    parse_workpiece_key,
)
from .intent.validation import (
    PipelineConfigurationError,
    UnavailableDriverError,
)
from .intent_builder import IntentBuilder
from .status_messages import status_message_for_key

if TYPE_CHECKING:
    from ..core.doc import Doc
    from ..core.item import DocItem
    from ..core.setup import Setup
    from ..core.step import Step
    from ..core.stock import StockItem
    from ..core.workpiece import WorkPiece
    from ..machine.models.machine import Machine

from raygeo.pipeline.completed import ErrorKind
from raygeo.pipeline.execute import PipelineCancelled

logger = logging.getLogger(__name__)


# Debounce window for signal-driven intent rebuilds (milliseconds).
REBUILD_DEBOUNCE_MS = 200

# Upper bound on node keys kept in the active-progress window.
MAX_ACTIVE_PROGRESS_KEYS = 8

# How many active statuses are shown before collapsing into (+N more).
ACTIVE_PROGRESS_DISPLAY_LIMIT = 3


@runtime_checkable
class _DelayedScheduler(Protocol):
    """The subset of :class:`TaskManager` the controller depends on.

    Decoupling from the concrete :class:`TaskManager` lets tests supply
    a minimal fake without needing the asyncio loop / worker pool the
    real one wires up.
    """

    def schedule_delayed_on_main_thread(
        self,
        delay_ms: int,
        callback: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...

    def schedule_on_main_thread(
        self,
        callback: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> Any: ...

    def run_thread(
        self,
        func: Callable[..., Any],
        *args: Any,
        key: Any | None = None,
        when_done: Callable[[Any], None] | None = None,
        **kwargs: Any,
    ) -> Any: ...


class IntentController:
    """
    Owns a raygeo :class:`Intent` and the surrounding rebuild lifecycle.

    Collaborator of :class:`~rayforge.pipeline.pipeline.Pipeline`, which
    owns one instance and is the only in-package caller. It listens to
    the document and machine signals, debounces them, builds an intent
    from the document, executes it, and reports completed outputs back
    to the facade.
    """

    def __init__(
        self,
        doc: Doc | None,
        task_manager: _DelayedScheduler,
        machine: Machine | None = None,
        raygeo_pipeline: RaygeoPipeline | None = None,
    ):
        self._doc: Doc | None = doc
        self._task_manager = task_manager
        self._machine = machine
        # One-shot scope for the next rebuild (multi-setup send
        # flow). Consumed by the rebuild that starts next, so the
        # live preview returns to the whole document afterwards.
        self._next_rebuild_setup_uids: frozenset[str] | None = None
        self._raygeo_pipeline: RaygeoPipeline = (
            raygeo_pipeline or RaygeoPipeline()
        )
        self._intent: Intent | None = None
        self._generation_id: int = 0
        self._rebuild_timer: Any | None = None
        self._rebuilding: bool = False
        self._rebuild_pending: bool = False
        self._rebuild_task: Any | None = None
        # Generation of the most recently settled rebuild chain. A
        # ``rebuild_finished`` callback may still be queued on the main
        # thread when a new rebuild starts, so this lets job generation
        # waiters tell stale settle events from their own chain.
        self._settled_generation: int = -1
        self._pause_count: int = 0
        self._auto_rebuild: bool = True
        self._data_stale_flag: bool = False
        # A force recalculation drops the raygeo cache before building.
        # Deferred to the worker so an in-flight rebuild cannot refill
        # it after the caller asked for a cold start.
        self._clear_cache_on_rebuild: bool = False
        # Node keys currently reported as active by ``on_batch_progress``
        # mapped to their translated status message, in first-seen order.
        # Completed nodes are removed via the ``\t{key}`` completion
        # payload so a few parallel tasks can be shown at once.
        self._active_progress: dict[str, str] = {}
        # Flat map from node key back to the originating :class:`DocItem`
        # for DOM reattachment.  Rebuilt on every successful
        # ``IntentBuilder.build`` call.
        self._key_to_item: dict[str, DocItem] = {}
        self._workpieces_by_uid: dict[str, WorkPiece] = {}
        self._steps_by_uid: dict[str, Step] = {}
        self._stock_items_by_uid: dict[str, StockItem] = {}
        self._setups_by_uid: dict[str, Setup] = {}
        # Job aggregate output per generation, so the encode completion
        # can be paired with the aggregate from the same run instead of
        # whatever the facade happens to hold.
        self._job_aggregates: dict[int, Any] = {}

        # Signals for notifying the UI of generation progress.
        self.workpiece_artifact_ready = Signal()
        self.job_aggregate_ready = Signal()
        self.job_generation_finished = Signal()
        self.job_time_updated = Signal()
        self.material_state_ready = Signal()
        self.progress_changed = Signal()
        self.rebuild_started = Signal()
        self.rebuild_finished = Signal()
        self.data_stale = Signal()
        self.pipeline_error = Signal()
        self.pipeline_warnings = Signal()

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def raygeo_pipeline(self) -> RaygeoPipeline:
        return self._raygeo_pipeline

    @property
    def intent(self) -> Intent | None:
        return self._intent

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def settled_generation(self) -> int:
        """Generation of the most recently settled rebuild chain.

        Stale ``rebuild_finished`` events can arrive after a newer
        rebuild has started; comparing this against the generation at
        request time identifies events from earlier chains.
        """
        return self._settled_generation

    @property
    def is_paused(self) -> bool:
        return self._pause_count > 0

    @property
    def is_rebuild_pending(self) -> bool:
        return self._rebuild_timer is not None or self._rebuilding

    @property
    def is_data_stale(self) -> bool:
        return self._data_stale_flag

    @property
    def auto_rebuild(self) -> bool:
        return self._auto_rebuild

    @auto_rebuild.setter
    def auto_rebuild(self, value: bool) -> None:
        if self._auto_rebuild == value:
            return
        self._auto_rebuild = value
        if value and self._data_stale_flag:
            self._data_stale_flag = False
            self.request_rebuild()

    def pause(self) -> None:
        self._pause_count += 1

    def resume(self) -> None:
        if self._pause_count == 0:
            return
        self._pause_count -= 1
        if self._pause_count == 0 and self._data_stale_flag:
            self._data_stale_flag = False
            if self._auto_rebuild:
                self.request_rebuild()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """Connect to the document's bubbled signals."""
        if self._doc is None:
            return
        doc = self._doc
        doc.descendant_updated.connect(self._on_doc_changed)
        doc.descendant_transform_changed.connect(self._on_doc_changed)
        doc.descendant_added.connect(self._on_doc_changed)
        doc.descendant_removed.connect(self._on_doc_changed)
        doc.job_assembly_invalidated.connect(self._on_doc_changed)

    def disconnect(self) -> None:
        """Disconnect from the document's signals."""
        if self._doc is None:
            return
        doc = self._doc
        doc.descendant_updated.disconnect(self._on_doc_changed)
        doc.descendant_transform_changed.disconnect(self._on_doc_changed)
        doc.descendant_added.disconnect(self._on_doc_changed)
        doc.descendant_removed.disconnect(self._on_doc_changed)
        doc.job_assembly_invalidated.disconnect(self._on_doc_changed)

    # ------------------------------------------------------------------
    # Signal handling (debounced)
    # ------------------------------------------------------------------

    def _on_doc_changed(self, *args: Any, **kwargs: Any) -> None:
        """Trigger a debounced intent rebuild on any doc change."""
        if self._pause_count > 0 or not self._auto_rebuild:
            if not self._data_stale_flag:
                self._data_stale_flag = True
                self.data_stale.send(self)
            return
        self.request_rebuild()

    def set_doc(self, doc: Doc | None) -> None:
        """Replace the document and trigger a rebuild.

        Preserves the existing :class:`RaygeoPipeline` and
        :class:`~raygeo.Intent` so cache entries survive the doc
        swap.
        """
        self.disconnect()
        self._doc = doc
        if doc is not None:
            self.connect()
        self.force_rebuild()

    def set_machine(self, machine: Machine | None) -> None:
        """Replace the machine and trigger a rebuild.

        Preserves the existing :class:`RaygeoPipeline` and
        :class:`~raygeo.Intent` so cache entries survive the machine
        swap.
        """
        self._machine = machine
        self.force_rebuild()

    def force_rebuild(
        self,
        setup_uids: frozenset[str] | None = None,
        clear_cache: bool = False,
    ) -> None:
        """Cancel any pending debounce and rebuild immediately.

        If a rebuild is already running on the background thread, the
        in-flight run is signalled to cancel so the next generation
        starts as soon as possible. An explicit rebuild also clears any
        pending stale state, as the fresh result will replace it.

        When *setup_uids* is given, only that rebuild scopes the
        intent to those setups' workflows (used to run a subset of a
        multi-setup document); the scope is consumed by the rebuild so
        the next one covers the whole document again.

        When *clear_cache* is set, the raygeo cache is dropped as part
        of the rebuild. The drop is deferred to the worker rather than
        done here: a rebuild that is already running would otherwise
        refill the cache after the call returned, and an intent update
        would find every token unchanged and hand back the cached
        result the caller is trying to discard.
        """
        self._next_rebuild_setup_uids = (
            frozenset(setup_uids) if setup_uids is not None else None
        )
        self._clear_cache_on_rebuild = (
            self._clear_cache_on_rebuild or clear_cache
        )
        self._data_stale_flag = False
        if self._rebuild_timer is not None:
            self._rebuild_timer.cancel()
            self._rebuild_timer = None
        if self._rebuilding:
            self._rebuild_pending = True
            if self._intent is not None:
                self._intent.cancel()
            return
        self._rebuild()

    def has_pending_debounce(self) -> bool:
        """True if a debounced rebuild is armed but not yet started."""
        return self._rebuild_timer is not None and not self._rebuilding

    def flush_pending_debounce(self) -> None:
        """Immediately runs a pending debounced rebuild, if any.

        Waiting for the debounce timer to expire is not enough for
        callers that need a guaranteed-idle pipeline: the timer lives
        on the task manager loop and its rebuild may otherwise start
        after the caller has already observed an idle state.
        """
        if self.has_pending_debounce():
            self.force_rebuild()

    async def wait_until_idle(self, timeout: float = 10.0) -> None:
        """Waits until no rebuild is pending, armed, or running.

        Main-thread callbacks queued by a finishing rebuild may still
        arm a new debounce timer, so after the pipeline goes quiet one
        debounce period is waited out and the check repeated before
        returning. When this coroutine returns, no rebuild will start
        on its own.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        debounce = REBUILD_DEBOUNCE_MS / 1000.0
        while True:
            self.flush_pending_debounce()
            while self.is_rebuild_pending:
                if loop.time() >= deadline:
                    raise TimeoutError("Pipeline did not become idle in time.")
                await asyncio.sleep(0.005)
            if loop.time() >= deadline:
                raise TimeoutError("Pipeline did not become idle in time.")
            await asyncio.sleep(debounce)
            if not self.is_rebuild_pending:
                return

    def request_rebuild(self) -> None:
        """Schedule a rebuild after the debounce window.

        The debounce coalesces a burst of changes into one build: a
        slider drag emits one ``updated`` per tick but must produce a
        single rebuild. Callers that cannot wait use
        :meth:`force_rebuild` instead, and callers that must observe the
        result use :meth:`wait_until_idle`.
        """
        if self._rebuild_timer is not None:
            self._rebuild_timer.cancel()
        if self._rebuilding:
            self._rebuild_pending = True
            if self._intent is not None:
                self._intent.cancel()
            return
        self._rebuild_timer = (
            self._task_manager.schedule_delayed_on_main_thread(
                REBUILD_DEBOUNCE_MS,
                self._rebuild,
            )
        )

    def _rebuild(self) -> None:
        """Build a fresh intent from the doc and execute it.

        The heavy work (intent construction including raster rendering,
        and pipeline execution) runs on a background thread via the
        task manager so the GTK main loop stays responsive.
        ``rebuild_started`` fires before the thread starts;
        ``rebuild_finished`` fires on the main thread after the thread
        completes.
        """
        if self._rebuilding:
            return
        self._rebuild_timer = None
        setup_uids = self._next_rebuild_setup_uids
        self._next_rebuild_setup_uids = None
        clear_cache = self._clear_cache_on_rebuild
        self._clear_cache_on_rebuild = False
        self._generation_id += 1
        self._rebuilding = True
        self._active_progress = {}
        gen = self._generation_id
        self.rebuild_started.send(self)

        def _worker() -> None:
            doc = self._doc
            if doc is None or self._machine is None:
                return
            if clear_cache:
                self._raygeo_pipeline.clear_cache()
            builder = IntentBuilder(
                machine=self._machine,
                generation_id=gen,
                loop=getattr(self._task_manager, "loop", None),
            )
            # The build walks the document while the main thread may
            # still be editing it. Capture the revision first and verify
            # it after: a changed value means the build read a document
            # that was being mutated underneath it, so its output cannot
            # be trusted as one coherent snapshot.
            start_revision = doc.mutation_revision
            try:
                nodes = builder.build(doc, setup_uids=setup_uids)
            except UnavailableDriverError as exc:
                # The main window's machine warning banner names the
                # missing driver; a notification on every rebuild would
                # only flood the user with duplicates.
                logger.warning("Driver unavailable: %s", exc)
                self._install_empty_intent()
                return
            except PipelineConfigurationError as exc:
                logger.warning("Invalid machine configuration: %s", exc)
                self._install_empty_intent()
                self._task_manager.schedule_on_main_thread(
                    self._emit_configuration_error, str(exc)
                )
                return
            except Exception:
                # An unexpected build error must still complete anyone
                # waiting for job generation, or job sending wedges.
                logger.exception("Intent build failed")
                self._task_manager.schedule_on_main_thread(
                    self._emit_job_generation_failed
                )
                return
            if doc.mutation_revision != start_revision:
                logger.info(
                    "Discarding intent built from a mutating document "
                    "(revision %s -> %s); a rebuild is already armed",
                    start_revision,
                    doc.mutation_revision,
                )
                # Normally the edit that changed the revision also set
                # _rebuild_pending, but the two are observed from
                # different threads. Arming it here makes the retry
                # unconditional so a torn build can never leave the
                # pipeline settled on a stale intent.
                self._rebuild_pending = True
                return
            try:
                self._refresh_key_to_item_map(nodes)
                new_intent = create_intent_from_nodes(nodes)
                if self._intent is None:
                    self._intent = new_intent
                else:
                    self._intent.update(
                        new_intent, pipeline=self._raygeo_pipeline
                    )
                if nodes:
                    run_intent(
                        self._intent,
                        on_completed=self._on_completed,
                        on_batch_progress=self._on_batch_progress,
                        pipeline=self._raygeo_pipeline,
                    )
            except PipelineCancelled:
                # Cancellation is expected during rapid rebuilds.
                logger.info("Intent execution cancelled")
            except Exception:
                logger.exception("Intent execution failed")
                self._task_manager.schedule_on_main_thread(
                    self._emit_job_generation_failed
                )

        def _on_done(_task: Any) -> None:
            self._rebuild_task = None
            self._rebuilding = False
            if self._rebuild_pending:
                self._rebuild_pending = False
                self._rebuild()
            else:
                self._task_manager.schedule_on_main_thread(
                    self._emit_rebuild_finished, gen
                )

        self._rebuild_task = self._task_manager.run_thread(
            _worker, when_done=_on_done, key="intent-rebuild"
        )

    def _install_empty_intent(self) -> None:
        """Replace the intent so an invalid configuration produces no
        job, without discarding the pipeline object the UI holds."""
        self._refresh_key_to_item_map([])
        empty_intent = create_intent_from_nodes([])
        if self._intent is None:
            self._intent = empty_intent
        else:
            self._intent.update(empty_intent, pipeline=self._raygeo_pipeline)

    def _emit_job_generation_failed(self, message: str | None = None) -> None:
        """
        Completes job-generation waiters after an unexpected failure.

        Without this, anyone awaiting ``job_generation_finished``
        (e.g. ``generate_job_artifact_async``) would block forever,
        wedging all future send attempts behind the stuck job guard.
        """
        self.job_generation_finished.send(
            self, handle=None, task_status="failed", message=message
        )

    def _report_job_encode_failure(self, message: str) -> None:
        """Report an encode failure to the user and to job waiters.

        Runs on the main thread. The pipeline records the failure, the
        job request in flight fails with the real message, and the
        error is shown rather than only logged.
        """
        self._emit_configuration_error(message)
        self._emit_job_generation_failed(message)

    def _emit_rebuild_finished(self, generation_id: int) -> None:
        """Emit ``rebuild_finished`` on the main thread."""
        self._settled_generation = max(self._settled_generation, generation_id)
        self.rebuild_finished.send(self)

    def _emit_pipeline_error(self, error_kind: ErrorKind) -> None:
        """Emit ``pipeline_error`` on the main thread."""
        self.pipeline_error.send(self, error_kind=error_kind)

    def _emit_configuration_error(self, message: str) -> None:
        """Emit a user-actionable configuration error on the main
        thread."""
        self.pipeline_error.send(self, message=message)

    def _emit_pipeline_warnings(self, warnings: list) -> None:
        """Emit ``pipeline_warnings`` on the main thread."""
        self.pipeline_warnings.send(self, warnings=warnings)

    # ------------------------------------------------------------------
    # on_completed → epoch filter → DOM reattachment via main-thread
    # schedule
    # ------------------------------------------------------------------

    def _on_completed(self, node: Any) -> None:
        """
        raygeo ``on_completed`` callback.

        Invoked on a rayon worker thread with the GIL held.  We check
        the node's ``generation_id`` against the controller's current
        generation (epoch filter) and, if still current, schedule a
        DOM reattachment onto the application main thread via the
        shared task manager.
        """
        gen = node.generation_id
        if gen < self._generation_id:
            logger.debug(
                "Discarding superseded result for %s (gen %s < %s)",
                node.key,
                gen,
                self._generation_id,
            )
            return
        if node.error is not None:
            kind = node.error_kind
            if kind == ErrorKind.CANCELLED:
                logger.debug("Node %s was cancelled", node.key)
                return
            if kind == ErrorKind.UPSTREAM_FAILED:
                logger.debug("Node %s: upstream failed", node.key)
                return
            if kind == ErrorKind.CACHE_BUDGET_EXCEEDED:
                logger.error("Node %s failed: %s", node.key, node.error)
                self._task_manager.schedule_on_main_thread(
                    self._emit_pipeline_error, kind
                )
                return
            # Any other failure of the encode node means this rebuild
            # can never produce a job. Report it as a finished job so
            # callers awaiting a job artifact fail with the real
            # message, and surface it to the user instead of leaving
            # the failure visible only in the log.
            if node.key == "job:encode":
                logger.error("Node %s failed: %s", node.key, node.error)
                message = str(node.error)
                self._task_manager.schedule_on_main_thread(
                    self._report_job_encode_failure, message
                )
                return
            # Internal errors (cache type mismatch, etc.) — log only.
            logger.error("Node %s failed: %s", node.key, node.error)
            return
        key = node.key
        item = self._key_to_item.get(key)
        if item is None:
            logger.debug(
                "No DocItem mapped for completed node %s; skipping",
                key,
            )
            return
        output = node.output
        warnings = getattr(output, "warnings", None) or []
        if warnings:
            self._task_manager.schedule_on_main_thread(
                self._emit_pipeline_warnings, warnings
            )
        self._task_manager.schedule_on_main_thread(
            self._reattach, key, item, output, gen
        )

    def _on_batch_progress(self, fraction: float, message: str) -> None:
        """raygeo ``on_batch_progress`` callback.

        Invoked on a rayon worker thread with the GIL held.  Relays
        the aggregate progress fraction and node key to the main
        thread, where the key is translated into a user-facing status
        message.
        """
        self._task_manager.schedule_on_main_thread(
            self._update_rebuild_progress, fraction, message
        )

    def _update_rebuild_progress(self, fraction: float, key: str) -> None:
        """Update the ``intent-rebuild`` task with progress and status.

        Runs on the application main thread.  The batch progress
        payload is folded into a small window of currently-active node
        keys so that a few parallel tasks can be shown at once:

        * ``{key}`` or ``{key}\\t{activity}`` marks a node as active;
        * ``\\t{key}`` (a completion marker) removes that node;
        * ``""`` (the final tick) clears the whole window.

        Each key is translated into a translatable status message and
        pushed into the rebuild :class:`Task` so the UI can display it.
        The :attr:`progress_changed` signal is still emitted with the
        bare node key for backward compatibility with existing
        listeners.
        """
        task = self._rebuild_task
        if not key:
            self._active_progress.clear()
            node_key = ""
        elif key.startswith("\t"):
            self._active_progress.pop(key[1:], None)
            node_key = ""
        else:
            node_key, _sep, _detail = key.partition("\t")
            if node_key:
                self._active_progress[node_key] = status_message_for_key(
                    key, self._workpieces_by_uid, self._steps_by_uid
                )
                if len(self._active_progress) > MAX_ACTIVE_PROGRESS_KEYS:
                    self._active_progress.pop(
                        next(iter(self._active_progress))
                    )
        if task is not None:
            task.update(
                progress=fraction,
                message=self._format_active_progress(),
            )
        self.progress_changed.send(self, fraction=fraction, message=node_key)

    def _format_active_progress(self) -> str:
        """Join the currently-active node statuses for the progress bar.

        At most three statuses are shown on separate lines; further
        active nodes are summarised as a ``(+N more)`` suffix so the
        overlay stays compact while still hinting at parallel work.
        """
        items = list(self._active_progress.values())
        if not items:
            return ""
        text = "\n".join(items[:ACTIVE_PROGRESS_DISPLAY_LIMIT])
        if len(items) > ACTIVE_PROGRESS_DISPLAY_LIMIT:
            text += "\n" + _("(+{n} more)").format(
                n=len(items) - ACTIVE_PROGRESS_DISPLAY_LIMIT
            )
        return text

    def _reattach(
        self, key: str, item: DocItem, output: Any, gen: int
    ) -> None:
        """
        Reattach a completed node's output onto the owning DocItem and
        emit the corresponding signal so the UI can update.

        Runs on the application main thread.  *gen* is the generation the
        node was produced from, captured when the completion arrived.
        It is deliberately not read from the controller here: this method
        runs later on the main thread, and a rebuild may have bumped the
        generation in between. Reading it then would relabel an older
        node's output with the newer generation, so a stale aggregate
        could be paired with a fresh encode result.

        Dispatches on the node key shape:

        * ``workpiece:{wp_uid}:{step_uid}`` →
          :attr:`workpiece_artifact_ready`
        * ``stock:{stock_uid}`` → :attr:`material_state_ready`
        * ``job`` → :attr:`job_aggregate_ready` (and
          :attr:`job_time_updated` when a time estimate is available)
        * ``job:encode`` → :attr:`job_generation_finished`
        """
        handler = _EXACT_REATTACH_HANDLERS.get(key)
        if handler is None:
            handler = _PREFIX_REATTACH_HANDLERS.get(key_kind(key))
        if handler is not None:
            handler(self, key, item, output, gen)

    def _reattach_workpiece(
        self, key: str, _item: DocItem, output: Any, gen: int
    ) -> None:
        parsed = parse_workpiece_key(key)
        if parsed is None:
            logger.warning("Malformed workpiece key: %s", key)
            return
        wp_uid, step_uid = parsed
        workpiece = self._find_workpiece(wp_uid)
        step = self._find_step(step_uid)
        if workpiece is not None and step is not None:
            self.workpiece_artifact_ready.send(
                self,
                step=step,
                workpiece=workpiece,
                output=output,
                generation_id=gen,
            )

    def _reattach_job(
        self, _key: str, _item: DocItem, output: Any, gen: int
    ) -> None:
        if output is not None:
            self._job_aggregates[gen] = output
            # Only the newest generation can still receive an encode
            # result, so anything older is dead weight.
            for stale_gen in [g for g in self._job_aggregates if g < gen]:
                del self._job_aggregates[stale_gen]
        self.job_aggregate_ready.send(self, output=output, generation_id=gen)
        time_estimate = output.time_estimate if output is not None else None
        self.job_time_updated.send(self, total_seconds=time_estimate)

    def _reattach_job_encode(
        self, _key: str, _item: DocItem, output: Any, gen: int
    ) -> None:
        # The encode node of a run consumes that run's aggregate node.
        # Delivering both together means the consumer never has to look
        # up a "last aggregate" that another generation may have
        # replaced in the meantime.
        aggregate_output = self._job_aggregates.pop(gen, None)
        self.job_generation_finished.send(
            self,
            handle=output,
            aggregate_output=aggregate_output,
            task_status="completed",
            generation_id=gen,
        )

    def _reattach_stock(
        self, key: str, _item: DocItem, output: Any, gen: int
    ) -> None:
        stock_uid = parse_stock_key(key)
        if stock_uid is None:
            return
        host: DocItem | None = self._find_stock_item(stock_uid)
        if host is None:
            host = self._find_setup(stock_uid)
        if host is not None:
            self.material_state_ready.send(
                self,
                item=host,
                output=output,
                generation_id=gen,
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _refresh_key_to_item_map(self, nodes: list[NodeRequest]) -> None:
        """
        Build a flat ``key -> DocItem`` map from the freshly built
        ``NodeRequest`` list so the ``on_completed`` epoch-filtered
        callback can reattach outputs onto the originating WorkPiece or
        Step without needing to re-walk the Doc.
        """
        self._key_to_item = {}
        if self._doc is None:
            return
        # Index workpieces and steps by uid for fast lookup.  Kept on
        # the instance so :meth:`_reattach` can resolve the owning
        # DocItem for a node key without re-walking the doc.
        self._workpieces_by_uid = {
            wp.uid: wp for wp in self._doc.all_workpieces
        }
        self._steps_by_uid = {
            step.uid: step
            for workflow in self._doc.workflows
            for step in workflow.steps
        }
        self._stock_items_by_uid = {
            item.uid: item for item in self._doc.stock_items
        }
        self._setups_by_uid = {setup.uid: setup for setup in self._doc.setups}

        for n in nodes:
            key = n.key
            resolver = _EXACT_ITEM_RESOLVERS.get(key)
            if resolver is None:
                resolver = _PREFIX_ITEM_RESOLVERS.get(key_kind(key))
            if resolver is None:
                continue
            item = resolver(self, key)
            if item is not None:
                self._key_to_item[key] = item

    def _resolve_workpiece_item(self, key: str) -> DocItem | None:
        parsed = parse_workpiece_key(key)
        if parsed is None:
            raise ValueError(
                f"Malformed workpiece key in node key map: {key!r}"
            )
        wp_uid, _step_uid = parsed
        return self._workpieces_by_uid.get(wp_uid)

    def _resolve_step_item(self, key: str) -> DocItem | None:
        step_uid = parse_step_key(key)
        return self._steps_by_uid.get(step_uid) if step_uid else None

    def _resolve_command_item(self, key: str) -> DocItem | None:
        step_uid = parse_command_key(key)
        return self._steps_by_uid.get(step_uid) if step_uid else None

    def _resolve_stock_item(self, key: str) -> DocItem | None:
        stock_uid = parse_stock_key(key)
        if stock_uid is None:
            return None
        item: DocItem | None = self._stock_items_by_uid.get(stock_uid)
        if item is None:
            item = self._setups_by_uid.get(stock_uid)
        return item

    def _resolve_doc_item(self, _key: str) -> DocItem | None:
        return self._doc

    def _find_workpiece(self, uid: str) -> WorkPiece | None:
        return self._workpieces_by_uid.get(uid)

    def _find_step(self, uid: str) -> Step | None:
        return self._steps_by_uid.get(uid)

    def _find_stock_item(self, uid: str) -> StockItem | None:
        return self._stock_items_by_uid.get(uid)

    def _find_setup(self, uid: str) -> Setup | None:
        return self._setups_by_uid.get(uid)

    def shutdown(self) -> None:
        """Cancel any pending rebuild timer and disconnect signals."""
        if self._rebuild_timer is not None:
            self._rebuild_timer.cancel()
            self._rebuild_timer = None
        try:
            self.disconnect()
        except Exception:
            logger.warning(
                "Error during IntentController shutdown",
                exc_info=True,
            )


_EXACT_REATTACH_HANDLERS: dict[
    str, Callable[[IntentController, str, DocItem, Any, int], None]
] = {
    JOB_KEY: IntentController._reattach_job,
    JOB_ENCODE_KEY: IntentController._reattach_job_encode,
}

_PREFIX_REATTACH_HANDLERS: dict[
    str, Callable[[IntentController, str, DocItem, Any, int], None]
] = {
    "workpiece": IntentController._reattach_workpiece,
    "stock": IntentController._reattach_stock,
}

_EXACT_ITEM_RESOLVERS: dict[
    str, Callable[[IntentController, str], DocItem | None]
] = {
    JOB_KEY: IntentController._resolve_doc_item,
    JOB_ENCODE_KEY: IntentController._resolve_doc_item,
}

_PREFIX_ITEM_RESOLVERS: dict[
    str, Callable[[IntentController, str], DocItem | None]
] = {
    "workpiece": IntentController._resolve_workpiece_item,
    "step": IntentController._resolve_step_item,
    "command": IntentController._resolve_command_item,
    "stock": IntentController._resolve_stock_item,
}
