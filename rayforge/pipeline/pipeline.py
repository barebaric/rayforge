from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from gettext import gettext as _
from typing import (
    TYPE_CHECKING,
    Any,
)

from blinker import Signal
from raygeo.pipeline.completed import ErrorKind
from raygeo.pipeline.execute import Pipeline as RaygeoPipeline

from ..core.capability import MachineCapability
from ..core.doc import Doc
from ..core.workpiece import WorkPiece
from ..machine.kinematic_mapping import KinematicMapping
from .artifact import (
    BaseArtifactHandle,
    JobArtifact,
    MaterialStateArtifact,
    WorkPieceArtifact,
)
from .artifact.encoded import EncodedOutput, MachineCodeOpMap
from .artifact.store import ArtifactStore
from .intent.validation import (
    PipelineConfigurationError,
    validate_machine_configuration,
)
from .intent_controller import IntentController

if TYPE_CHECKING:
    from ..core.step import Step
    from ..machine.models.machine import Machine
    from ..shared.tasker.manager import TaskManager


logger = logging.getLogger(__name__)


class Pipeline:
    """
    Public facade over the raygeo-backed intent pipeline.

    Owns the :class:`ArtifactStore` integration: translates the raw
    raygeo outputs emitted by its internal :class:`IntentController`
    into refcounted artifact handles that the UI and export paths
    consume, and exposes the signal/property surface the rest of the
    application expects.

    Consumers (:class:`~rayforge.doceditor.editor.DocEditor`,
    :class:`ViewManager`, UI widgets, test code) should depend on this
    class only: it is the whole public surface of the pipeline package.
    :class:`IntentController` and
    :class:`~rayforge.pipeline.intent_builder.IntentBuilder` are
    package-internal collaborators of this facade. The facade talks to
    the controller through its public methods only.
    """

    def __init__(
        self,
        doc: Doc | None,
        task_manager: TaskManager,
        artifact_store: ArtifactStore,
        machine: Machine | None,
        cache_budget_bytes: int = 2 * 1024 * 1024 * 1024,
    ):
        if machine is None:
            raise RuntimeError("Machine is not configured in context")

        self._doc: Doc | None = doc
        self._task_manager = task_manager
        self._store = artifact_store
        self._machine = machine
        self._is_shutting_down = False
        self._last_known_busy = False

        self._wp_handles: dict[tuple[str, str], BaseArtifactHandle] = {}
        self._material_state_handles: dict[str, BaseArtifactHandle] = {}
        self._last_job_handle: BaseArtifactHandle | None = None
        self._encode_failure: tuple[int, str] | None = None

        self.processing_state_changed = Signal()
        self.workpiece_artifact_ready = Signal()
        self.job_generation_finished = Signal()
        self.job_time_updated = Signal()
        self.material_state_ready = Signal()
        self.data_stale = Signal()
        self.pipeline_error = Signal()
        self.assembly_warnings = Signal()

        self._raygeo_pipeline = RaygeoPipeline(budget_bytes=cache_budget_bytes)
        self._intent_ctl = IntentController(
            doc=doc,
            task_manager=task_manager,
            machine=machine,
            raygeo_pipeline=self._raygeo_pipeline,
        )
        self._connect_ctl_signals()
        machine.changed.connect(self._on_machine_changed)

        if doc:
            self._intent_ctl.connect()
            if self._doc and self._has_workflow_content():
                self._intent_ctl.request_rebuild()

    def _has_workflow_content(self) -> bool:
        """Whether the document has any workflow worth a first build.

        Only consulted when the facade is constructed, to avoid an
        initial rebuild for an empty document. Subsequent rebuilds are
        driven by document signals and always run, so deleting every
        step still clears a stale job.
        """
        if not self._doc:
            return False
        return any(workflow.steps for workflow in self._doc.enabled_workflows)

    def _can_generate_job(self) -> bool:
        """True when the current doc can produce a job aggregate.

        Delegates to the workflow so the pipeline, the UI and the intent
        builder cannot drift apart on what "runnable" means. A document
        without a runnable step produces no job node, so asking for a
        job artifact would spin forever.
        """
        if not self._doc:
            return False
        return any(
            workflow.has_runnable_steps()
            for workflow in self._doc.enabled_workflows
        )

    def _connect_ctl_signals(self) -> None:
        ctl = self._intent_ctl
        ctl.workpiece_artifact_ready.connect(self._on_wp_output)
        ctl.job_aggregate_ready.connect(self._on_job_aggregate)
        ctl.job_generation_finished.connect(self._on_job_encoded)
        ctl.job_time_updated.connect(self._job_time_relay)
        ctl.material_state_ready.connect(self._on_material_state)
        ctl.rebuild_started.connect(self._on_rebuild_started)
        ctl.rebuild_finished.connect(self._on_rebuild_finished)
        ctl.data_stale.connect(self._on_data_stale)
        ctl.pipeline_error.connect(self._on_pipeline_error)
        ctl.pipeline_warnings.connect(self._on_pipeline_warnings)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def doc(self) -> Doc | None:
        return self._doc

    @doc.setter
    def doc(self, new_doc: Doc | None) -> None:
        if self._doc is new_doc:
            return
        self._doc = new_doc
        self._release_artifacts()
        self._intent_ctl.set_doc(new_doc)

    def _release_artifacts(self) -> None:
        """Release every artifact handle the facade currently owns.

        The store deletes an artifact when its refcount reaches zero, so
        dropping the references without releasing them would keep the
        whole previous set alive for the lifetime of the process. That
        happens on every document swap and on shutdown, which is why
        this lives in one place.
        """
        for handle in self._wp_handles.values():
            self._store.release(handle)
        self._wp_handles.clear()

        for handle in self._material_state_handles.values():
            self._store.release(handle)
        self._material_state_handles.clear()

        if self._last_job_handle is not None:
            self._store.release(self._last_job_handle)
            self._last_job_handle = None

    @property
    def machine(self) -> Machine | None:
        return self._machine

    @property
    def task_manager(self) -> TaskManager:
        return self._task_manager

    @property
    def artifact_store(self) -> ArtifactStore:
        return self._store

    @property
    def data_generation_id(self) -> int:
        return self._intent_ctl.generation_id

    @property
    def last_completed_handle(self) -> BaseArtifactHandle | None:
        return self._last_job_handle

    @property
    def auto_pipeline(self) -> bool:
        return self._intent_ctl.auto_rebuild

    @auto_pipeline.setter
    def auto_pipeline(self, value: bool) -> None:
        self._intent_ctl.auto_rebuild = value

    @property
    def is_paused(self) -> bool:
        return self._intent_ctl.is_paused

    @property
    def is_data_stale(self) -> bool:
        return self._intent_ctl.is_data_stale

    @property
    def is_busy(self) -> bool:
        """Whether the pipeline itself has work pending or in flight.

        This reports pipeline work only: a queued rebuild, a running
        rebuild, or nodes still executing. It deliberately does not
        consult the task manager, whose queue also carries unrelated
        work (view rendering, grouping calculations, driver I/O). Use
        :meth:`is_idle` when the question is "may I start a new
        operation", and :attr:`is_busy` when it is "is the document's
        machine output up to date".
        """
        return self._intent_ctl.is_rebuild_pending

    @property
    def is_idle(self) -> bool:
        """Whether the pipeline and the task manager are both idle.

        "Idle" is the precondition for starting mutually exclusive work
        such as export, sending, or an automated test run.
        """
        return not self.is_busy and not self._task_manager.has_tasks()

    def flush_pending_rebuild(self) -> None:
        """Runs a pending debounced rebuild immediately.

        Used by code that needs a guaranteed-idle pipeline: without
        this, a rebuild armed by a recent model change could still
        start after the caller observed an idle pipeline.
        """
        self._intent_ctl.flush_pending_debounce()

    async def wait_until_idle(self, timeout: float = 10.0) -> None:
        """Waits until no pipeline rebuild is pending or running.

        Debounced rebuilds are flushed and one debounce period is
        waited out, so a rebuild armed by a late callback cannot start
        after this coroutine returns.
        """
        await self._intent_ctl.wait_until_idle(timeout)

    # ------------------------------------------------------------------
    # Pause / resume
    # ------------------------------------------------------------------

    def pause(self) -> None:
        self._intent_ctl.pause()

    def resume(self) -> None:
        self._intent_ctl.resume()

    @contextmanager
    def paused(self) -> Generator[None, None, None]:
        self.pause()
        try:
            yield
        finally:
            self.resume()

    # ------------------------------------------------------------------
    # Machine
    # ------------------------------------------------------------------

    def set_machine(self, machine: Machine) -> None:
        if self._machine is machine:
            return
        if self._machine is not None:
            self._machine.changed.disconnect(self._on_machine_changed)
        self._machine = machine
        self._intent_ctl.set_machine(machine)
        machine.changed.connect(self._on_machine_changed)

    # ------------------------------------------------------------------
    # Recalculate
    # ------------------------------------------------------------------

    def recalculate(self, force: bool = False) -> None:
        """Rebuild the machine output now, bypassing the debounce.

        With *force*, the raygeo cache is dropped first so every node
        is computed again. That is the manual escape hatch for a stale
        toolpath the version tokens failed to invalidate, so the user
        gets a clean run rather than the same cached result.
        """
        self._intent_ctl.force_rebuild(clear_cache=force)

    def set_cache_budget_bytes(self, budget: int) -> None:
        """Update the pipeline cache byte budget dynamically."""
        self._raygeo_pipeline.set_cache_budget_bytes(budget)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        self._is_shutting_down = True
        if self._machine is not None:
            self._machine.changed.disconnect(self._on_machine_changed)
        self._intent_ctl.shutdown()
        self._release_artifacts()

    # ------------------------------------------------------------------
    # IntentController signal handlers
    # ------------------------------------------------------------------

    def _on_machine_changed(self, sender, **kwargs) -> None:
        """Trigger a rebuild when the machine config changes (e.g.
        rotary mode, supports_curves, axis settings)."""
        self._intent_ctl.request_rebuild()

    def _on_rebuild_started(self, sender) -> None:
        self._set_busy(True)

    def _on_rebuild_finished(self, sender) -> None:
        self._task_manager.schedule_on_main_thread(self._check_busy)

    def _on_data_stale(self, sender) -> None:
        self.data_stale.send(self)

    def _on_pipeline_error(
        self,
        sender,
        *,
        error_kind: ErrorKind | None = None,
        message: str | None = None,
    ) -> None:
        if message is not None:
            self.invalidate_job_output()
        elif error_kind == ErrorKind.CACHE_BUDGET_EXCEEDED:
            message = (
                "Scene too complex for the current cache budget. "
                "Reduce the number of layers or increase the cache budget."
            )
        else:
            detail = error_kind.value if error_kind is not None else "unknown"
            message = f"Pipeline error: {detail}"
        logger.error("Pipeline execution error: %s", message)
        self.pipeline_error.send(self, message=message)

    def invalidate_job_output(self) -> None:
        """Discards the cached job artifact so the next job generation
        rebuilds it.

        This covers both output that no longer matches the
        configuration and output a caller deliberately invalidates to
        have the next send produce a different variant. Callers that
        checkout the current handle first may safely call this while
        still using the artifact: the checkout's retain keeps it
        alive.
        """
        if self._last_job_handle is not None:
            self._store.release(self._last_job_handle)
            self._last_job_handle = None
        self._encode_failure = None

    def _on_pipeline_warnings(self, sender, *, warnings) -> None:
        """Forward assembler warnings to the UI for translation."""
        if not warnings:
            return
        self.assembly_warnings.send(self, warnings=warnings)

    def _check_busy(self) -> None:
        self._set_busy(self.is_busy)

    def _set_busy(self, busy: bool) -> None:
        if self._last_known_busy != busy:
            self._last_known_busy = busy
            self.processing_state_changed.send(self, is_processing=busy)

    def _on_wp_output(
        self, sender, *, step, workpiece, output, generation_id
    ) -> None:
        if self._is_shutting_down or output is None:
            return
        source_dims = output.source_dimensions
        # generation_size must be the size the ops were generated at:
        # an output built before a resize can arrive on the main thread
        # after the resize was committed, and consumers scale the ops
        # by current_size / generation_size.
        gen_size = (
            source_dims
            if source_dims
            else (workpiece.size if workpiece else (0.0, 0.0))
        )
        artifact = WorkPieceArtifact(
            ops=output.ops,
            is_scalable=output.is_scalable,
            generation_size=gen_size,
            generation_id=generation_id,
            source_dimensions=source_dims,
        )
        old = self._wp_handles.pop((workpiece.uid, step.uid), None)
        if old is not None:
            self._store.release(old)
        handle = self._store.put(artifact, "wp")
        self._wp_handles[(workpiece.uid, step.uid)] = handle
        self.workpiece_artifact_ready.send(
            self,
            step=step,
            workpiece=workpiece,
            handle=handle,
            generation_id=generation_id,
        )

    def _on_material_state(
        self, sender, *, item, output, generation_id
    ) -> None:
        """Wrap a ``MaterialState`` into a :class:`MaterialStateArtifact`,
        store it, and emit :attr:`material_state_ready` with the handle.

        ``output`` is a raygeo ``MaterialState`` returned by the fold
        compute node. ``item`` is the material host — a flat stock item
        or a rotary layer. The artifact is stored so renderers can pick
        it up without changing the signal path.
        """
        if self._is_shutting_down or output is None:
            return
        artifact = MaterialStateArtifact(
            material_state=output,
            stock_uid=item.uid,
            generation_id=generation_id,
        )
        old = self._material_state_handles.pop(item.uid, None)
        if old is not None:
            self._store.release(old)
        handle = self._store.put(artifact, "material")
        self._material_state_handles[item.uid] = handle
        self.material_state_ready.send(
            self,
            item=item,
            handle=handle,
            generation_id=generation_id,
        )

    def _on_job_aggregate(self, sender, *, output, generation_id: int) -> None:
        if self._is_shutting_down:
            return
        if output is not None:
            time_est = output.time_estimate
            self.job_time_updated.send(self, total_seconds=time_est)

    def _record_encode_failure(self, message: str | None) -> None:
        """Remember why the job encode failed at the current build
        generation, so repeated job requests do not re-run it."""
        reason = message or _("Job generation failed")
        self._encode_failure = (self._intent_ctl.generation_id, reason)

    def _job_encoding_failure(self) -> str | None:
        """Why the job encode failed for the current build, if it did.

        A failure recorded for an older build generation no longer
        applies: the document or machine changed since.
        """
        if self._encode_failure is None:
            return None
        generation, reason = self._encode_failure
        if generation != self._intent_ctl.generation_id:
            return None
        return reason

    def _on_job_encoded(
        self,
        sender,
        *,
        handle,
        task_status,
        message=None,
        aggregate_output=None,
        generation_id: int | None = None,
    ) -> None:
        if self._is_shutting_down:
            return
        if handle is None:
            if task_status == "failed":
                self._record_encode_failure(message)
            self.job_generation_finished.send(
                self,
                handle=None,
                task_status=task_status,
                message=message,
            )
            return
        agg = aggregate_output
        if agg is None:
            # The encode stage ran for a generation whose aggregate never
            # reached this process. Encoding without it would emit a job
            # whose distance and preview data are missing, so fail rather
            # than settle with a partial artifact.
            logger.warning(
                "Encode result for generation %s has no aggregate output",
                generation_id,
            )
            self.job_generation_finished.send(
                self, handle=None, task_status="failed"
            )
            return

        text = handle.text or ""
        op_to_mc = handle.op_to_machine_code
        mc_to_op = handle.machine_code_to_op
        payload = getattr(handle, "payload", None)
        driver_data = {"payload": bytes(payload)} if payload else {}
        encoded = EncodedOutput(
            text=text,
            op_map=MachineCodeOpMap(
                op_to_machine_code=op_to_mc,
                machine_code_to_op=mc_to_op,
            ),
            driver_data=driver_data,
        )

        ops = agg.ops
        distance = ops.distance() if ops else 0.0

        mapped_ops = None
        if (
            ops
            and self._doc
            and self._machine
            and self._doc.has_rotary_setup
            and MachineCapability.ROTARY in self._machine.get_capabilities()
        ):
            mapped_ops = ops.copy()
            KinematicMapping.apply_to_job_ops(
                mapped_ops,
                self._doc,
                self._machine,
                apply_gear_ratio=False,
            )

        artifact = JobArtifact(
            ops=ops,
            distance=distance,
            generation_id=self._intent_ctl.generation_id,
            time_estimate=agg.time_estimate,
            encoded_output=encoded,
            mapped_ops=mapped_ops,
        )
        if self._last_job_handle is not None:
            self._store.release(self._last_job_handle)
        job_handle = self._store.put(artifact, "job")
        self._last_job_handle = job_handle
        self.job_generation_finished.send(
            self, handle=job_handle, task_status=task_status
        )

    def _job_time_relay(self, sender, *, total_seconds) -> None:
        self.job_time_updated.send(self, total_seconds=total_seconds)

    # ------------------------------------------------------------------
    # Public API for artifact access
    # ------------------------------------------------------------------

    def get_artifact_handle(
        self, step_uid: str, workpiece_uid: str
    ) -> BaseArtifactHandle | None:
        return self._wp_handles.get((workpiece_uid, step_uid))

    def get_artifact(self, step: Step, workpiece: WorkPiece) -> Any:
        handle = self._wp_handles.get((workpiece.uid, step.uid))
        if handle is None:
            return None
        return self._store.get(handle)

    def get_existing_job_handle(self) -> BaseArtifactHandle | None:
        return self._last_job_handle

    # ------------------------------------------------------------------
    # Job generation
    # ------------------------------------------------------------------

    def generate_job(self) -> None:
        def no_op(handle, error):
            if error:
                logger.error(f"Fire-and-forget job generation failed: {error}")

        self.generate_job_artifact(when_done=no_op)

    def can_generate_job(self) -> bool:
        """True when the document has enabled, visible steps to run."""
        return self._can_generate_job()

    def generate_job_artifact(
        self,
        when_done: Callable[
            [BaseArtifactHandle | None, Exception | None], None
        ],
        setup_uids: list[str] | None = None,
    ):
        """
        Generate the job artifact.

        When *setup_uids* is given, the job is scoped to the workflows
        of those layers (multi-layer send flow). A scoped request
        always rebuilds: a cached full-document artifact must not be
        reused for a subset.
        """
        if not self._doc:
            when_done(None, RuntimeError("No document is loaded."))
            return

        try:
            validate_machine_configuration(self._machine, self._doc)
        except PipelineConfigurationError as exc:
            self.invalidate_job_output()
            when_done(None, exc)
            return

        if not self._can_generate_job():
            self.invalidate_job_output()
            when_done(
                None,
                RuntimeError(
                    "The document has no visible steps with workpieces "
                    "to assemble."
                ),
            )
            return

        if setup_uids is None:
            if self._last_job_handle is not None:
                when_done(self._last_job_handle, None)
                return

            # Nothing changed since the encode failed, so it would fail
            # again: answer at once instead of starting another rebuild
            # that reintroduces the failure and its retriggering loop.
            failure = self._job_encoding_failure()
            if failure is not None:
                when_done(None, RuntimeError(failure))
                return
        else:
            # The scoped artifact must come from a fresh rebuild, and
            # must not be served later as the whole-document artifact.
            self.invalidate_job_output()

        request_generation = self._intent_ctl.generation_id

        def _on_finished(sender, *, handle, task_status, message=None):
            self._intent_ctl.rebuild_finished.disconnect(_on_settled)
            self.job_generation_finished.disconnect(_on_finished)
            if task_status == "failed":
                when_done(
                    None,
                    RuntimeError(
                        message or "Job generation failed — see logs."
                    ),
                )
                return
            when_done(handle, None)

        def _on_settled(sender):
            # rebuild_finished only fires once a rebuild chain has
            # settled, and node completions are marshalled to the main
            # thread before it.  Reaching this without having received
            # job_generation_finished means this rebuild will never
            # produce a job, so fail the request instead of leaving
            # send/frame wedged forever.  A settle event from an older
            # chain may still be queued on the main thread when the
            # request connects its handlers; ignore it, or the stale
            # event would fail the request before its own rebuild runs.
            if self._intent_ctl.settled_generation <= request_generation:
                return
            if self._intent_ctl.has_pending_debounce():
                return
            self._intent_ctl.rebuild_finished.disconnect(_on_settled)
            self.job_generation_finished.disconnect(_on_finished)
            when_done(
                None,
                RuntimeError("Job generation did not produce a result."),
            )

        self.job_generation_finished.connect(_on_finished, weak=False)
        self._intent_ctl.rebuild_finished.connect(_on_settled, weak=False)
        self._intent_ctl.force_rebuild(
            setup_uids=frozenset(setup_uids)
            if setup_uids is not None
            else None
        )

    async def generate_job_artifact_async(
        self,
        setup_uids: list[str] | None = None,
    ) -> BaseArtifactHandle | None:
        future = asyncio.get_running_loop().create_future()

        def _when_done(handle, error):
            if not future.done():
                if error:
                    future.set_exception(error)
                else:
                    future.set_result(handle)

        self.generate_job_artifact(when_done=_when_done, setup_uids=setup_uids)
        return await future
