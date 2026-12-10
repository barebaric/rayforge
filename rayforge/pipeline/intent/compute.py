"""Compute-stage builders: one node per workpiece / step pair."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from raygeo.pipeline.stage import StageSpec

from .context import BuildContextMixin, canonical, hash_int
from .keys import command_key, step_key, workpiece_key

if TYPE_CHECKING:
    from raygeo.pipeline.request import NodeRequest

    from ...core.step import Step
    from ...core.workflow import Workflow
    from ...core.workpiece import WorkPiece

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StepRun:
    """One run of a step: the parts it covers and its compute inputs.

    A step-by-step workflow runs each step once. A part-by-part workflow
    runs the same step once per target, so a step can appear several
    times with different parts. ``key`` names this run's aggregate node.
    """

    workflow: Workflow
    step: Step
    key: str
    inputs: list[tuple[str, int, WorkPiece | None]]


class ComputeStageMixin(BuildContextMixin):
    """Builds workpiece/command compute nodes and their tokens."""

    def _build_compute_nodes(
        self,
        workflows: list[Workflow],
        nodes: list[NodeRequest],
    ) -> list[StepRun]:
        """Builds the compute node inputs of every step run.

        Returns one :class:`StepRun` per (step, parts) entry of the
        workflows' execution plans, in run order. A step that runs more
        than once shares its per-part compute nodes between the runs.
        """
        plan: list[tuple[Workflow, Step, tuple[WorkPiece, ...]]] = []
        for workflow in workflows:
            # The workflow decides which steps run and for which parts,
            # because a structure may bind a step to one target and run
            # it once per target. Reading the plan keeps the pipeline
            # out of that decision.
            for step, workpieces in workflow.execution_plan():
                if not step.needs_workpieces:
                    plan.append((workflow, step, ()))
                    continue
                if not workpieces:
                    logger.warning(
                        "Step %r matches no workpieces (selected uids: "
                        "%r); skipping it",
                        step.name,
                        step.target_uids,
                    )
                    continue
                plan.append((workflow, step, tuple(workpieces)))

        command_inputs: dict[str, list[tuple[str, int, WorkPiece | None]]] = {}
        part_inputs: dict[
            tuple[str, str], tuple[str, int, WorkPiece | None]
        ] = {}
        for _workflow, step, workpieces in plan:
            if not step.needs_workpieces:
                if step.uid not in command_inputs:
                    command_inputs[step.uid] = self._build_command_node(
                        step, nodes
                    )
                continue
            missing = [
                wp
                for wp in workpieces
                if (step.uid, wp.uid) not in part_inputs
            ]
            if not missing:
                continue
            triples = self._build_workpiece_nodes(step, missing, nodes)
            for wp, triple in zip(missing, triples):
                part_inputs[(step.uid, wp.uid)] = triple

        runs: list[StepRun] = []
        occurrences: dict[str, int] = {}
        for workflow, step, workpieces in plan:
            index = occurrences.get(step.uid, 0)
            occurrences[step.uid] = index + 1
            if not step.needs_workpieces:
                inputs = command_inputs[step.uid]
            else:
                inputs = [part_inputs[(step.uid, wp.uid)] for wp in workpieces]
            runs.append(
                StepRun(workflow, step, step_key(step.uid, index), inputs)
            )
        return runs

    def _build_workpiece_nodes(
        self,
        step: Step,
        workpieces: Sequence[WorkPiece],
        out: list[NodeRequest],
    ) -> list[tuple[str, int, WorkPiece | None]]:
        """
        Append one compute NodeRequest per workpiece for *step* and
        return the list of ``(node_key, version_token, workpiece)``
        triples the step aggregate consumes.
        """
        pos_sensitive = step.is_position_sensitive()
        inputs: list[tuple[str, int, WorkPiece | None]] = []

        # Parallelise per-workpiece Part construction (rendering + image
        # preprocessing) when we have a reference to the TaskManager's
        # event loop and more than one workpiece.  The heavy work
        # (dithering, grayscale, auto-levels) delegates to
        # raygeo Rust code which releases the GIL, so threads yield
        # real parallelism.
        stages: list[StageSpec.Compute]
        loop = self._loop
        if loop is not None and len(workpieces) > 1:

            async def _gather():
                coros = [
                    loop.run_in_executor(
                        None,
                        self._wp_stage,
                        step,
                        wp,
                    )
                    for wp in workpieces
                ]
                return await asyncio.gather(*coros)

            future = asyncio.run_coroutine_threadsafe(_gather(), loop)
            stages = future.result()
        else:
            stages = [self._wp_stage(step, wp) for wp in workpieces]

        for wp, stage in zip(workpieces, stages):
            key = workpiece_key(wp.uid, step.uid)
            token = self._compute_token(step, wp, pos_sensitive)
            inputs.append((key, token, wp))
            out.append(self._make_request(key, token, stage))
        return inputs

    def _build_command_node(
        self,
        step: Step,
        out: list[NodeRequest],
    ) -> list[tuple[str, int, WorkPiece | None]]:
        """
        Append a single compute NodeRequest for a geometry-less *step*
        (``needs_workpieces == False``) and return its one-entry
        upstream list with a ``None`` workpiece.

        The node's output is independent of the layer's workpieces; it
        is aggregated like any other step input so the step keeps its
        exact position in the workflow.
        """
        key = command_key(step.uid)
        token = self._command_token(step)
        stage = self._command_stage(step)
        out.append(self._make_request(key, token, stage))
        return [(key, token, None)]

    def _command_stage(self, step: Step) -> StageSpec.Compute:
        """Build the compute stage for a geometry-less step."""
        part, payload = step.build_command_payload(self._machine)
        step.populate_payload(payload, self._machine)
        return StageSpec.Compute(part=part, params=payload)

    def _command_token(self, step: Step) -> int:
        payload = {
            "kind": "compute",
            "step_uid": step.uid,
            "step_params": step.get_cache_params(),
            "laser_params": canonical(
                step.get_laser_cache_params(self._machine)
            ),
        }
        return hash_int(payload)

    def _compute_token(
        self, step: Step, wp: WorkPiece, pos_sensitive: bool
    ) -> int:
        payload = {
            "kind": "compute",
            "step_uid": step.uid,
            "wp_uid": wp.uid,
            "geo_rev": wp.geometry_revision,
            "wp_size": list(wp.size) if wp.size else [0, 0],
            "step_params": step.get_cache_params(),
            # The burn fluence model consumes the selected head's laser
            # physics; fold them in so a machine power/wavelength/spot
            # change invalidates the compute cache.
            "laser_params": canonical(
                step.get_laser_cache_params(self._machine)
            ),
            "assembler_params": canonical(self._assembler_params(step, wp)),
            "wpxf": canonical(step.per_workpiece_transformers_dicts),
            "transformer_settings": canonical(step.transformer_settings()),
            "bidir_offset": self._bidir_offset_params(step),
        }
        if pos_sensitive:
            payload["xf_rev"] = wp.transform_revision
            payload["stock_rev"] = self._stock_revision()
        if step.uses_global_state and step.workflow:
            chain = [s for s in step.workflow.steps if s.uses_global_state]
            if step in chain:
                idx = chain.index(step)
                if idx > 0:
                    prev = chain[idx - 1]
                    payload["predecessor_token"] = self._compute_token(
                        prev, wp, prev.is_position_sensitive()
                    )
        return hash_int(payload)

    def _wp_stage(self, step: Step, wp: WorkPiece) -> StageSpec.Compute:
        """
        Build a compute :class:`StageSpec.Compute` for the workpiece
        node by delegating to :meth:`Step.build_compute_payload`.

        Step kinds that wire a real raygeo assembler override
        ``build_compute_payload`` (e.g. :class:`ContourStep`,
        :class:`EngraveStep`) to return both the :class:`Part`
        (carrying vector geometry or an image source) and the
        :class:`ComputePayload` (carrying the assembler spec).

        Per-workpiece transformers (e.g. ``OverscanTransformer``,
        ``BidirScanOffsetTransformer``) are resolved into typed Rust
        specs and attached to the payload so the Rust compute stage
        applies them after assembly.
        """
        part, payload = step.build_compute_payload(self._machine, wp)
        step.populate_payload(payload, self._machine)
        payload.transformers = self._build_transformer_specs(
            step.per_workpiece_transformers_dicts,
            workpiece=wp,
            step=step,
        )

        if step.uses_global_state:
            workflow = step.workflow
            if workflow:
                chain = [s for s in workflow.steps if s.uses_global_state]
                if step in chain:
                    idx = chain.index(step)
                    if idx > 0:
                        prev = chain[idx - 1]
                        payload.state_source_keys = [
                            workpiece_key(wp.uid, prev.uid)
                        ]
        return StageSpec.Compute(part=part, params=payload)

    def _assembler_params(self, step: Step, wp: WorkPiece) -> Any:
        """
        Return a JSON-serialisable representation of the assembler spec
        parameters that the step resolves for its machine.

        Delegates to :meth:`Step.assembler_token_params`.  Returns
        :data:`None` when the step exposes no assembler params; the
        compute token is unaffected in that case.
        """
        try:
            return step.assembler_token_params(self._machine, wp)
        except Exception:
            logger.debug(
                "Step %s has no assembler token params",
                step.uid,
                exc_info=True,
            )
            return None

    def _bidir_offset_params(self, step: Step) -> list[Any]:
        """The machine side of the bidirectional scan offset.

        The step's own offset is not read here: it travels with the
        rest of the step's transformer settings (see
        :meth:`~rayforge.core.step.Step.transformer_settings`). What
        remains is the machine table the transformer interpolates when
        the step does not override the offset, plus the speed it
        interpolates at.
        """
        table = (
            [list(row) for row in self._machine.bidir_offset_table]
            if self._machine is not None
            else []
        )
        return [step.cut_speed, table]
