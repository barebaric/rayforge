"""Step and job aggregate stage builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from raygeo.cnc.execution.specs import (
    AggregateGroup,
    AggregateInput,
    AggregateSpec,
    LinkMode,
    Marker,
)
from raygeo.geo import Matrix
from raygeo.pipeline.stage import StageSpec

from .context import (
    BuildContextMixin,
    canonical,
    hash_int,
    workpiece_placement_matrix,
)
from .keys import job_key, step_key

if TYPE_CHECKING:
    from raygeo.pipeline.request import NodeRequest

    from ...core.doc import Doc
    from ...core.step import Step
    from ...core.workflow import Workflow
    from ...core.workpiece import WorkPiece


class AggregateStageMixin(BuildContextMixin):
    """Builds step-aggregate and job-aggregate nodes."""

    @staticmethod
    def _execution_keys(
        workflow: Workflow,
    ) -> list[tuple[str, Step, tuple[WorkPiece, ...]]]:
        """The workflow's plan with one aggregate key per step visit.

        A step the plan visits once gets its plain ``step:`` key; a
        step visited several times gets one numbered key per visit.
        """
        plan = workflow.execution_plan()
        visits: dict[str, int] = {}
        for step, _workpieces in plan:
            visits[step.uid] = visits.get(step.uid, 0) + 1
        seen: dict[str, int] = {}
        entries: list[tuple[str, Step, tuple[WorkPiece, ...]]] = []
        for step, workpieces in plan:
            index = None
            if visits[step.uid] > 1:
                index = seen.get(step.uid, 0)
                seen[step.uid] = index + 1
            entries.append((step_key(step.uid, index), step, workpieces))
        return entries

    def _build_step_aggregates(
        self,
        workflows: list[Workflow],
        step_compute_inputs: dict[
            str, list[tuple[str, int, WorkPiece | None]]
        ],
        nodes: list[NodeRequest],
    ) -> dict[str, int]:
        """Builds the step aggregates requested by the workflows.

        Returns the aggregate key of every step node with the version
        token of its output, in execution order.
        """
        step_tokens: dict[str, int] = {}
        for workflow in workflows:
            for key, step, workpieces in self._execution_keys(workflow):
                upstream = step_compute_inputs.get(step.uid, [])
                if not upstream:
                    continue
                if workpieces:
                    uids = {wp.uid for wp in workpieces}
                    upstream = [
                        item
                        for item in upstream
                        if item[2] is not None and item[2].uid in uids
                    ]
                if not upstream:
                    continue
                step_tokens[key] = self._build_step_node(
                    step, upstream, nodes, key
                )
        return step_tokens

    def _build_step_node(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
        out: list[NodeRequest],
        key: str | None = None,
    ) -> int:
        key = key or step_key(step.uid)
        token = self._aggregate_token(step, upstream)
        stage = self._step_stage(step, upstream)
        # The step aggregate output is only consumed by the job
        # aggregate during a single run, so it is not worth caching:
        # caching would retain a full extra copy of the step's command
        # buffer between builds.
        out.append(self._make_request(key, token, stage, cacheable=False))
        return token

    def _build_job_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        step_tokens: dict[str, int],
    ) -> None:
        key = job_key()
        token = self._job_token(step_tokens)
        stage = self._job_stage(doc, step_tokens)
        # The job ops are the final pipeline output: the caller holds
        # them in the JobArtifact, so a cached copy would only retain
        # a duplicate of the job's command buffer between builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

    def _aggregate_token(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
    ) -> int:
        # Fold the per-workpiece placement matrix and target dimensions
        # into the token. The aggregate applies the placement matrix
        # to the (possibly cached) workpiece compute output, so a move
        # that leaves the compute cache untouched must still invalidate
        # the aggregate — otherwise the cached step ops are displayed
        # at their previous world position. Geometry-less inputs have
        # no placement.
        placements: list[Any] = []
        for _k, _t, wp in upstream:
            if wp is None:
                placements.append({"matrix": None, "size": [0, 0]})
            else:
                placements.append(
                    {
                        "matrix": workpiece_placement_matrix(wp),
                        "size": list(wp.size) if wp.size else [0, 0],
                    }
                )
        payload = {
            "kind": "step_aggregate",
            "step_uid": step.uid,
            "upstream": [[k, t] for k, t, _wp in upstream],
            "step_params": step.get_cache_params(),
            "spxf": canonical(step.per_step_transformers_dicts),
            "wpxf": canonical(step.per_workpiece_transformers_dicts),
            "position_sensitive": step.is_position_sensitive(),
            "placements": placements,
            # Transformer specs bake machine kinematics in at build
            # time (acceleration-aware merging, time estimates), so a
            # kinematics change must invalidate the aggregate cache.
            "machine": self._machine_params_payload(),
        }
        if step.is_position_sensitive():
            payload["stock_rev"] = self._stock_revision()
        return hash_int(payload)

    def _job_token(self, step_tokens: dict[str, int]) -> int:
        # The job aggregate concatenates the aggregate inputs' outputs
        # verbatim (identity placement at the job level). Its token
        # therefore folds in the per-input tokens and their order so
        # that any upstream change (workpiece move, target reorder,
        # transformer edit, step param change) propagates through to
        # the job/encode cache.
        payload: dict[str, Any] = {
            "kind": "job",
            "steps": self._job_token_steps(step_tokens),
        }
        return hash_int(payload)

    @staticmethod
    def _job_token_steps(step_tokens: dict[str, int]) -> list[list[Any]]:
        """The ordered step aggregate keys and tokens folded into it."""
        return [[key, token] for key, token in step_tokens.items()]

    def _step_stage(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
    ) -> StageSpec.Aggregate:
        """
        Build an aggregate :class:`StageSpec.Aggregate` for the step
        node.

        One :class:`AggregateGroup` per upstream workpiece compute node,
        wrapped by that workpiece's start / end markers.  Each input
        carries the workpiece's world placement matrix (scale normalised
        to ±1, sign preserved — absolute scale is handled via
        ``target_dimensions`` for scalable artifacts) and the
        workpiece's physical size as ``target_dimensions``.  Geometry-
        less inputs (``None`` workpiece) form a marker-less group with
        identity placement.

        Per-step transformers (e.g. ``MultiPassTransformer``,
        ``Optimize``) are resolved into typed Rust specs and attached
        to :attr:`AggregateSpec.transformers` so the Rust aggregate
        stage applies them after concatenation.  ``MachineParams`` is
        populated from the resolved machine so the aggregate's time
        estimate is correct.
        """
        groups: list[AggregateGroup] = []
        for wp_key, _token, wp in upstream:
            if wp is None:
                groups.append(
                    AggregateGroup(
                        start_markers=[],
                        inputs=[
                            AggregateInput(
                                source_key=wp_key,
                                placement_matrix=(
                                    Matrix.identity().to_4x4_list()
                                ),
                                uid=step.uid,
                            )
                        ],
                        end_markers=[],
                    )
                )
                continue
            placement = workpiece_placement_matrix(wp)
            target = wp.size
            inp = AggregateInput(
                source_key=wp_key,
                placement_matrix=placement,
                uid=wp.uid,
                target_dimensions=target,
            )
            start = Marker.WorkpieceStart(uid=wp.uid, _tag=True)
            end = Marker.WorkpieceEnd(uid=wp.uid, _tag=True)
            link_mode = LinkMode.none()
            if step.uses_global_state and self._machine.has_z_axis:
                link_mode = LinkMode.sequential(
                    safe_z=getattr(step, "safe_z", 2.0)
                )
            groups.append(
                AggregateGroup(
                    start_markers=[start],
                    inputs=[inp],
                    end_markers=[end],
                    link_mode=link_mode,
                )
            )
        spec = AggregateSpec(
            wrap_start=[],
            groups=groups,
            wrap_end=[],
            machine=self._machine_params(),
            transformers=self._build_transformer_specs(
                step.per_step_transformers_dicts,
                step=step,
            ),
        )
        return StageSpec.Aggregate(spec=spec)

    @staticmethod
    def _workflow_group(
        workflow: Workflow, entries: list[tuple[str, Step]]
    ) -> AggregateGroup | None:
        """One aggregate group per workflow, or None when it is empty."""
        step_inputs = [
            AggregateInput(
                source_key=key,
                placement_matrix=Matrix.identity().to_4x4_list(),
                uid=step.uid,
            )
            for key, step in entries
        ]
        if not step_inputs:
            return None
        return AggregateGroup(
            start_markers=[Marker.LayerStart(uid=workflow.uid, _tag=True)],
            inputs=step_inputs,
            end_markers=[Marker.LayerEnd(uid=workflow.uid, _tag=True)],
        )

    def _job_stage(
        self, doc: Doc, step_tokens: dict[str, int]
    ) -> StageSpec.Aggregate:
        """
        Build the final job aggregate :class:`StageSpec.Aggregate`.

        One :class:`AggregateGroup` per workflow, wrapped by
        ``LayerStart`` / ``LayerEnd`` markers keyed by the workflow's
        uid. Inputs follow each workflow's execution plan. The whole
        aggregate is wrapped by ``JobStart`` / ``JobEnd`` markers.
        ``MachineParams`` is populated from the resolved machine so the
        aggregate's time estimate is correct.
        """
        groups = [
            group
            for workflow in doc.workflows_in(self._setup_uids)
            for group in [
                self._workflow_group(
                    workflow,
                    [
                        (key, step)
                        for key, step, _wps in self._execution_keys(workflow)
                        if key in step_tokens
                    ],
                )
            ]
            if group is not None
        ]
        spec = AggregateSpec(
            wrap_start=[Marker.JobStart(_tag=True)],
            groups=groups,
            wrap_end=[Marker.JobEnd(_tag=True)],
            machine=self._machine_params(),
        )
        return StageSpec.Aggregate(spec=spec)
