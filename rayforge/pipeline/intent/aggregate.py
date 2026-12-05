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

    def _build_step_aggregates(
        self,
        workflows: list[Workflow],
        step_compute_inputs: dict[
            str, list[tuple[str, int, WorkPiece | None]]
        ],
        nodes: list[NodeRequest],
    ) -> dict[str, int]:
        """Builds the per-step aggregate nodes and returns their tokens."""
        step_tokens: dict[str, int] = {}
        for workflow in workflows:
            for step in workflow.steps:
                if not step.enabled:
                    continue
                upstream = step_compute_inputs.get(step.uid, [])
                if not upstream:
                    continue
                self._build_step_node(step, upstream, nodes)
                step_tokens[step.uid] = self._aggregate_token(step, upstream)
        return step_tokens

    def _build_step_node(
        self,
        step: Step,
        upstream: list[tuple[str, int, WorkPiece | None]],
        out: list[NodeRequest],
    ) -> None:
        key = step_key(step.uid)
        token = self._aggregate_token(step, upstream)
        stage = self._step_stage(step, upstream)
        # The step aggregate output is only consumed by the job
        # aggregate during a single run, so it is not worth caching:
        # caching would retain a full extra copy of the step's command
        # buffer between builds.
        out.append(self._make_request(key, token, stage, cacheable=False))

    def _build_job_node(
        self,
        doc: Doc,
        out: list[NodeRequest],
        step_tokens: dict[str, int],
    ) -> None:
        key = job_key()
        token = self._job_token(doc, step_tokens)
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

    def _job_token(self, doc: Doc, step_tokens: dict[str, int]) -> int:
        # The job aggregate concatenates the step aggregates' outputs
        # verbatim (identity placement at the job level). Its token
        # therefore folds in the per-step aggregate tokens so that any
        # upstream change (workpiece move, transformer edit, step
        # param change) propagates through to the job/encode cache.
        payload: dict[str, Any] = {
            "kind": "job",
            "steps": self._job_token_steps(doc, step_tokens),
        }
        return hash_int(payload)

    @staticmethod
    def _job_token_steps(
        doc: Doc, step_tokens: dict[str, int]
    ) -> list[dict[str, Any]]:
        """The per-step payloads folded into the job token."""
        payloads = []
        for workflow in doc.workflows_in(None):
            for step in workflow.steps:
                if not step.enabled or step.uid not in step_tokens:
                    continue
                payloads.append(
                    {
                        "step_uid": step.uid,
                        "step_token": step_tokens.get(step.uid, 0),
                        "step_params": step.get_cache_params(),
                        "spxf": canonical(step.per_step_transformers_dicts),
                    }
                )
        return payloads

    def _link_mode(self, step: Step) -> LinkMode:
        """The inter-input link the step asks for, on this machine.

        The step decides the mode; the machine decides whether it can
        be honoured. A machine without a Z axis cannot retract, so a
        step's request to link sequentially degrades to no linking
        rather than emitting a lift command the machine cannot run.
        """
        mode = step.aggregate_link_mode()
        if mode.tag == "sequential" and not self._machine.has_z_axis:
            return LinkMode.none()
        return mode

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

        Each group's :attr:`AggregateGroup.link_mode` comes from the
        step itself (see :meth:`~rayforge.core.step.Step.aggregate_link_mode`):
        the aggregate does not decide whether a step may concatenate
        its workpiece paths directly or must retract between them.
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
            groups.append(
                AggregateGroup(
                    start_markers=[start],
                    inputs=[inp],
                    end_markers=[end],
                    link_mode=self._link_mode(step),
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
        workflow: Workflow, step_tokens: dict[str, int]
    ) -> AggregateGroup | None:
        """One aggregate group per workflow, or None when it is empty."""
        step_inputs = [
            AggregateInput(
                source_key=step_key(step.uid),
                placement_matrix=Matrix.identity().to_4x4_list(),
                uid=step.uid,
            )
            for step in workflow.steps
            if step.enabled and step.uid in step_tokens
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
        uid, containing one :class:`AggregateInput` per visible step
        in that workflow that has workpiece compute nodes upstream
        (i.e. is present in *step_tokens*). The whole aggregate is
        wrapped by ``JobStart`` / ``JobEnd`` markers. ``MachineParams``
        is populated from the resolved machine so the aggregate's time
        estimate is correct.
        """
        groups = [
            group
            for workflow in doc.workflows_in(self._setup_uids)
            for group in [self._workflow_group(workflow, step_tokens)]
            if group is not None
        ]
        spec = AggregateSpec(
            wrap_start=[Marker.JobStart(_tag=True)],
            groups=groups,
            wrap_end=[Marker.JobEnd(_tag=True)],
            machine=self._machine_params(),
        )
        return StageSpec.Aggregate(spec=spec)
