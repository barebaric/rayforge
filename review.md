# Review of PR #881 — four explicit workflow structures

Branch `feat/workflow-run-by-part` @ `21d5478a6` against `main` @ `76a467d2f`.
Reviewed by checking out the branch and verifying each claim below empirically;
findings marked "verified" were reproduced with a script against the branch code.

Overall: the plan-driven design (`execution_plan()` as the single contract,
format-agnostic pipeline) is sound, and the schema-migration discipline is
right. Most of my concerns below are that the new model now has *two* sources of
truth that can disagree, and nothing enforces their agreement.

---

## Blockers — data loss

### 1. Converting *into* `PartwiseWorkflow` silently deletes steps whose targets are groups or multi-part

`_adopt` (`rayforge/core/workflow_types.py:122-151`) only admits a step for a
target if the step's own `part_target_uids` intersects the target's expanded
**workpiece** uids:

```python
part_uids = [wp.uid for wp in source.target_workpieces(target_uid)]
...
if not set(step.part_target_uids) & set(part_uids):
    continue
```

A step targeting a group stores the *group's* uid, which never appears in
`part_uids`. Verified:

| Source | Converted to | Result |
| --- | --- | --- |
| Stepwise step → `[group.uid]` | Partwise | **0 steps, 1 target** |
| Simple* workflow (2 targets, 1 step) | Partwise | **0 steps, 2 targets** |

`SimpleWorkflow._adopt` deliberately clears step targets
(`workflow_types.py:204`), then Partwise can match nothing.

The conversion dialog calls itself undoable and warns only about *cloning* and
*broadening*. Silent total step loss is the worst outcome here; the user is told
"may clone steps", not "your steps will be discarded". Note the reverse
direction (Group-targeted Stepwise → Stepwise) works because it goes through the
base `_adopt`, so this is specific to `PartwiseWorkflow._adopt`.

### 2. The same base/override mismatch loses targets in the other direction

`SimpleWorkflow._adopt` and `PartwiseWorkflow._adopt` copy targets, but
`Workflow._adopt` (`workflow.py:332`) does not — it only clones steps. So
`SimplePartwiseWorkflow` → `StepwiseWorkflow` produces steps with
`part_target_uids == []`, and the plan is **empty** (verified).

The workflow looks intact in the tree and simply produces no job;
`has_runnable_steps()` is False, which then makes `can_generate_job()` False
with no explanation.

### 3. `Step.workpiece_uids` is a list-returning property — the alias is a trap

`rayforge/core/step.py:808-814` returns `list(self.part_target_uids)`, and the
setter replaces the list. That covers assignment and the legacy setter, but
every in-place mutation silently no-ops:

```python
step.workpiece_uids.append(uid)   # appends to a temporary, discarded
```

Verified. It currently works only because in-tree callers avoid mutation —
that's luck, and it's exactly the shape a third-party addon will get wrong.
`addons/.../calibration/builder.py:124` assigns (fine), but the alias is also
public API at plugin version 25 while the PR body claims the API is unchanged.
Either make the alias a real mutable view backed by `part_target_uids`, or don't
ship an alias whose no-op failure mode is invisible.

---

## Architectural concerns

### 4. `target_uids` is duplicated in three places and each copy drifts

- `Workflow.__init__` always creates `self.target_uids` (`workflow.py:82`), even
  though the class declares `has_targets = False`. So the base class carries
  dead state, and `PartwiseWorkflow`/`SimpleWorkflow` redundantly re-declare it
  (`workflow_types.py:55-56`, `166-167`).
- Real state lives in *both* `workflow.target_uids` and each step's
  `part_target_uids` for Partwise, with no invariant keeping them in sync.
  `steps_for_target` uses `step.part_target_uids == [uid]` — an exact
  single-element match (`workflow_types.py:83`). Therefore:
  - a Partwise step that somehow holds two targets is **silently never
    executed** (verified: `plan == []`, `has_runnable_steps() == False`), and
  - dragging a second part onto a Partwise step in the tree makes the step
    **vanish from the tree entirely** while still living in `workflow.steps`
    (verified).
- `set_target_uids` (`workflow_types.py:60-64`, `171-175`) replaces the list
  without touching step targets, so a programmatic reorder/retarget orphans
  every step: steps survive in `workflow.steps`, produce no run, and are
  invisible in the Partwise tree. `remove_target` does clean up its steps;
  `set_target_uids` does not — that asymmetry is a bug.
- `Workflow.remove_target` (`workflow.py:380`) and
  `PartwiseWorkflow.remove_target` (`workflow_types.py:73`) have **different
  semantics under the same name** (strip uid from steps vs. delete the steps).
  `remove_target` also has no undoable command wrapper (`WorkflowCmd` has
  `add_target` but no `remove_target`), so any future caller will mutate without
  undo.

### 5. `_default_step_targets` prefers groups, which quietly changes what new steps do

`workflow.py:226-244` returns `doc.content_items` — top-level Groups *and*
WorkPieces. So adding a step to a document whose parts are grouped assigns the
*group* uid, not the part uids. That is a behavior change from `main` (which
always used `doc.all_workpieces`) and it's the path that feeds bug #1. It also
makes step targets depend on grouping state rather than on what the user sees in
the step's parts list.

### 6. `has_targets` as a `ClassVar` with an instance copy invites divergence

`has_targets=True` classes still store steps' targets, and
`ordered_target_uids()` (`workflow.py:292-307`) picks one of the two lists based
on a class flag. That's the concrete shape of the `children`/`target_uids`
worry: two navigable paths to "the targets", where one is authoritative
depending on type. A single `targets()` accessor that subclasses implement
(returning `self.target_uids` or deriving from steps) would remove the flag and
the duplicated attribute.

### 7. Execution order for geometry-less steps differs per structure, undocumented

`PartwiseWorkflow.execution_plan` emits *all* `needs_workpieces=False` steps
first, then all target runs (`workflow_types.py:105-119`).
`SimplePartwiseWorkflow` does the same (`workflow_types.py:242-255`). Verified
with a `CommandStep`:

```
partwise      : ['Command', 'Cut']   # Command listed second
simple partwise: ['Command', 'Cut']
simple stepwise: ['Cut', 'Command']
```

A user reordering a Command step inside a Partwise workflow sees no change in
output order. That's a real functional regression for the "inject raw machine
code at a workflow position" use case documented in `command_step.py`.

### 8. `SimpleWorkflow` is instantiable but inert

It's not registered, yet `to_dict` writes `workflow_type: "SimpleWorkflow"`, and
it has no `execution_plan` override — so a bare instance's plan is `[]` while
`workpieces` is populated (verified). Loading such a file silently downgrades to
`StepwiseWorkflow` and drops `target_uids` (verified round-trip). Either make it
abstract or register it.

### 9. Unregistered/unknown `workflow_type` silently degrades to Stepwise and rewrites itself

`Workflow.from_dict` (`workflow.py:126-131`) falls back to `StepwiseWorkflow`
for any unknown type, and `to_dict` then stamps `StepwiseWorkflow` — a plugin-
or newer-version workflow is silently converted and permanently un-round-
trippable (verified: `workflow_type: "PluginFancy"` → reloads and re-saves as
`StepwiseWorkflow`, with its data buried in `extra`). Steps handle this
correctly via `_original_step_type`; workflows don't. Given `workflow_type` is a
forward-compat discriminator, this deserves at least a warning and probably
preservation of the original type name.

### 10. Schema v2 migration has no tests and drops data it doesn't migrate

`_migrate_v1_to_v2` (`doc_schema.py:467-489`) unconditionally `pop`s
`workpiece_uids` and `generated_workpiece_uid`, and the two tests that covered
the legacy `generated_workpiece_uid` path were deleted from
`tests/core/test_step.py` rather than moved. `tests/core/test_doc_schema.py` has
no v1→v2 test at all (grep for `part_target_uids`/`workflow_type` in tests finds
only `test_step.py`/`test_workflow.py`). The PR body claims "v2→v3 migration"
coverage, but the version is 2 and no such test exists.

Also: `run_by_part` is silently swallowed as a known key (`workflow.py:144`) with
no migration reading it — the PR description says the old flag maps to
`PartwiseWorkflow`, but no code does that.

### 11. Removing a part or group leaves dangling target uids forever

`remove_items` is generic (`edit_cmd.py:227-255`); nothing prunes
`workflow.target_uids` or `step.part_target_uids`. Today that's benign because
`expand_targets` skips unresolvable uids, but a Partwise workflow whose target
disappears keeps an empty target row in `target_uids` indefinitely and
`PartwiseWorkflow.execution_plan` will skip it while `steps_for_target` still
owns its steps. Serialization then persists dead uids.

---

## Other issues

### 12. Consumers still interpret `step.workpiece_uids` as workpiece uids

These files were *not* touched by the PR and now see group uids in that list:

- `ui_gtk/sim3d/scene_presenter.py:1196` — `_setup_for_workpiece` won't find a
  setup for a part inside a group target, so rotary/world-matrix mapping falls
  back to defaults.
- `ui_gtk/canvas2d/surface.py:1082` — `_get_handle_color` intersects with
  expanded part uids, so group-targeted steps lose their workflow color on
  handles.
- `ui_gtk/actions.py:1097` — `_has_assigned_step` returns False for
  group-targeted steps, disabling tab actions for those parts.
- `addons/.../levels_adapter.py:105` — `step.selected_workpieces(workflow.workpieces)`
  is now group-blind; the histogram will be empty for group targets.
- `doceditor/split_cmd.py:186-200` — rewrites only the step's own uid; a part
  split inside a group target isn't handled, and `workpiece_uids` here is a
  *group* uid.

`selected_workpieces` itself documents "Group targets are not expanded here"
(`step.py:822-824`) but every remaining caller expects expansion. That's a
footgun the PR created without updating callers.

### 13. `_workflow_group` relies on dict insertion order for output order

`_job_token_steps` folds `step_tokens.items()` in insertion order
(`aggregate.py:180-185`), and `_job_stage` filters with
`if key in step_tokens` (`aggregate.py:305-312`). Correct today because
`_execution_keys` walks the plan in order, but the ordering guarantee now lives
in a `dict` rather than being explicit. The docstring says "Inputs follow each
workflow's execution plan" — it's true by construction, not by contract.

### 14. `Step.clone()` re-enters serialization on every conversion, and drops children

`clone` = `Step.from_dict(deepcopy(self.to_dict()))` (`step.py:830-839`).
`to_dict` writes `children`, `from_dict` never restores them (verified: a step
with a child clones with 0 children). If any step type ever gains children this
silently loses them. It's also an odd dependency: conversion correctness now
depends on every installed addon's `to_dict`/`from_dict` being complete and side-
effect free. `deepcopy` of `Matrix` happens to work, but `DocItem.duplicate`
previously proved the more careful `copy.deepcopy` route.

### 15. `ReplaceWorkflowCommand` bypasses `Doc`'s child bookkeeping style, and leaves the dialog open on a stale workflow

`_replace` calls `doc.set_children(...)` (`workflow_cmd.py:44-48`) which does
disconnect/reconnect the per-step-transformer signals for *all* workflows rather
than touching one item; a `ListItemCommand` equivalent would be narrower and
consistent with every other workflow command.

More importantly, `WorkflowSettingsDialog._on_convert_response` calls
`convert_workflow` then `self.close()` (`workflow_settings_dialog.py:356-362`) —
but the dialog's `self.workflow` still points at the replaced object, and
`_on_destroy` disconnects signals from it. Undoing the conversion while the
settings dialog is open was not tested; there's no
`test_workflow_settings_dialog` coverage for the Structure combo (the file
exists but the PR adds no test).

### 16. Small ones

- `NodeSpec.row_id` (`specs.py:32`) is populated only by `WorkflowListNode` and
  read by nothing — `TreeWidget.find_row` still matches on `spec.uid`
  (`tree.py:162-166`). Dead field; either use it for the collision-prone
  `f"{workflow.uid}:{name}"` pseudo-uids or drop it.
- `WorkflowRegistry.get_by_typelabel` is never called (the registry's own
  docstring advertises it).
- `DESCRIPTION` is populated for all four classes but only surfaced in
  `_structure_entries()`, and the values never reach the combo row (only
  `TYPELABEL` does); `_structure_entries` is recomputed on every call
  (`workflow_settings_dialog.py:21-26`).
- `NodeSpec` docstring lists kinds but not `"target"`/`"workflow_list"`
  (`specs.py:13-15`), and the frozen dataclass gained positional fields
  `row_id`/`tag` in the middle — no current positional callers, but this is a
  public-ish dataclass.
- `StepNode.build_rows` (`step_node.py:61-84`) is now dead: `WorkflowNode.build_rows`
  inlines the same logic. `step_parts`/`_has_parts` were removed, so this is
  leftover.
- `Workflow.add_step(step, target_uid)` accepts and ignores `target_uid` in the
  base class (`workflow.py:221-224`) while `PartwiseWorkflow` honors it — a
  signature that lies.
- `_derived_step_uid` (`workflow_types.py:258-264`) is deterministic in
  `(step_uid, target_uid)`, so cloning the same workflow twice produces
  colliding uids across the two copies. `Workflow.from_workflow` keeps
  `source.uid` too, so the converted workflow and its undo counterpart share a
  uid — that's intentional for replace, but it means `duplicate()` of a
  converted workflow can collide.
- PR body says "Document schema bumps to v3 … Plugin API is bumped to 26 and
  builtin addon manifests are updated", and lists
  `workflow-settings.webp`/`main-standard.webp` regeneration and website
  translations. The branch has `CURRENT_DOC_SCHEMA_VERSION = 2`,
  `PLUGIN_API_VERSION = 25` with manifests still at 25, no `.webp` changes, and
  no `website/i18n` changes. Only `website/docs/features/multi-layer.md` was
  updated — so `website/docs/ui/main-window.md` and the seven translations the
  body claims are missing, which violates the AGENTS.md rule for user-visible
  behavior changes.

---

## What I'd fix before merge

The three conversion paths in #1–#2 and the `set_target_uids`/`steps_for_target`
orphan bugs in #4 are correctness bugs that destroy user data or silently
produce empty jobs; they need fixes plus tests for every Src→Dst structure pair.
Then either collapse `target_uids` into one accessor (#4/#6) or add an invariant
assertion, since the current split is what makes #1/#4 possible. #12 should be a
single helper on `Workflow` (e.g. `step_runs(step)` returning expanded
workpieces) that all six consumers use, so group targets aren't re-implemented
six ways.

Recommendation: **request changes**. The core abstraction is worth keeping; the
conversions and the duplicated target state are not ready.
