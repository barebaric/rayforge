"""Cache-invalidation contract for stock-reading transformers.

A transformer that reads the workpiece's position or the stock boundary
through its ``to_spec`` arguments changes its output when the part is
moved or the stock is resized. The pipeline only folds the workpiece
transform and stock revisions into the compute token when the step
declares a position-sensitive transformer
(:meth:`~rayforge.core.step.Step.is_position_sensitive`), and that flag
is the union of the ``POSITION_SENSITIVE`` attributes of the step's
per-workpiece transformers.

Forgetting the attribute therefore yields a silently stale toolpath: the
crop keeps its old region after the part moves, with no exception and no
log line. Nothing about a transformer's structure says whether it reads
position, so this is checked for the transformers that actually do.
"""

import ast
import inspect

from rayforge.pipeline.transformer.base import OpsTransformer
from rayforge.pipeline.transformer.registry import transformer_registry

#: The parameter name ``to_spec`` receives the stock geometry under.
STOCK_PARAM = "stock_geometries"


def _references_stock(function) -> bool:
    """Whether *function*'s body uses the ``stock_geometries`` name.

    Parsed from the source rather than by calling, because a spec built
    with empty stock looks identical to one that ignores the argument.
    Only the body is searched, so the parameter's own declaration in the
    signature does not count.
    """
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return False
    try:
        tree = ast.parse(inspect.cleandoc(source))
    except SyntaxError:
        return False
    func = next(
        (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)),
        None,
    )
    if func is None:
        return False
    return any(
        isinstance(node, ast.Name) and node.id == STOCK_PARAM
        for node in ast.walk(func)
    )


def _to_spec_reads_stock(transformer_cls: type) -> bool:
    to_spec = transformer_cls.to_spec
    if to_spec is OpsTransformer.to_spec:
        return False
    return _references_stock(to_spec)


def test_stock_reading_transformers_declare_position_sensitive():
    """A transformer that reads stock must declare the dependency.

    Only a declaration folds the workpiece transform and stock revisions
    into the compute token, so an undeclared reader returns a cached
    toolpath computed for the old geometry.
    """
    offenders = [
        name
        for name, cls in transformer_registry.all_classes().items()
        if _to_spec_reads_stock(cls) and not cls.POSITION_SENSITIVE
    ]
    assert offenders == [], (
        "These transformers read the stock geometry in to_spec but do "
        f"not declare POSITION_SENSITIVE: {offenders}"
    )


def test_the_check_distinguishes_readers_from_non_readers():
    """The detector separates a real reader from one that ignores stock.

    Without this, a broken detection would make the contract above pass
    for the wrong reason.
    """
    crop = transformer_registry.get("CropTransformer")
    smooth = transformer_registry.get("Smooth")
    assert crop is not None and smooth is not None

    assert _to_spec_reads_stock(crop)
    assert crop.POSITION_SENSITIVE
    assert not _to_spec_reads_stock(smooth)
