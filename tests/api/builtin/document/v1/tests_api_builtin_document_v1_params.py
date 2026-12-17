"""Tests for the ``document`` v1 parameter objects."""

from typing import cast

import pytest

from rayforge.core.api.builtin.document.v1.params import (
    DeleteItemsParams,
    ImportFileParams,
    ImportMode,
    TransformItemsParams,
)


def test_import_params_require_a_path():
    with pytest.raises(ValueError, match="path"):
        ImportFileParams(path="")


def test_import_params_reject_an_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        ImportFileParams(path="/tmp/a.svg", mode=cast(ImportMode, "sideways"))


def test_import_params_require_positive_dimensions():
    with pytest.raises(ValueError, match="width"):
        ImportFileParams(path="/tmp/a.svg", width=0)


def test_transform_params_require_targets():
    with pytest.raises(ValueError, match="uids"):
        TransformItemsParams(uids=())


def test_transform_params_require_a_change():
    with pytest.raises(ValueError, match="Nothing to change"):
        TransformItemsParams(uids=("a",))


def test_transform_params_require_positive_dimensions():
    with pytest.raises(ValueError, match="height"):
        TransformItemsParams(uids=("a",), height=-1)


def test_delete_params_require_targets():
    with pytest.raises(ValueError, match="uids"):
        DeleteItemsParams(uids=())
