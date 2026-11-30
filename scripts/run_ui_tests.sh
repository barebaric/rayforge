#!/bin/bash
# Runs the UI test suite.
#
# Heavyweight MainWindow tests are built one at a time: constructing
# several of them in parallel makes each construction an order of
# magnitude slower on CI desktops. The remaining UI tests stay parallel.
set -e

PYTHON_EXEC="${PYTHON_EXEC:-python}"

echo "--- Heavyweight UI tests (serial) ---"
$PYTHON_EXEC -m pytest -v -ra -m "ui" -n 0 --durations=20 \
    tests/ui_gtk/test_mainwindow.py "$@"

echo "--- Remaining UI tests (parallel) ---"
$PYTHON_EXEC -m pytest -v -ra -m "ui" -n auto --durations=20 \
    --ignore=tests/ui_gtk/test_mainwindow.py "$@"
