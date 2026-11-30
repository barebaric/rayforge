#!/bin/bash
# Runs the UI test suite.
#
# MainWindow tests are heavyweight and leave GObject signal cycles in
# the process, so each later window is built more slowly. Run them in
# small chunks, each in a fresh process, and keep the remaining UI tests
# parallel. Building several MainWindows at once is also much slower, so
# the chunks run serially.
set -e

PYTHON_EXEC="${PYTHON_EXEC:-python}"
CHUNK_SIZE="${UI_HEAVY_CHUNK_SIZE:-8}"

echo "--- Heavyweight UI tests (serial chunks of $CHUNK_SIZE) ---"
heavy_tests=()
while IFS= read -r test_id; do
    heavy_tests+=("$test_id")
done < <(
    $PYTHON_EXEC -m pytest --collect-only -q -m "ui" \
        tests/ui_gtk/test_mainwindow.py 2>/dev/null | grep '::'
)
for ((i = 0; i < ${#heavy_tests[@]}; i += CHUNK_SIZE)); do
    $PYTHON_EXEC -m pytest -v -ra -m "ui" -n 0 --durations=10 \
        "${heavy_tests[@]:i:CHUNK_SIZE}" "$@"
done

echo "--- Remaining UI tests (parallel) ---"
$PYTHON_EXEC -m pytest -v -ra -m "ui" -n auto --durations=20 \
    --ignore=tests/ui_gtk/test_mainwindow.py "$@"
