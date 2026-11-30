#!/bin/bash
# This script runs the test suite in the configured MSYS2 environment.
set -e

# Ensure the MSYS2 environment is configured.
if [ ! -f .msys2_env ]; then
    echo "FATAL: .msys2_env file not found. Please run 'bash scripts/win/win_setup.sh' first."
    exit 1
fi

# Load the environment variables (MSYS2_PATH, PKG_CONFIG_PATH, etc.)
source .msys2_env

# Define the Python executable for convenience
PYTHON_EXEC="$MSYS2_PATH/ucrt64/bin/python"

echo "--- Running Backend Tests ---"
$PYTHON_EXEC -m pytest -v -ra -m "not ui and not stress" -n auto --log-cli-level=DEBUG --log-cli-format='%(asctime)s [%(levelname)8s] %(message)s' --log-cli-date-format='%Y-%m-%d %H:%M:%S' "$@"

echo "--- Running Stress Tests ---"
$PYTHON_EXEC -m pytest -v -ra -m "stress" --log-cli-level=DEBUG --log-cli-format='%(asctime)s [%(levelname)8s] %(message)s' --log-cli-date-format='%Y-%m-%d %H:%M:%S' "$@"

echo "--- Running UI Tests ---"
rm -rf .test-timings
RAYFORGE_TEST_TIMING=1 $PYTHON_EXEC -m pytest -v -ra -m "ui" -n auto --durations=20 --log-cli-level=DEBUG --log-cli-format='%(asctime)s [%(levelname)8s] %(message)s' --log-cli-date-format='%Y-%m-%d %H:%M:%S' "$@"

echo "--- Profiling MainWindow Setup ---"
RAYFORGE_TEST_TIMING=1 RAYFORGE_PROFILE_MAINWINDOW=1 $PYTHON_EXEC \
    -m pytest -q -m ui -n 0 --log-cli-level=ERROR \
    -k test_sidebar_shows_all_parts_regardless_of_setup "$@"

if [ -d .test-timings ]; then
    echo "--- UI Fixture Phase Timings ---"
    cat .test-timings/*.log
    echo "--- MainWindow Profile ---"
    cat .test-timings/profile-*.txt 2>/dev/null || true
fi

echo "✅ All tests passed."
