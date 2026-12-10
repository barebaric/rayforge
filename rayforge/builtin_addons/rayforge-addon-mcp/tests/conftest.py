"""Pytest configuration for the MCP addon tests.

The addon's integration tests run against a real ``DocEditor``, so
they reuse the application context and task manager fixtures from the
core test suite. Re-exporting them here makes pytest discover them in
this directory too.
"""

from tests.conftest import context_initializer, task_mgr

__all__ = ["context_initializer", "task_mgr"]
