"""Context keys the built-in document APIs require."""

#: The editor and the callable that marshals work to the main thread.
BASE_CONTEXT = frozenset({"editor", "run_on_main"})
