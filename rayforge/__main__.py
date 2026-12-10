"""Allow running the application via ``python -m rayforge``."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
