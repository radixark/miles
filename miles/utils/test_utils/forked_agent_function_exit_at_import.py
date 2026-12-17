"""Exits the process that imports it, as an out-of-memory kill would, the first time it is imported."""

import os
from pathlib import Path

MARKER_ENV = "MILES_TEST_EXIT_AT_IMPORT_MARKER"

if not (marker := Path(os.environ[MARKER_ENV])).exists():
    marker.touch()
    os._exit(1)
