import sys

from . import EXAMPLE_DIR, HARBOR_EXAMPLE_DIR

for _dir in (HARBOR_EXAMPLE_DIR, EXAMPLE_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
