"""Tests for the CUA example, which lives outside this tree and builds on the Harbor example.

conftest puts both example dirs on sys.path so their modules import by bare name, the way a rollout loads them.
"""

from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parents[5] / "examples" / "experimental"
EXAMPLE_DIR = EXAMPLES_DIR / "cua"
HARBOR_EXAMPLE_DIR = EXAMPLES_DIR / "harbor"
