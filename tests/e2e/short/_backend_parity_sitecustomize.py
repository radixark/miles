"""`_backend_parity.py` copies this as `sitecustomize.py` into the import path it hands the launch.

Every Python process that has that path imports it at startup, and an SGLang engine among them
records what reached it.
"""

from tests.e2e.short._backend_parity_probe import record_engine

record_engine()
