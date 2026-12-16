"""Starts a short-lived child process when imported, as a module that launches a helper at import would."""

import subprocess
import sys

_HELPER = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.5)"])
