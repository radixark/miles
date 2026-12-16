"""Starts a thread that the threading module does not track when imported, as a native thread pool would."""

import _thread
import time

_thread.start_new_thread(time.sleep, (3600,))
