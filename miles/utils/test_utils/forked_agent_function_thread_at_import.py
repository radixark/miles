"""Starts a thread when imported, so a forkserver that preloads it cannot fork safely."""

import threading
import time

threading.Thread(target=time.sleep, args=(3600,), daemon=True).start()
