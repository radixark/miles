"""Writes the start of a report on the forkserver's channel, then exits, when imported by a forkserver."""

import os
import sys

os.write(int(sys.argv[2]), b"\x80\x04\x95")  # a pickle cut short
os._exit(1)
