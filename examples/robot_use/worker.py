"""Run one CPU episode. The parent process owns the Miles credentials."""

import json
import os
import sys


def main():
    # Keep stdout of third-party libraries and model code off the control channel.
    with os.fdopen(os.dup(1), "w") as channel:
        os.dup2(2, 1)

        def send(event):
            print(json.dumps(event), file=channel, flush=True)

        def request(observation, *, tools=None, system=None):
            send({"observation": observation, "tools": tools, "system": system})
            return json.loads(sys.stdin.readline())

        settings = json.loads(sys.stdin.readline())
        if sys.platform == "linux":
            from pyrualean.hosts.libero_scene import configure_rendering

            configure_rendering("cpu")
        if settings["interface"] == "fast-rua":
            from examples.robot_use.interfaces.fast_rua import run
        elif settings["interface"] == "pyrua-coder":
            from examples.robot_use.interfaces.pyrua_coder.worker import run
        else:
            from examples.robot_use.interfaces.motion import run

        try:
            result = run(settings, request)
        except Exception as error:
            send({"error": type(error).__name__})
            raise
        send({"result": result})


if __name__ == "__main__":
    main()
