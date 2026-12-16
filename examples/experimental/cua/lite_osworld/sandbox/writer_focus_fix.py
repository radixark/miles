"""Press Escape once after a Lite.OSWorld task setup that presses F6.

CUA-Lite 2af6926's synthesized Writer setups (and 21 Impress ones) end with F6 to leave a Release Notes infobar that its
reset now suppresses, so F6 takes focus out of the document and the agent's first click is lost. None of the 117
held-out tasks presses F6.
"""

from __future__ import annotations

import logging

from lite.gym.envs.lite.osworld.src.utils import setup

logger = logging.getLogger(__name__)

F6 = {"type": "key", "parameters": {"key": "F6"}}
ESCAPE = {"type": "key", "parameters": {"key": "Escape"}}


def install() -> None:
    original = setup.dispatch_actions
    if getattr(original, "miles_writer_focus_fix", False):  # config-access-exempt: only our wrapper carries the marker
        return

    async def dispatch_actions(computer, actions, cache_dir="/tmp"):
        await original(computer, actions, cache_dir=cache_dir)
        if F6 in actions:
            await original(computer, [ESCAPE, {"type": "sleep", "parameters": {"seconds": 0.3}}], cache_dir=cache_dir)
            logger.info("writer_focus_fix: pressed Escape after a setup of %d steps that pressed F6", len(actions))

    dispatch_actions.miles_writer_focus_fix = True
    setup.dispatch_actions = dispatch_actions
