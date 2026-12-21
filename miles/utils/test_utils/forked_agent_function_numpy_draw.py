"""Imports numpy's global random generator at import, as an agent stack would, and draws from it."""

import numpy.random


async def draw(**kwargs) -> float:
    return float(numpy.random.random_sample())
