"""When a sampling temperature scales the logits, decided in one place.

The trainer scores ``logits / rollout_temperature`` and the rollout log-prob rescoring asks SGLang for the
same scaling; both must agree on when a temperature applies, so both read ``logit_temperature``.
"""


def logit_temperature(temperature: float) -> float | None:
    """The divisor the logits are scored with at this temperature, or None when they stay unscaled.

    0 means greedy sampling and 1 is the identity, so neither scales the logits.
    """
    temperature = float(temperature)
    if temperature > 0 and temperature != 1.0:
        return temperature
    return None
