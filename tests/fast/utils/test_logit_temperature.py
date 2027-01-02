import pytest

from miles.utils.logit_temperature import logit_temperature


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [(0.7, 0.7), (1.2, 1.2), (2, 2.0), (1.0, None), (1, None), (0.0, None), (-1.0, None)],
)
def test_logit_temperature(temperature, expected):
    assert logit_temperature(temperature) == expected
