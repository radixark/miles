"""PEAR consumes one complete JSON action with a delta for every robot quantity."""

import sys


def parse(call, schema):
    if call.keys() != schema.keys():
        raise ValueError("expected all robot parts")
    for part, fields in schema.items():
        changes = call[part]
        if not isinstance(changes, dict) or changes.keys() != set(fields):
            raise ValueError(f"expected all quantities of {part}")
        for value in changes.values():
            if type(value) not in (int, float) or not abs(value) <= sys.float_info.max:
                raise ValueError("all changes must be finite numbers")
    return call
