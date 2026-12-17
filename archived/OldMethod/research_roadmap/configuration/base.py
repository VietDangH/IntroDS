"""Dependency-free configuration primitives; no pipeline imports."""
from dataclasses import dataclass


class ConfigurationError(ValueError):
    pass


@dataclass
class ConfigNode:
    def to_dict(self):
        from .serialization import encode
        return encode(self)

    def validate(self):
        from .validation import validate_node
        validate_node(self)
        return self

