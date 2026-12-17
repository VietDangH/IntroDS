"""Strict, deterministic JSON; config files never import or execute Python."""
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints
import json
import math
from .base import ConfigurationError


def encode(value, path="config"):
    if is_dataclass(value) and not isinstance(value, type):
        names = {f.name for f in fields(value)}
        extra = set(vars(value)) - names
        if extra:
            raise ConfigurationError(f"{path}: unknown fields {sorted(extra)}")
        return {f.name: encode(getattr(value, f.name), f"{path}.{f.name}") for f in fields(value)}
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"{path}: nonfinite numbers cannot be serialized")
        return value
    if isinstance(value, (list, tuple)):
        return [encode(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise ConfigurationError(f"{path}: JSON object keys must be strings")
        return {k: encode(v, f"{path}.{k}") for k, v in value.items()}
    raise ConfigurationError(f"{path}: {type(value).__name__} is not serializable; register/inject Python implementations separately")


def decode(cls, value, path="config"):
    if cls is Any:
        return encode(value, path)
    origin, args = get_origin(cls), get_args(cls)
    if origin in (Union, UnionType):
        for option in args:
            try:
                return decode(option, value, path)
            except ConfigurationError:
                pass
        raise ConfigurationError(f"{path}: expected {cls}, got {value!r}")
    if is_dataclass(cls):
        if not isinstance(value, dict):
            raise ConfigurationError(f"{path}: expected an object for {cls.__name__}")
        known = {f.name for f in fields(cls)}
        if set(value) - known:
            raise ConfigurationError(f"{path}: unknown fields {sorted(set(value) - known)}")
        hints = get_type_hints(cls)
        return cls(**{k: decode(hints[k], v, f"{path}.{k}") for k, v in value.items()})
    if origin in (list, tuple):
        if not isinstance(value, (list, tuple)):
            raise ConfigurationError(f"{path}: expected an array")
        if origin is tuple and len(args) > 1 and args[-1] is not Ellipsis:
            if len(value) != len(args):
                raise ConfigurationError(f"{path}: expected {len(args)} elements")
            return tuple(decode(t, v, f"{path}[{i}]") for i, (t, v) in enumerate(zip(args, value)))
        result = [decode(args[0], v, f"{path}[{i}]") for i, v in enumerate(value)]
        return tuple(result) if origin is tuple else result
    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigurationError(f"{path}: expected an object")
        return {decode(args[0], k, path): decode(args[1], v, f"{path}.{k}") for k, v in value.items()}
    valid = ((cls is type(None) and value is None) or
             (cls is bool and type(value) is bool) or
             (cls is int and type(value) is int) or
             (cls is float and type(value) in (int, float)) or
             (cls is str and isinstance(value, str)))
    if not valid:
        raise ConfigurationError(f"{path}: expected {getattr(cls, '__name__', cls)}, got {value!r}")
    return value


def canonical_json(value):
    return json.dumps(encode(value), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ConfigurationError(f"Duplicate JSON configuration field: {key}")
            result[key] = value
        return result
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique,
            parse_constant=lambda value: (_ for _ in ()).throw(ConfigurationError(f"Invalid JSON number: {value}")))
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ConfigurationError(f"Invalid JSON configuration: {exc}") from exc

