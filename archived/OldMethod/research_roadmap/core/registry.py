"""Instance-owned extension registries; no process-global plugin state."""
class Registry:
    def __init__(self):
        self._items = {}

    def register(self, name, implementation, *, replace=False):
        if not name or (name in self._items and not replace):
            raise ValueError(f"Empty or already registered extension: {name!r}")
        if not callable(implementation):
            raise TypeError("Extensions must be callable")
        self._items[name] = implementation
        return self

    def get(self, name):
        if name not in self._items:
            raise ValueError(f"Unregistered extension {name!r}; available={sorted(self._items)}")
        return self._items[name]

    def describe(self):
        from ..configuration.resources import binding_description
        return {name: binding_description(value) for name, value in sorted(self._items.items())}

