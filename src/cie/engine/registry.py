"""Dynamic ForecastEngine plugin registry and Champion/Shadow/Baseline resolver."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, cast

from cie.domain.errors import EnginePluginError
from cie.domain.models import EngineRole
from cie.engine.spi import ForecastEngine


@dataclass
class RegisteredEngine:
    engine_plugin_id: str
    engine: ForecastEngine
    role: EngineRole
    instruments: set[str]
    horizons: set[int]
    params: dict[str, Any]


def _import_class(class_path: str) -> type[ForecastEngine]:
    if ":" not in class_path:
        raise EnginePluginError(f"Invalid engine class_path '{class_path}'; expected 'module:ClassName'")
    mod_name, cls_name = class_path.split(":", 1)
    try:
        mod = importlib.import_module(mod_name)
        cls = getattr(mod, cls_name)
        return cast(type[ForecastEngine], cls)
    except Exception as exc:
        raise EnginePluginError(f"Failed to load engine plugin '{class_path}': {exc}") from exc


class EngineRegistry:
    """Loads ForecastEngine plugins from declarative YAML without modifying core app code."""

    def __init__(self, entries: list[RegisteredEngine] | None = None) -> None:
        self._entries: dict[str, RegisteredEngine] = {e.engine_plugin_id: e for e in (entries or [])}

    @classmethod
    def from_configs(cls, configs: list[dict[str, Any]]) -> EngineRegistry:
        loaded: list[RegisteredEngine] = []
        for item in configs:
            plugin_id = str(item["engine_plugin_id"])
            cls_obj = _import_class(str(item["class_path"]))
            instance: ForecastEngine = cls_obj()
            # Ensure plugin instance reports configured id if generic
            if getattr(instance, "engine_id", "") != plugin_id:
                instance.engine_id = plugin_id
            loaded.append(
                RegisteredEngine(
                    engine_plugin_id=plugin_id,
                    engine=instance,
                    role=EngineRole(str(item.get("role", "SHADOW")).upper()),
                    instruments=set(item.get("instruments", [])),
                    horizons={int(h) for h in item.get("horizons", [1, 5, 20])},
                    params=dict(item.get("params", {})),
                )
            )
        # Resolve ensemble constituents if EnsembleCombinerEngine is registered
        reg = cls(loaded)
        for entry in loaded:
            setter = getattr(entry.engine, "set_registry", None)
            if callable(setter):
                setter(reg)
        return reg

    def get(self, engine_plugin_id: str) -> RegisteredEngine:
        if engine_plugin_id not in self._entries:
            raise EnginePluginError(f"Unknown engine_plugin_id '{engine_plugin_id}'")
        return self._entries[engine_plugin_id]

    def list_for_target(self, instrument_id: str, horizon_td: int) -> list[RegisteredEngine]:
        return [
            e
            for e in self._entries.values()
            if (not e.instruments or instrument_id in e.instruments) and horizon_td in e.horizons
        ]

    def all_engines(self) -> list[RegisteredEngine]:
        return list(self._entries.values())
