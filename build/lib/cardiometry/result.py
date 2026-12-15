import json
from cardiometry.types import UnitFloat
from cardiometry.evaluation import FunctionEvaluation, MappingStackEvaluation
from typing import Any, Iterator


class Result:
    def __init__(
        self, evaluation: FunctionEvaluation | MappingStackEvaluation, prefix: str | None = None
    ) -> None:
        self.evaluation = evaluation
        self.prefix = (
            evaluation.__class__.__name__.replace('Evaluation', '').replace('LAX', '')
            if prefix is None else prefix
        )

        def call_if_callable(x):
            return x() if callable(x) else x

        self._store = {
            f'{self.prefix}{k}': call_if_callable(getattr(evaluation, k))
            for k in evaluation.result
        }

    def __repr__(self) -> str:
        return repr(self._store)

    def __getitem__(self, key: str) -> object:
        return self._store[key]

    def __contains__(self, key: str) -> bool:
        return key in self._store

    def __iter__(self) -> Iterator[tuple[str, object]]:
        yield from self._store.items()

    @property
    def json(self) -> str:
        return json.dumps(
            {k: Result.serialize(v) for k, v in self._store.items()}, allow_nan=True
        )

    @property
    def formatted(self) -> dict[str, Any]:
        return Result.flatten_dict(self._store)

    @staticmethod
    def serialize(v: Any) -> Any | dict[str, Any]:
        if isinstance(v, UnitFloat):
            return {k2: Result.serialize(v2) for k2, v2 in v.__dict__.items()}
        if isinstance(v, dict):
            return {k2: Result.serialize(v2) for k2, v2 in v.items()}
        return v

    @staticmethod
    def flatten_dict(dictionary: dict, parent_key: str = '') -> dict[str, Any]:
        items = {}
        for key, value in dictionary.items():
            new_key = f'{parent_key}{key}' if parent_key else key
            if isinstance(value, dict):
                items |= Result.flatten_dict(value, new_key)
            elif isinstance(value, UnitFloat):
                items |= {f'{new_key} [{value.unit}]': value.value}
            else:
                items[new_key] = value
        return items
