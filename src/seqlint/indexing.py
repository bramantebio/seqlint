"""Utilities for converting models between 0-based and 1-based genomic indexing."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, TypeVar, cast

from pydantic import BaseModel

T = TypeVar("T", bound="IndexConvertibleMixin")


class IndexConvertibleMixin:
    """Mixin that adds 0-based <-> 1-based index conversion to Pydantic models.

    Converts all nested ``Location`` and ``CodonEntry`` instances (including inside
    lists, tuples, dicts, and nested ``IndexConvertibleMixin`` models) between
    Python-style 0-based half-open ``[start, end)`` intervals and bioinformatics-style
    1-based closed ``[start, end]`` intervals.
    """

    def to_one_based(self: T) -> T:
        """Return a copy of the model with 1-based closed ``[start, end]`` coordinates."""
        if getattr(self, "_indexing", None) == "one_based":
            return self

        model_copy = getattr(self, "model_copy", None)
        if not callable(model_copy):
            raise TypeError("IndexConvertibleMixin must be combined with pydantic.BaseModel")

        result = cast(T, model_copy(deep=True))

        def convert_to_one_based(obj: Any) -> Any:
            if hasattr(obj, "to_one_based"):
                return obj.to_one_based()
            return obj

        return result._convert_locations(convert_func=convert_to_one_based, indexing_mode="one_based")

    def to_zero_based(self: T) -> T:
        """Return a copy of the model with 0-based half-open ``[start, end)`` coordinates."""
        if getattr(self, "_indexing", None) != "one_based":
            return self

        model_copy = getattr(self, "model_copy", None)
        if not callable(model_copy):
            raise TypeError("IndexConvertibleMixin must be combined with pydantic.BaseModel")

        result = cast(T, model_copy(deep=True))

        def convert_to_zero_based(obj: Any) -> Any:
            if hasattr(obj, "to_zero_based"):
                return obj.to_zero_based()
            return obj

        return result._convert_locations(convert_func=convert_to_zero_based, indexing_mode="zero_based")

    def _convert_locations(
        self: T,
        convert_func: Callable[[Any], Any],
        indexing_mode: str | None = None,
    ) -> T:
        """Recursively convert all location-bearing fields in place on a copied model."""
        if indexing_mode is not None:
            object.__setattr__(self, "_indexing", indexing_mode)

        for field_name, field_value in self.__dict__.items():
            if field_name.startswith("_"):
                continue

            converted = self._convert_value(field_value, convert_func, indexing_mode)
            if converted is not field_value:
                object.__setattr__(self, field_name, converted)

        return self

    def _convert_value(
        self,
        value: Any,
        convert_func: Callable[[Any], Any],
        indexing_mode: str | None = None,
    ) -> Any:
        """Recursively convert a field value and any nested containers."""
        from seqlint.datatypes import CodonEntry, Location

        if isinstance(value, (Location, CodonEntry)):
            return convert_func(value)
        if isinstance(value, list):
            return [self._convert_value(item, convert_func, indexing_mode) for item in value]
        if isinstance(value, tuple):
            return tuple(self._convert_value(item, convert_func, indexing_mode) for item in value)
        if isinstance(value, dict):
            return {k: self._convert_value(v, convert_func, indexing_mode) for k, v in value.items()}
        if isinstance(value, BaseModel) and isinstance(value, IndexConvertibleMixin):
            return value._convert_locations(convert_func, indexing_mode)
        return value
