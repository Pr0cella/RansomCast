from __future__ import annotations

from typing import Dict, Type

from .base import ModelInterface

_MODELS: Dict[str, Type[ModelInterface]] = {}


def register_model(model_cls: Type[ModelInterface]):
    key = getattr(model_cls, 'id', model_cls.__name__)
    _MODELS[key] = model_cls
    return model_cls


def get_model(key: str) -> Type[ModelInterface]:
    return _MODELS[key]


def list_models():
    return list(_MODELS.keys())
