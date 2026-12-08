from __future__ import annotations

import os
import sys
import importlib.util
import inspect
from typing import List, Type

from .adapters import PRESET_IDS
from .base import ModelInterface
from .registry import register_model


def discover_and_register_models(plugins_dir: str) -> List[Type[ModelInterface]]:
    """Load all .py files in plugins_dir and register the ModelInterface subclasses defined in them.

    Classes imported into a plugin file (for example a preset adapter it
    extends) and abstract classes are not registered. A class whose id is a
    preset id is reported as a load failure. Plugins are trusted local code.
    Returns the list of registered classes.
    """
    registered: List[Type[ModelInterface]] = []
    if not os.path.isdir(plugins_dir):
        return registered

    # appended, not prepended, so a plugin file cannot shadow other modules;
    # plugins can still import sibling files
    if plugins_dir not in sys.path:
        sys.path.append(plugins_dir)

    for fname in sorted(os.listdir(plugins_dir)):
        if not fname.endswith('.py') or fname.startswith('_'):
            continue
        fpath = os.path.join(plugins_dir, fname)
        mod_name = f"plugin_{os.path.splitext(fname)[0]}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, fpath)
            if not (spec and spec.loader):
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        except Exception as e:
            # keep discovery resilient: one broken plugin does not stop the others
            print(f"[WARNING] Failed to load plugin {fname}: {e}")
            continue
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if (not issubclass(obj, ModelInterface) or obj.__module__ != mod.__name__
                    or inspect.isabstract(obj)):
                continue
            model_id = getattr(obj, 'id', obj.__name__)
            if model_id in PRESET_IDS:
                print(f"[WARNING] Failed to load plugin {fname}: id '{model_id}' is reserved")
                continue
            register_model(obj)
            registered.append(obj)

    return registered
