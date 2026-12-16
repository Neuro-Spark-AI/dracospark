import sys
from types import ModuleType

import pytest

from benchmarks.patched_engine import _SITES, require_patched


def install(monkeypatch, name, **attributes):
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        path = ".".join(parts[:i])
        monkeypatch.setitem(sys.modules, path, ModuleType(path))
    for key, value in attributes.items():
        setattr(sys.modules[name], key, value)


@pytest.mark.parametrize("model", sorted(_SITES))
def test_unpatched_engine_is_refused(monkeypatch, model):
    module, name = _SITES[model]
    install(monkeypatch, module)
    with pytest.raises(SystemExit, match="does not include"):
        require_patched(model)
    install(monkeypatch, module, **{name: None})  # patched, opt-in flag unset
    with pytest.raises(SystemExit, match="disabled"):
        require_patched(model)


@pytest.mark.parametrize("model", sorted(_SITES))
def test_patched_engine_is_accepted(monkeypatch, model):
    module, name = _SITES[model]
    site = object()
    install(monkeypatch, module, **{name: site})
    assert require_patched(model) is site
