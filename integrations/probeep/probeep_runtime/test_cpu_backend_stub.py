"""The control-plane host shim must distinguish a checkout namespace from MATE."""
import importlib.machinery
from pathlib import Path
import runpy
import sys
import types

import pytest


def test_namespace_checkout_does_not_hide_cpu_contracts(monkeypatch, tmp_path):
    mate = types.ModuleType("mate")
    mate.__path__ = [str(tmp_path)]
    mate.__spec__ = importlib.machinery.ModuleSpec("mate", None, is_package=True)
    monkeypatch.setitem(sys.modules, "mate", mate)
    monkeypatch.delitem(sys.modules, "mate.deep_gemm", raising=False)
    runpy.run_path(str(Path(__file__).with_name("conftest.py")))
    assert isinstance(mate.deep_gemm, types.ModuleType)


def test_real_backend_is_not_replaced_by_host_stub(monkeypatch):
    mate = types.ModuleType("mate")
    mate.__file__ = "/installed/mate/__init__.py"
    mate.deep_gemm = object()
    backend = mate.deep_gemm
    monkeypatch.setitem(sys.modules, "mate", mate)
    runpy.run_path(str(Path(__file__).with_name("conftest.py")))
    assert mate.deep_gemm is backend


def test_broken_real_backend_is_not_masked(monkeypatch):
    mate = types.ModuleType("mate")
    mate.__file__ = "/installed/mate/__init__.py"
    monkeypatch.setitem(sys.modules, "mate", mate)
    monkeypatch.delitem(sys.modules, "mate.deep_gemm", raising=False)
    with pytest.raises(ImportError):
        runpy.run_path(str(Path(__file__).with_name("conftest.py")))
