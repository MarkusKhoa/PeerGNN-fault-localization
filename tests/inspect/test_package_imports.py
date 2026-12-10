"""Smoke tests that the locked root package layout is importable."""

from __future__ import annotations


def test_root_packages_import() -> None:
    import data
    import eval as eval_pkg
    import inspection
    import metrics
    import models
    import models.baselines
    import models.proposed
    import training

    assert data.__doc__
    assert eval_pkg.__doc__
    assert inspection.discover_data_root is not None
    assert metrics.__doc__
    assert models.__doc__
    assert training.__doc__
