from pathlib import Path

import pytest

import importlib.util

SPEC = importlib.util.spec_from_file_location("run_inference_cif", Path(__file__).resolve().parents[1] / "scripts" / "run_inference_cif.py")
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_resolve_cif_path_falls_back_to_repository_sample():
    sample = module.resolve_cif_path("target_material.cif")
    assert sample is not None
    assert sample.exists()
    assert sample.suffix == ".cif"
