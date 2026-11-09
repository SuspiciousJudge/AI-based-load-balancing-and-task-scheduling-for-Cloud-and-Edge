"""Tests for configuration loading and validation."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from src.config import (
    AlgorithmConfig,
    ConfigError,
    load_config,
    ConfigBundle,
)


def test_load_config_returns_all_sections():
    cfg = load_config()
    assert cfg.simulation.seed > 0
    assert cfg.simulation.window_seconds > 0
    assert cfg.algorithm.population_size > 0
    assert "cloud_dominant_8c_2e" in cfg.resources.profile_names()
    assert "heavy" in cfg.experiments.scenarios
    assert len(cfg.hash) == 64


def test_primary_profile_is_cloud_dominant():
    cfg = load_config()
    profile = cfg.resources.profile("cloud_dominant_8c_2e")
    n_cloud = sum(profile.cloud_tier_counts.values())
    assert n_cloud == 8
    assert profile.edge_count == 2
    assert n_cloud > profile.edge_count, "primary configuration must stay Cloud-first"


def test_edge_tier_is_weaker_than_large_cloud_tier():
    cfg = load_config()
    tiers = cfg.resources.raw["tiers"]
    edge_specs = [t for t in tiers.values() if t["resource_type"] == "edge"]
    assert edge_specs
    for edge in edge_specs:
        assert edge["cpu_capacity_mips"] < tiers["large"]["cpu_capacity_mips"]
        assert edge["memory_capacity_mb"] < tiers["large"]["memory_capacity_mb"]
        assert edge["network_latency_ms"] < tiers["large"]["network_latency_ms"]


def test_unknown_profile_raises():
    with pytest.raises(ConfigError):
        load_config().resources.profile("does_not_exist")


def test_base_weights_positive_and_beta_dimensions():
    cfg = load_config()
    lambdas = cfg.algorithm.qdaam["lambda_base"]
    assert all(v > 0 for v in lambdas.values())
    for objective, betas in cfg.algorithm.qdaam["beta"].items():
        assert len(betas) == 5, f"{objective} needs one beta per context feature"


def test_invalid_weight_configuration_is_rejected(tmp_path):
    cfg = load_config()
    raw = copy.deepcopy(cfg.algorithm.raw)
    raw["qdaam"]["lambda_base"]["cost"] = 0.0
    with pytest.raises(ConfigError):
        AlgorithmConfig(raw).validate()


def test_elite_count_must_be_smaller_than_population(tmp_path):
    cfg = load_config()
    raw = copy.deepcopy(cfg.algorithm.raw)
    raw["common"]["elite_count"] = raw["common"]["population_size"]
    with pytest.raises(ConfigError):
        AlgorithmConfig(raw).validate()


def test_seed_derivation_is_deterministic_and_distinct():
    cfg = load_config()
    a = cfg.experiments.seed_for("heavy", 500, 3)
    b = cfg.experiments.seed_for("heavy", 500, 3)
    c = cfg.experiments.seed_for("light", 500, 3)
    d = cfg.experiments.seed_for("heavy", 100, 3)
    assert a == b
    assert a != c and a != d


def test_overrides_do_not_mutate_original_bundle():
    cfg = load_config()
    original = cfg.algorithm.qdaam["exploration"]["E_max"]
    tweaked = cfg.with_overrides("algorithm", {"qdaam": {"exploration": {"E_max": 0.9}}})
    assert tweaked.algorithm.qdaam["exploration"]["E_max"] == 0.9
    assert cfg.algorithm.qdaam["exploration"]["E_max"] == original


def test_missing_config_file_raises(tmp_path):
    (tmp_path / "simulation.yaml").write_text("{}")
    with pytest.raises(ConfigError):
        load_config(tmp_path)
