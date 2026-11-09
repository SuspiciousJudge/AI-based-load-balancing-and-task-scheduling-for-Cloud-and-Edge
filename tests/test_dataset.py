"""Tests for dataset loading, validation, preprocessing and workload generation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.data import feature_mapping as fm
from src.data.dataset_loader import (
    load_instance_events_json,
    load_instance_sample,
    load_wilkes_jobs,
    reconstruct_runtimes_from_events,
    sha256_file,
)
from src.data.dataset_preprocessor import (
    DEFAULT_INSTANCE_SOURCE,
    DEFAULT_JOBS_SOURCE,
    PreprocessOptions,
    frame_to_tasks,
    load_processed_tasks,
    preprocess,
    tasks_to_frame,
)
from src.data.dataset_validator import (
    DatasetValidationError,
    summarize_tasks,
    validate_task_frame,
    validate_tasks,
)
from src.data.workload_generator import (
    WorkloadSpec,
    capacity_mips,
    generate_synthetic_tasks,
    generate_workload,
)
from src.models.task import TaskCategory

pytestmark = pytest.mark.skipif(
    not Path(DEFAULT_JOBS_SOURCE).exists(), reason="raw Borg source not present"
)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def small_tasks(config):
    tasks, manifest = preprocess(
        config,
        options=PreprocessOptions(window_start_s=3600.0, window_span_s=7200.0,
                                  max_tasks=200, seed=7),
        write=False,
    )
    return tasks, manifest


def test_jobs_source_loads_and_matches_documented_format():
    frame, record = load_wilkes_jobs(DEFAULT_JOBS_SOURCE, min_arrival=3600, max_arrival=7200)
    assert set(frame.columns) >= {"line_no", "arrival_time", "num_tasks", "runtimes"}
    assert (frame["runtimes"].map(len) == frame["num_tasks"]).all()
    assert record.kind == "wilkes_jobs"
    assert len(record.sha256) == 64
    assert record.n_rows == len(frame)


def test_jobs_source_window_filter_is_respected():
    frame, _ = load_wilkes_jobs(DEFAULT_JOBS_SOURCE, min_arrival=0, max_arrival=600)
    if len(frame):
        assert frame["arrival_time"].max() <= 600
        assert frame["arrival_time"].min() >= 0


def test_missing_source_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_wilkes_jobs("data/raw/does_not_exist.json.gz")


def test_instance_sample_has_documented_columns():
    frame, record = load_instance_sample(DEFAULT_INSTANCE_SOURCE)
    assert len(frame) > 1000
    assert "req_memory" in frame.columns
    assert record.kind == "instance_csv"


def test_sha256_is_stable():
    assert sha256_file(Path(DEFAULT_INSTANCE_SOURCE)) == sha256_file(Path(DEFAULT_INSTANCE_SOURCE))


def test_preprocess_produces_valid_unique_tasks(small_tasks):
    tasks, manifest = small_tasks
    assert len(tasks) == 200
    assert len({t.task_id for t in tasks}) == len(tasks)
    report = validate_tasks(tasks)
    assert report.n_rejected == 0
    assert manifest["provenance_map"]["deadline"] == "synthetic"
    assert manifest["assumptions"]["work_scale"] > 0


def test_preprocess_is_deterministic(config):
    opts = dict(options=PreprocessOptions(max_tasks=60, seed=11), write=False)
    a, _ = preprocess(config, **opts)
    b, _ = preprocess(config, **opts)
    fa, fb = tasks_to_frame(a), tasks_to_frame(b)
    assert fa.equals(fb)


def test_table_roundtrip_preserves_task_fields(small_tasks):
    tasks, _ = small_tasks
    frame = tasks_to_frame(tasks)
    rebuilt = frame_to_tasks(frame)
    assert len(rebuilt) == len(tasks)
    for original, copy in zip(tasks, rebuilt):
        assert original.task_id == copy.task_id
        assert pytest.approx(original.mi) == copy.mi
        assert pytest.approx(original.deadline) == copy.deadline
        assert original.category == copy.category
        assert original.provenance == copy.provenance


def test_units_and_ranges_are_physically_sane(small_tasks):
    tasks, _ = small_tasks
    for task in tasks:
        assert task.mi > 0
        assert task.memory_mb >= fm.MIN_MEMORY_MB
        assert task.deadline > task.arrival_time
        # Trace runtimes are capped at 1800 s and compressed by work_scale, so a task's
        # derived duration on a reference core must stay inside a sane band
        # (runtime_s / work_scale with runtime_s in [minimum_trace_runtime, 1800]).
        work_scale = 8.0
        reference_seconds = task.mi / fm.REFERENCE_MIPS_PER_GCU
        cap_seconds = 1800.0 / work_scale
        assert 0.05 < reference_seconds <= cap_seconds * (1 + 1e-9), (
            f"{task.task_id}: {reference_seconds} s on a reference core exceeds the cap"
        )


def test_mi_derivation_matches_declared_reference():
    assert fm.runtime_to_mi(100.0) == pytest.approx(100.0 * fm.REFERENCE_MIPS_PER_GCU)
    with pytest.raises(ValueError):
        fm.runtime_to_mi(0.0)


def test_priority_class_thresholds():
    assert fm.priority_class(0) == 0
    assert fm.priority_class(99) == 0
    assert fm.priority_class(100) == 1
    assert fm.priority_class(199) == 1
    assert fm.priority_class(200) == 2
    assert fm.priority_class(450) == 2


def test_category_rules_are_ordered():
    assert fm.category_from_trace(scheduling_class=2, raw_priority=200, runtime_seconds=500) is TaskCategory.INTERACTIVE
    assert fm.category_from_trace(scheduling_class=1, raw_priority=200, runtime_seconds=5) is TaskCategory.INTERACTIVE
    assert fm.category_from_trace(scheduling_class=1, raw_priority=200, runtime_seconds=900) is TaskCategory.DATA_INTENSIVE
    assert fm.category_from_trace(scheduling_class=0, raw_priority=50, runtime_seconds=300) is TaskCategory.BEST_EFFORT
    assert fm.category_from_trace(scheduling_class=0, raw_priority=200, runtime_seconds=300) is TaskCategory.BATCH


def test_deadline_is_after_arrival_and_uses_best_case():
    rng = np.random.default_rng(3)
    deadline, factor = fm.derive_deadline(100.0, 10.0, slack_factor=4.0, jitter=0.5, rng=rng)
    assert deadline > 100.0
    assert factor >= 1.01
    with pytest.raises(ValueError):
        fm.derive_deadline(0.0, 0.0, slack_factor=4.0, jitter=0.0, rng=rng)
    with pytest.raises(ValueError):
        fm.derive_deadline(0.0, 10.0, slack_factor=0.5, jitter=0.0, rng=rng)


def test_io_sizes_respect_bounds():
    rng = np.random.default_rng(5)
    for category in TaskCategory:
        for _ in range(50):
            input_mb, output_mb = fm.sample_io_sizes(category, rng)
            assert fm.MIN_INPUT_MB <= input_mb <= fm.MAX_INPUT_MB
            assert fm.MIN_INPUT_MB <= output_mb <= fm.MAX_INPUT_MB


def test_validate_task_frame_rejects_corruption(small_tasks):
    tasks, _ = small_tasks
    frame = tasks_to_frame(tasks)
    bad = frame.copy()
    bad.loc[0, "mi"] = -1.0
    with pytest.raises(DatasetValidationError):
        validate_task_frame(bad)
    bad2 = frame.copy()
    bad2.loc[1, "deadline"] = bad2.loc[1, "arrival_time"] - 1
    with pytest.raises(DatasetValidationError):
        validate_task_frame(bad2)
    bad3 = frame.copy()
    bad3["task_id"] = bad3["task_id"].iloc[0]
    with pytest.raises(DatasetValidationError):
        validate_task_frame(bad3)


def test_validate_task_frame_missing_columns():
    with pytest.raises(DatasetValidationError):
        validate_task_frame(pd.DataFrame({"task_id": ["a"]}))


def test_summary_reports_required_statistics(small_tasks):
    tasks, _ = small_tasks
    stats = summarize_tasks(tasks)
    for key in ("n_tasks", "n_jobs", "mi", "memory_mb", "deadline_slack_s",
                "priority_counts", "category_counts", "sources"):
        assert key in stats
    assert stats["n_tasks"] == len(tasks)
    assert sum(stats["priority_counts"].values()) == len(tasks)


def test_instance_events_json_roundtrip(tmp_path):
    rows = [
        {"time": "1000000", "type": "3", "collection_id": "10", "instance_index": "0",
         "machine_id": "5", "priority": "200", "scheduling_class": "1",
         "resource_request": {"cpus": 0.5, "memory": 0.01}},
        {"time": "3000000", "type": "6", "collection_id": "10", "instance_index": "0",
         "machine_id": "5", "priority": "200", "scheduling_class": "1"},
        {"time": "4000000", "type": "3", "collection_id": "11", "instance_index": "0",
         "machine_id": "6", "priority": "100", "scheduling_class": "0",
         "resource_request": {"cpus": 0.1, "memory": 0.002}},
    ]
    path = tmp_path / "instance_events-000000000000.json"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    frame, record = load_instance_events_json(path)
    assert record.n_rows == 3
    runtimes = reconstruct_runtimes_from_events(frame)
    assert len(runtimes) == 2
    done = runtimes[runtimes["collection_id"] == 10].iloc[0]
    assert done["runtime_seconds"] == pytest.approx(2.0)
    assert not done["censored"]
    censored = runtimes[runtimes["collection_id"] == 11].iloc[0]
    assert censored["censored"]


def test_capacity_mips_matches_configured_tiers(config):
    total = capacity_mips(config, "cloud_dominant_8c_2e")
    expected_cloud = 3 * 2000 + 3 * 4000 + 2 * 8000
    assert total >= expected_cloud
    with pytest.raises(ValueError):
        capacity_mips(config, "nope")


def test_workload_generation_hits_target_utilization(config):
    for scenario, target in (("light", 0.35), ("heavy", 0.92)):
        spec = WorkloadSpec(size=300, scenario=scenario, seed=4)
        tasks, manifest = generate_workload(config, spec, write=False)
        realised = manifest["offered_load"]["realised_offered_utilization"]
        assert 0.5 * target < realised < 1.6 * target, (scenario, realised)
        assert manifest["source"] == "borg2019_derived"
        assert len(tasks) == 300


def test_workload_generation_is_reproducible(config):
    spec = WorkloadSpec(size=120, scenario="heavy", seed=99)
    a, ma = generate_workload(config, spec, write=False)
    b, mb = generate_workload(config, spec, write=False)
    assert tasks_to_frame(a).equals(tasks_to_frame(b))
    assert ma["offered_load"] == mb["offered_load"]


def test_different_seeds_produce_different_workloads(config):
    a, _ = generate_workload(config, WorkloadSpec(size=80, scenario="heavy", seed=1), write=False)
    b, _ = generate_workload(config, WorkloadSpec(size=80, scenario="heavy", seed=2), write=False)
    assert not tasks_to_frame(a).equals(tasks_to_frame(b))


def test_tighter_deadlines_for_deadline_scenario(config):
    def median_slack(scenario):
        tasks, _ = generate_workload(config, WorkloadSpec(size=200, scenario=scenario, seed=5),
                                     write=False)
        return float(np.median([t.deadline - t.arrival_time for t in tasks]))

    assert median_slack("deadline") < median_slack("light")
    assert median_slack("heavy") < median_slack("light")


def test_spike_scenario_has_a_burst(config):
    tasks, manifest = generate_workload(
        config, WorkloadSpec(size=400, scenario="spike", seed=6), write=False
    )
    arrivals = np.sort(np.array([t.arrival_time for t in tasks]))
    counts, edges = np.histogram(arrivals, bins=12)
    assert counts.max() >= 2 * max(1, np.median(counts))
    assert manifest["scenario"] == "spike"


def test_synthetic_fallback_is_labelled(config):
    spec = WorkloadSpec(size=60, scenario="heavy", seed=1, source="synthetic")
    tasks = generate_synthetic_tasks(spec, config, rng=np.random.default_rng(1))
    assert all(t.source_dataset == "synthetic_fallback" for t in tasks)
    assert all(t.provenance["mi"] == "synthetic" for t in tasks)
    validate_tasks(tasks)


def test_processed_table_loads_via_public_api(config, tmp_path):
    out = tmp_path / "tasks.parquet"
    preprocess(config, options=PreprocessOptions(max_tasks=50, seed=2),
               output_path=out, manifest_path=tmp_path / "m.json", write=True)
    tasks = load_processed_tasks(out)
    assert len(tasks) == 50
    assert (tmp_path / "m.json").exists()
