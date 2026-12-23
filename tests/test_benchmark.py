import csv
import gc
import json
import pickle
import random

import pytest

from src.experiments import benchmark, pilot
from src.experiments import measure as measure_module
from src.experiments.measure import measure, min_count_for, run_isolated

EXAMPLE = [[1, 2, 3], [1, 2], [1, 3, 4], [2, 3, 4], [1, 2, 3, 5]]
LIMITS = {"timeout_s": 30, "memory_limit_gb": 0}


@pytest.fixture
def example(tmp_path):
    path = tmp_path / "example.pkl"
    path.write_bytes(pickle.dumps(EXAMPLE))
    return path


@pytest.fixture
def cache(tmp_path):
    """Samples of 100 and 200 orders at both levels, plus one replicate of 200."""
    rng = random.Random(0)
    out = tmp_path / "cache"
    out.mkdir()
    for level, items in (("product", 30), ("aisle", 8)):
        for name, n in (("100", 100), ("200", 200), ("200_seed43", 200)):
            baskets = [rng.sample(range(1, items + 1), rng.randint(1, 6)) for _ in range(n)]
            (out / f"{level}_bench_{name}.pkl").write_bytes(pickle.dumps(baskets))
    return out


CONFIG = {
    "limits": LIMITS,
    "pilot": {"size": 200, "itemset_targets": [5, 20], "min_orders": 5, "max_support": 0.5},
    "suites": {
        "support": {"size": 200, "engines": ["pyfim_basic"], "repeats": 2},
        "scale": {"sizes": [100, 200], "engines": ["pyfim_basic"], "repeats": 1},
        "python": {"size": 100, "engines": ["python"], "repeats": 1},
        "seeds": {"size": 200, "seeds": [43], "engines": ["pyfim_basic"], "repeats": 1},
        "condensed": {"size": 200, "repeats": 1},
        "variants": {"size": 200, "engines": ["pyfim_tids"], "algorithms": ["eclat"], "repeats": 1},
    },
}
SUPPORTS = {"product": [0.2, 0.06], "aisle": [0.5, 0.3]}


def rows_of(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --- measure ---


def test_min_count_rounds_up_but_ignores_float_noise():
    assert min_count_for(0.07, 100) == 7  # 0.07 * 100 is 7.000000000000001
    assert min_count_for(0.0701, 100) == 8
    assert min_count_for(0.00001, 100) == 1


def test_measure_reports_result_time_and_memory(example):
    row = measure({"path": str(example), "algorithm": "eclat", "engine": "python", "min_count": 2})
    assert (row["orders"], row["itemsets"], row["longest"]) == (5, 9, 3)
    assert row["list_entries"] == 27
    assert row["seconds"] > 0
    assert row["peak_mb"] >= row["loaded_mb"] > 0


def test_measure_separates_the_cost_of_reading_the_baskets(example):
    spec = {"path": str(example), "algorithm": "eclat", "min_count": 2}
    row = measure({**spec, "engine": "pyfim_basic"})
    assert row["read_seconds"] > 0
    assert 0 <= row["read_mb"] <= row["extra_mb"]
    assert "read_seconds" not in measure({**spec, "engine": "python"})


def test_measure_times_with_the_garbage_collector_off(example, monkeypatch):
    states = []

    def fake(*args):
        states.append(gc.isenabled())
        return {}, {}

    monkeypatch.setattr(measure_module, "mine_spectrum", fake)
    measure({"path": str(example), "algorithm": "fpgrowth", "engine": "python", "min_count": 2})
    assert states == [False]
    assert gc.isenabled()


def test_peak_memory_is_read_from_linux_status():
    assert measure_module.parse_high_water("Name:\tx\nVmHWM:\t    2048 kB\nVmRSS:\t 1 kB\n") == 2.0
    assert measure_module.parse_high_water("Name:\tx\n") is None


def test_every_engine_gives_the_same_fingerprint(example):
    prints = {
        measure({"path": str(example), "algorithm": a, "engine": e, "min_count": 2})["fingerprint"]
        for a in ("apriori", "fpgrowth", "eclat", "declat")
        for e in ("python", "pyfim_basic", "pyfim_default")
    }
    assert len(prints) == 1
    other = measure({"path": str(example), "algorithm": "eclat", "engine": "python", "min_count": 3})
    assert other["fingerprint"] not in prints


def test_run_isolated_returns_the_measurement(example):
    spec = {"path": str(example), "algorithm": "fpgrowth", "engine": "pyfim_basic", "min_count": 2}
    row = run_isolated(spec, **LIMITS)
    assert (row["status"], row["itemsets"]) == ("ok", 9)


def test_run_isolated_reports_a_timeout(tmp_path):
    path = tmp_path / "hard.pkl"
    path.write_bytes(pickle.dumps([list(range(40))] * 3))  # 2**40 frequent itemsets
    spec = {"path": str(path), "algorithm": "eclat", "engine": "python", "min_count": 2}
    assert run_isolated(spec, timeout_s=1, memory_limit_gb=0)["status"] == "timeout"


def test_run_isolated_reports_a_crash_with_its_message(tmp_path):
    spec = {"path": str(tmp_path / "no.pkl"), "algorithm": "eclat", "engine": "python", "min_count": 2}
    row = run_isolated(spec, **LIMITS)
    assert row["status"] == "failed"
    assert "no.pkl" in row["error"]


# --- pilot ---


def test_choose_supports_takes_the_nearest_point_for_each_reachable_target():
    points = [(0.1, 8), (0.05, 90), (0.02, 400), (0.01, 1100)]
    # 100 is nearest to 90 and 1,000 to 1,100. 100,000 was never approached, so it is left out.
    assert pilot.choose_supports(points, [100, 1000, 100_000]) == [0.05, 0.01]


def test_choose_supports_does_not_repeat_a_point():
    assert pilot.choose_supports([(0.1, 100)], [90, 110]) == [0.1]


def test_support_grid_falls_from_the_maximum_to_the_minimum_number_of_orders():
    grid = pilot.support_grid(max_support=0.2, min_orders=50, n=100_000)
    assert grid[0] == 0.2
    assert grid == sorted(set(grid), reverse=True)
    assert 0.0005 <= grid[-1] < 0.0007


def test_pilot_writes_supports_for_both_levels(cache, tmp_path):
    out = tmp_path / "out"
    chosen = pilot.run(cache, out, CONFIG)
    assert json.loads((out / "supports.json").read_text()) == chosen
    assert set(chosen) == {"product", "aisle"}
    assert all(chosen.values())
    assert {r["level"] for r in rows_of(out / "pilot.csv")} == {"product", "aisle"}


# --- benchmark ---


def test_scale_suite_uses_a_support_that_is_valid_on_the_smallest_sample():
    # 0.06 of 100 orders is 6 orders, enough for min_orders = 5; 0.04 is not.
    assert benchmark.valid_supports([0.2, 0.06, 0.04], smallest=100, min_orders=5) == [0.2, 0.06]
    with pytest.raises(ValueError, match="min_orders"):
        benchmark.valid_supports([0.04, 0.03], smallest=100, min_orders=5)


def test_suite_can_lower_the_minimum_number_of_orders():
    config = {**CONFIG, "suites": {"scale": {**CONFIG["suites"]["scale"], "min_orders": 2}}}
    supports = {"product": [0.2, 0.03], "aisle": [0.5]}
    used = {c["min_support"] for c in benchmark.plan(config, supports) if c["level"] == "product"}
    assert used == {0.03}


def test_plan_runs_easy_cells_before_hard_ones():
    cells = benchmark.plan(CONFIG, SUPPORTS)
    for suite, key in (("support", "min_support"), ("scale", "size")):
        steps = {}
        for cell in cells:
            if cell["suite"] == suite and cell["level"] == "product":
                steps.setdefault(cell["step"], set()).add(cell[key])
        assert [steps[s] for s in sorted(steps)] == ([{0.2}, {0.06}] if suite == "support" else [{100}, {200}])


def test_benchmark_measures_every_cell_and_all_algorithms_agree(cache, tmp_path):
    out = tmp_path / "out"
    assert benchmark.run(cache, out, CONFIG, SUPPORTS) == []
    rows = rows_of(out / "benchmark.csv")
    assert {r["status"] for r in rows} == {"ok"}
    per_suite = {s: sum(r["suite"] == s for r in rows) for s in CONFIG["suites"]}
    # support: 2 levels x 2 supports x 4 algorithms x 2 repeats; scale: 2 x 2 sizes x 4;
    # python: 2 x 2 supports x 4; seeds: 2 x 1 replicate x 4; condensed: 2 x 2 supports x 3 targets.
    assert per_suite == {"support": 32, "scale": 16, "python": 16, "seeds": 8, "condensed": 12,
                         "variants": 4}
    assert len(json.loads((out / "environment.json").read_text())) == 1


def test_benchmark_records_which_supports_each_suite_used(cache, tmp_path):
    out = tmp_path / "out"
    supports = {"product": [0.2, 0.04], "aisle": [0.5, 0.3]}  # 0.04 of 100 orders is only 4
    benchmark.run(cache, out, CONFIG, supports, suites=["scale", "python"])
    used = json.loads((out / "supports_used.json").read_text())
    assert used["python"]["product"] == {"used": [0.2], "not_used": [0.04]}
    assert used["scale"]["aisle"] == {"used": [0.3], "not_used": [0.5]}


def test_benchmark_stops_measuring_when_the_time_budget_is_used(cache, tmp_path):
    config = {**CONFIG, "run": {"budget_hours": 0}}
    benchmark.run(cache, tmp_path / "out", config, SUPPORTS, suites=["scale"])
    rows = rows_of(tmp_path / "out/benchmark.csv")
    assert {(r["status"], r["error"]) for r in rows} == {("skipped", "time budget used")}


def test_command_fails_when_algorithms_disagree(cache, tmp_path, monkeypatch):
    (tmp_path / "supports.json").write_text(json.dumps(SUPPORTS))
    monkeypatch.setattr(benchmark, "run", lambda *args: [("aisle", "d", "3", "all")])
    monkeypatch.setattr("sys.argv", ["benchmark", "--output", str(tmp_path)])
    with pytest.raises(SystemExit, match="disagree"):
        benchmark.main()


def test_benchmark_can_run_selected_suites(cache, tmp_path):
    benchmark.run(cache, tmp_path / "out", CONFIG, SUPPORTS, suites=["scale"])
    assert {r["suite"] for r in rows_of(tmp_path / "out/benchmark.csv")} == {"scale"}


def test_benchmark_does_not_overwrite_earlier_results(cache, tmp_path):
    out = tmp_path / "out"
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    with pytest.raises(FileExistsError):
        benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])


def test_benchmark_resumes_only_the_missing_runs(cache, tmp_path):
    out = tmp_path / "out"
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    path = out / "benchmark.csv"
    complete = path.read_text().splitlines()
    path.write_text("\n".join(complete[:-3]) + "\n")
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"], resume=True)
    resumed = path.read_text().splitlines()
    assert resumed[:-3] == complete[:-3]
    assert len(resumed) == len(complete)


def test_resume_survives_a_line_cut_off_in_the_middle(cache, tmp_path):
    out = tmp_path / "out"
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    path = out / "benchmark.csv"
    path.write_text(path.read_text().rstrip()[:-60])
    assert benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"], resume=True) == []
    rows = rows_of(path)
    assert len(rows) == 16
    assert {r["status"] for r in rows} == {"ok"}


def test_resume_of_a_file_with_only_a_header(cache, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "benchmark.csv").write_text(",".join(benchmark.FIELDS) + "\n")
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"], resume=True)
    assert {r["suite"] for r in rows_of(out / "benchmark.csv")} == {"scale"}


def test_resume_retries_failed_runs(cache, tmp_path):
    out, path = tmp_path / "out", cache / "product_bench_100.pkl"
    good = path.read_bytes()
    path.write_bytes(b"broken")
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    path.write_bytes(good)
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"], resume=True)
    rows = rows_of(out / "benchmark.csv")
    assert (len(rows), {r["status"] for r in rows}) == (16, {"ok"})


def test_resume_refuses_changed_settings(cache, tmp_path):
    out = tmp_path / "out"
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    with pytest.raises(ValueError, match="settings"):
        benchmark.run(cache, out, CONFIG, {**SUPPORTS, "aisle": [0.4]}, suites=["scale"], resume=True)


def test_benchmark_skips_harder_cells_after_a_failure(cache, tmp_path):
    (cache / "product_bench_100.pkl").write_bytes(b"broken")
    out = tmp_path / "out"
    benchmark.run(cache, out, CONFIG, SUPPORTS, suites=["scale"])
    status = {
        (r["level"], r["size"]): r["status"] for r in rows_of(out / "benchmark.csv")
    }
    assert status == {
        ("product", "100"): "failed", ("product", "200"): "skipped",
        ("aisle", "100"): "ok", ("aisle", "200"): "ok",
    }


def test_disagreements_are_found():
    base = {"level": "aisle", "dataset": "d", "min_count": "3", "target": "all", "status": "ok"}
    rows = [
        {**base, "algorithm": "eclat", "fingerprint": "x"},
        {**base, "algorithm": "apriori", "fingerprint": "y"},
        {**base, "min_count": "4", "algorithm": "apriori", "fingerprint": "z"},
        {**base, "min_count": "4", "algorithm": "eclat", "fingerprint": "", "status": "timeout"},
    ]
    assert benchmark.disagreements(rows) == [("aisle", "d", "3", "all")]
