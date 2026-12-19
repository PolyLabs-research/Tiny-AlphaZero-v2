"""Nested-size training on teacher rows (tinyalphazero.distill, scripts/distill_curve.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.test_teacher import _teacher_ring, _walks
from tinyalphazero.distill import (
    DELTA_TOP_THRESHOLD,
    open_prefix,
    paired_mean_diff,
    read_curve,
    sample_union,
    train_to_best,
)

REPO = Path(__file__).resolve().parent.parent


def test_prefix_ring_reads_no_further_than_its_prefix(tmp_path: Path) -> None:
    _teacher_ring(tmp_path, _walks(30, 1), "t")
    ring = open_prefix(tmp_path / "t", 12)
    assert len(ring) == 12
    batch = ring.sample(400, np.random.default_rng(0))
    first12 = {ring._arr["boards"][i].tobytes() for i in range(12)}
    assert {row.numpy().astype(np.int8).tobytes() for row in batch["tokens"]} <= first12
    assert len(open_prefix(tmp_path / "t", None)) == 30


def test_sample_union_draws_every_row_of_the_union_alike(tmp_path: Path) -> None:
    _teacher_ring(tmp_path, _walks(30, 1), "a")
    _teacher_ring(tmp_path, _walks(30, 2), "b")
    a, b = open_prefix(tmp_path / "a", None), open_prefix(tmp_path / "b", 10)
    batch = sample_union([a, b], 4000, np.random.default_rng(0))
    assert batch["tokens"].shape[0] == 4000
    from_b = {b._arr["boards"][i].tobytes() for i in range(10)}
    share_b = np.mean([r.numpy().astype(np.int8).tobytes() in from_b for r in batch["tokens"]])
    assert share_b == pytest.approx(10 / 40, abs=0.03)


def test_train_to_best_keeps_the_best_and_stops_on_patience() -> None:
    class Net:
        def __init__(self) -> None:
            self.w = 0

        def state_dict(self) -> dict:
            import torch

            return {"w": torch.tensor(float(self.w))}

    class Part:
        def __len__(self) -> int:
            return 100

        def sample(self, n: int, rng: np.random.Generator) -> dict:
            import torch

            return {"x": torch.zeros(n)}

    net = Net()
    curve = [3.0, 2.5, 2.2, 2.3, 2.25, 2.4, 2.21]  # best at the 2nd step, then 4 misses

    def measure(_net: Net) -> dict:
        return {"teacher_policy_ce": curve[_net.w], "ce_rows": np.full(3, curve[_net.w])}

    def step(_batch: dict) -> dict:
        net.w += 1
        return {}

    seen: list[dict] = []
    point = train_to_best(
        net, None, [Part()], measure, step, batch=10, eval_every=10, patience=4,
        max_samples=1000, rng=np.random.default_rng(0), on_measure=seen.append,
    )  # fmt: skip
    assert point.best["teacher_policy_ce"] == 2.2 and point.samples_at_best == 20
    assert point.samples_run == 60 and len(seen) == 7  # the start and six steps
    assert float(point.state_dict["w"]) == 2.0
    assert point.best["rows"] == 100 and point.best["samples"] == 20
    capped = train_to_best(
        Net(), None, [Part()], lambda n: {"teacher_policy_ce": -n.w, "ce_rows": np.zeros(1)},
        lambda b: {}, batch=10, eval_every=25, patience=99, max_samples=40,
        rng=np.random.default_rng(0),
    )  # fmt: skip
    assert capped.samples_run == 40


def test_paired_mean_diff_and_the_reading_rule() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(2.3, 1.0, size=5000)
    shifted = paired_mean_diff(a, a - 0.05 + rng.normal(0, 0.01, size=5000), resamples=500)
    assert shifted["ci95"][1] < DELTA_TOP_THRESHOLD
    assert shifted["ci95"][0] < shifted["mean"] < shifted["ci95"][1]
    assert paired_mean_diff(a, a, resamples=50) == paired_mean_diff(a, a, resamples=50)
    with pytest.raises(ValueError):
        paired_mean_diff(a, a[:10])

    assert read_curve({"ci95": [-0.06, -0.02]}, 0.0) == "data-limited"
    assert read_curve({"ci95": [-0.005, 0.01]}, 0.02) == "capacity-limited"
    assert read_curve({"ci95": [-0.005, 0.01]}, 0.08) == "in between"
    assert read_curve({"ci95": [-0.02, 0.0]}, 0.0) == "not resolved"


def test_distill_curve_runs_end_to_end_on_a_tiny_net(tmp_path: Path) -> None:
    import torch

    from tinyalphazero.config import load_config, save_config
    from tinyalphazero.model import ChessNet
    from tinyalphazero.train import save_checkpoint

    _teacher_ring(tmp_path, _walks(24, 1), "d1")
    _teacher_ring(tmp_path, _walks(20, 2), "new")
    _teacher_ring(tmp_path, _walks(16, 4), "new2")  # two pooled rings, read in order
    _teacher_ring(tmp_path, _walks(12, 3), "hold")
    cfg = load_config(str(REPO / "configs" / "mini.yaml"))
    torch.manual_seed(0)
    net = ChessNet(cfg.model)
    start = tmp_path / "start" / "ckpt.pt"
    save_checkpoint(start, net, torch.optim.AdamW(net.parameters()), cfg, 0, "2", "test")
    save_config(cfg, str(start.parent / "config.yaml"))
    out = tmp_path / "curve"
    cmd = [
        sys.executable, str(REPO / "scripts/distill_curve.py"), "--start", str(start),
        "--d1", str(tmp_path / "d1"), "--new", str(tmp_path / "new"), "--new", str(tmp_path / "new2"),
        "--holdout", str(tmp_path / "hold"), "--out", str(out), "--sizes", "24,40,60",
        "--batch", "8", "--eval-every", "16", "--patience", "2", "--max-samples", "64",
        "--probe-rows", "6", "--resamples", "100", "--device", "cpu",
    ]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
    summary = json.loads((out / "summary.json").read_text())
    assert [p["rows"] for p in summary["curve"]] == [24, 40, 60]
    assert summary["reading"] in {"data-limited", "capacity-limited", "in between", "not resolved"}
    assert summary["delta_top"]["from_rows"] == 40 and summary["delta_top"]["to_rows"] == 60
    assert np.load(out / "size_60" / "ce_rows.npy").shape == (12,)
    assert (out / "size_24" / "best.pt").exists()
    # The best checkpoint's optimizer state is of its own step (REVIEW 2026-12-05 item 2:
    # it used to be the end of the run's), and no resumable state is left behind.
    for size in (24, 40, 60):
        ck = torch.load(out / f"size_{size}" / "best.pt", weights_only=False)
        res = json.loads((out / f"size_{size}" / "result.json").read_text())
        steps = {float(v["step"]) for v in ck["optimizer"]["state"].values()}
        assert steps == ({res["samples_at_best"] / 8} if res["samples_at_best"] else set())
        assert ck["samples"] == res["samples_at_best"] and res["settings"]["rows"] == size
        assert not (out / f"size_{size}" / "last.pt").exists()
    # Rerun: every size is done, nothing retrains, the summary is the same.
    subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=600)
    assert json.loads((out / "summary.json").read_text()) == summary


def test_prefix_plan_fills_rings_in_order_and_nests() -> None:
    from tinyalphazero.distill import prefix_plan

    assert prefix_plan([100, 50], 0) == [0, 0]
    assert prefix_plan([100, 50], 70) == [70, 0]
    assert prefix_plan([100, 50], 120) == [100, 20]
    assert prefix_plan([100, 50], 150) == [100, 50]
    with pytest.raises(ValueError):
        prefix_plan([100, 50], 151)
    small, large = prefix_plan([100, 50], 90), prefix_plan([100, 50], 130)
    assert all(a <= b for a, b in zip(small, large, strict=True))  # nested


def test_sample_union_draws_the_same_slots_from_parts_of_the_same_sizes() -> None:
    """PREREG-p2_ad's pairing: two arms whose parts differ in content but not in size, run at
    one seed, draw the same slots of every part, so the shared parts' rows come in the same
    order and the differing part is read at the same slots."""
    import torch

    class Part:
        def __init__(self, n: int, tag: int) -> None:
            self.n, self.tag = n, tag

        def __len__(self) -> int:
            return self.n

        def sample(self, c: int, rng: np.random.Generator) -> dict:
            return {"slot": torch.from_numpy(rng.integers(0, self.n, size=c)),
                    "tag": torch.full((c,), self.tag)}  # fmt: skip

    shared = [Part(50, 0), Part(70, 1)]
    a_rng, b_rng = np.random.default_rng(4), np.random.default_rng(4)
    for _ in range(20):
        a = sample_union([*shared, Part(90, 2)], 256, a_rng)
        b = sample_union([*shared, Part(90, 3)], 256, b_rng)
        assert torch.equal(a["slot"], b["slot"])
        assert torch.equal(a["tag"] == 2, b["tag"] == 3)


def test_ring_by_source_copies_one_sources_rows_after_checking_the_boards(tmp_path: Path) -> None:
    from tinyalphazero.lichess import LICHESS_ITERATION
    from tinyalphazero.replay import ReplayBuffer

    ring = _teacher_ring(tmp_path, _walks(12, 3), "t")
    tags = [LICHESS_ITERATION if i % 3 else i for i in range(12)]  # slots 0, 3, 6, 9 self-play
    pool = ReplayBuffer.create(tmp_path / "pool", capacity=12)
    for i in range(12):
        pool._arr["boards"][i] = ring._arr["boards"][i]
        pool._arr["iteration"][i] = tags[i]
    pool.total_written = 12
    pool.flush()
    script = str(REPO / "scripts/ring_by_source.py")
    base = [sys.executable, script, "--ring", str(tmp_path / "t"), "--tags", str(tmp_path / "pool")]
    subprocess.run([*base, "--source", "selfplay", "--out", str(tmp_path / "sp")], check=True,
                   capture_output=True, text=True, timeout=120)  # fmt: skip
    subprocess.run([*base, "--source", "lichess", "--limit", "5", "--out", str(tmp_path / "li")],
                   check=True, capture_output=True, text=True, timeout=120)  # fmt: skip
    for name, want in (("sp", [0, 3, 6, 9]), ("li", [1, 2, 4, 5, 7])):
        out = ReplayBuffer.open(tmp_path / name, readonly=True)
        record = json.loads((tmp_path / name / "subset.json").read_text())
        assert len(out) == record["rows"] == len(want)
        assert (record["first_slot"], record["last_slot"]) == (want[0], want[-1])
        for field, arr in ring._arr.items():
            assert np.array_equal(np.asarray(out._arr[field]), np.asarray(arr[want])), field
        assert (tmp_path / name / "teacher.json").read_bytes() == (
            tmp_path / "t" / "teacher.json"
        ).read_bytes()
    pool._arr["boards"][7, 0] += 1  # a pool whose rows are not the ring's
    pool.flush()
    bad = subprocess.run([*base, "--source", "selfplay", "--out", str(tmp_path / "bad")],
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    assert bad.returncode == 1 and "boards differ" in bad.stderr
    assert not (tmp_path / "bad" / "meta.json").exists()


class _Rows:
    """A part of 100 rows whose batches are random draws from the sampler's own RNG."""

    def __len__(self) -> int:
        return 100

    def sample(self, n: int, rng: np.random.Generator) -> dict:
        import torch

        return {"x": torch.from_numpy(rng.normal(size=(n, 3))).float()}


def _linear_and_adamw(seed: int) -> tuple:
    import torch

    torch.manual_seed(seed)
    lin = torch.nn.Linear(3, 1)
    return lin, torch.optim.AdamW(lin.parameters(), lr=0.05)


def _adam_step(lin: object, opt: object) -> object:
    def step(batch: dict) -> dict:
        opt.zero_grad()
        (lin(batch["x"]) - 1.0).pow(2).mean().backward()
        opt.step()
        return {}

    return step


def test_the_best_point_carries_the_optimizer_and_rng_of_its_own_step() -> None:
    import torch

    lin, opt = _linear_and_adamw(0)
    curve = [3.0, 2.5, 2.2, 2.3, 2.25, 2.4, 2.21]  # best after step 2, then 4 misses
    n_steps = [0]
    step = _adam_step(lin, opt)

    def counted(batch: dict) -> dict:
        n_steps[0] += 1
        return step(batch)

    weights_at: dict[int, dict] = {}

    def on_measure(row: dict) -> None:
        weights_at[row["samples"]] = {k: v.clone() for k, v in lin.state_dict().items()}

    point = train_to_best(
        lin, opt, [_Rows()], lambda _n: {"teacher_policy_ce": curve[n_steps[0]], "ce_rows": np.zeros(1)},
        counted, batch=10, eval_every=10, patience=4, max_samples=1000,
        rng=np.random.default_rng(0), on_measure=on_measure,
    )  # fmt: skip
    assert point.samples_at_best == 20 and point.samples_run == 60
    # The review's case: weights of update 2 must not travel with the optimizer of update 6.
    assert {float(v["step"]) for v in point.optimizer_state["state"].values()} == {2.0}
    assert all(torch.equal(point.state_dict[k], weights_at[20][k]) for k in weights_at[20])
    replay = np.random.default_rng(0)
    for _ in range(2):
        sample_union([_Rows()], 10, replay)
    assert point.rng_state == replay.bit_generator.state


def test_select_final_runs_to_the_cap_and_keeps_the_last_state() -> None:
    import torch

    lin, opt = _linear_and_adamw(0)
    calls = [0]

    def measure(_n: object) -> dict:
        calls[0] += 1
        return {"teacher_policy_ce": 1.0 if calls[0] == 2 else 5.0, "ce_rows": np.full(2, calls[0])}

    point = train_to_best(
        lin, opt, [_Rows()], measure, _adam_step(lin, opt), batch=10, eval_every=10, patience=1,
        max_samples=50, rng=np.random.default_rng(0), select="final",
    )  # fmt: skip
    assert point.samples_run == 50 and point.samples_at_best == 50  # patience 1 ignored
    assert point.best["samples"] == 50 and point.select == "final"
    assert np.array_equal(point.ce_rows, np.full(2, 6.0))  # the last measurement's rows
    assert all(torch.equal(point.state_dict[k], v) for k, v in lin.state_dict().items())
    assert {float(v["step"]) for v in point.optimizer_state["state"].values()} == {5.0}
    with pytest.raises(ValueError):
        train_to_best(lin, opt, [_Rows()], measure, lambda b: {}, 10, 10, 1, 20,
                      np.random.default_rng(0), select="latest")  # fmt: skip


@pytest.mark.parametrize("select", ["best", "final"])
def test_a_resumed_run_ends_where_an_uninterrupted_one_does(select: str) -> None:
    import torch

    def measure_of(lin: object) -> object:
        return lambda _n: {
            "teacher_policy_ce": float(lin.weight.detach().abs().sum()),
            "ce_rows": np.zeros(1),
        }

    lin, opt = _linear_and_adamw(0)
    states: list[dict] = []
    whole = train_to_best(
        lin, opt, [_Rows()], measure_of(lin), _adam_step(lin, opt), batch=10, eval_every=20,
        patience=50, max_samples=120, rng=np.random.default_rng(7), select=select,
        on_checkpoint=states.append,
    )  # fmt: skip
    assert [s["samples"] for s in states] == [0, 20, 40, 60, 80, 100, 120]
    # A different net, optimizer and sampler, resumed from the state saved at 40 samples.
    lin2, opt2 = _linear_and_adamw(1)
    resumed = train_to_best(
        lin2, opt2, [_Rows()], measure_of(lin2), _adam_step(lin2, opt2), batch=10, eval_every=20,
        patience=50, max_samples=120, rng=np.random.default_rng(99), select=select,
        resume=states[2],
    )  # fmt: skip
    assert (
        resumed.samples_run == whole.samples_run
        and resumed.samples_at_best == whole.samples_at_best
    )
    assert resumed.log == whole.log
    assert all(torch.equal(resumed.state_dict[k], v) for k, v in whole.state_dict.items())
    for i, st in whole.optimizer_state["state"].items():
        assert all(torch.equal(resumed.optimizer_state["state"][i][k], v) for k, v in st.items())
    assert resumed.rng_state == whole.rng_state


def _tiny_distill_setup(tmp_path: Path) -> list[str]:
    import torch

    from tinyalphazero.config import load_config, save_config
    from tinyalphazero.model import ChessNet
    from tinyalphazero.train import save_checkpoint

    _teacher_ring(tmp_path, _walks(24, 1), "d1")
    _teacher_ring(tmp_path, _walks(20, 2), "new")
    _teacher_ring(tmp_path, _walks(12, 3), "hold")
    cfg = load_config(str(REPO / "configs" / "mini.yaml"))
    torch.manual_seed(0)
    net = ChessNet(cfg.model)
    start = tmp_path / "start" / "ckpt.pt"
    save_checkpoint(start, net, torch.optim.AdamW(net.parameters()), cfg, 0, "2", "test")
    save_config(cfg, str(start.parent / "config.yaml"))
    return [
        "--start", str(start), "--d1", str(tmp_path / "d1"), "--new", str(tmp_path / "new"),
        "--holdout", str(tmp_path / "hold"), "--sizes", "40", "--batch", "8", "--eval-every", "16",
        "--max-samples", "64", "--probe-rows", "6", "--resamples", "50", "--device", "cpu",
        "--select", "final",
    ]  # fmt: skip


def test_distill_curve_resumes_after_a_crash_and_refuses_other_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    import tinyalphazero.distill as distill
    from scripts.distill_curve import main

    args = _tiny_distill_setup(tmp_path)
    whole, broken = tmp_path / "whole", tmp_path / "broken"
    assert main([*args, "--out", str(whole)]) == 0

    class Crash(Exception):
        pass

    real = distill.train_to_best

    def crash_on_third_save(*a: object, **kw: object) -> object:
        save, calls = kw["on_checkpoint"], [0]

        def wrapped(state: dict) -> None:
            save(state)
            calls[0] += 1
            if calls[0] == 3:  # saved at 0, 16 and 32 samples, then the process "dies"
                raise Crash

        kw["on_checkpoint"] = wrapped
        return real(*a, **kw)

    monkeypatch.setattr(distill, "train_to_best", crash_on_third_save)
    with pytest.raises(Crash):
        main([*args, "--out", str(broken)])
    assert torch.load(broken / "size_40" / "last.pt", weights_only=False)["samples"] == 32
    assert not (broken / "size_40" / "result.json").exists()
    monkeypatch.setattr(distill, "train_to_best", real)
    assert main([*args, "--out", str(broken)]) == 0

    a = torch.load(whole / "size_40" / "final.pt", weights_only=False)
    b = torch.load(broken / "size_40" / "final.pt", weights_only=False)
    assert all(torch.equal(a["model"][k], v) for k, v in b["model"].items())
    for i, st in a["optimizer"]["state"].items():
        assert all(torch.equal(b["optimizer"]["state"][i][k], v) for k, v in st.items())
    assert {float(v["step"]) for v in a["optimizer"]["state"].values()} == {64 / 8}
    assert a["sampler_rng"] == b["sampler_rng"] and a["samples"] == b["samples"] == 64
    assert (whole / "size_40" / "log.jsonl").read_text() == (
        broken / "size_40" / "log.jsonl"
    ).read_text()
    assert not (broken / "size_40" / "last.pt").exists()
    res = json.loads((whole / "size_40" / "result.json").read_text())
    assert (
        res["select"] == "final"
        and res["checkpoint"] == "final.pt"
        and res["samples_at_best"] == 64
    )

    # A rerun with the same settings reuses the result; with other settings it refuses.
    assert main([*args, "--out", str(whole)]) == 0
    assert main([*args, "--out", str(whole), "--lr", "3e-5"]) == 1
    (broken / "size_40" / "result.json").unlink()
    torch.save({"settings": {"other": True}}, broken / "size_40" / "last.pt")
    assert main([*args, "--out", str(broken)]) == 1  # a foreign last.pt is not resumed


def test_skipped_updates_are_counted_and_follow_the_kept_point() -> None:
    lin, opt = _linear_and_adamw(0)
    step = _adam_step(lin, opt)
    n = [0]

    def sometimes_skipped(batch: dict) -> dict:
        n[0] += 1
        if n[0] in (2, 5):  # the 2nd and 5th updates are not applied
            return {"skipped": 1.0}
        step(batch)
        return {"skipped": 0.0}

    curve = [3.0, 2.5, 2.0, 2.2, 2.3, 2.4, 2.6]  # best after update 2, then 4 misses

    def measure(_n: object) -> dict:
        return {"teacher_policy_ce": curve[n[0]], "ce_rows": np.zeros(1)}

    seen: list[dict] = []
    point = train_to_best(
        lin, opt, [_Rows()], measure, sometimes_skipped, batch=10, eval_every=10, patience=4,
        max_samples=1000, rng=np.random.default_rng(0), on_measure=seen.append,
    )  # fmt: skip
    assert [r["skipped_updates"] for r in seen] == [0, 0, 1, 1, 1, 2, 2]
    assert point.samples_at_best == 20 and point.skipped == 1  # at the kept point, not the end
    # AdamW's own count at the kept point: two draws, one applied.
    assert {float(v["step"]) for v in point.optimizer_state["state"].values()} == {1.0}
    lin2, opt2 = _linear_and_adamw(0)
    n[0] = 0
    final = train_to_best(
        lin2, opt2, [_Rows()], measure, sometimes_skipped, batch=10, eval_every=10, patience=4,
        max_samples=60, rng=np.random.default_rng(0), select="final",
    )  # fmt: skip
    assert final.samples_at_best == 60 and final.skipped == 2


def test_distill_curve_keeps_the_state_at_an_earlier_measurement_point(tmp_path: Path) -> None:
    import torch

    from scripts.distill_curve import main

    args = _tiny_distill_setup(tmp_path)  # batch 8, a measurement every 16, to 64, final
    long, short = tmp_path / "long", tmp_path / "short"
    assert main([*args, "--out", str(long), "--keep-at", "32"]) == 0
    stop_at_32 = [a if a != "64" else "32" for a in args]
    assert main([*stop_at_32, "--out", str(short)]) == 0
    kept = torch.load(long / "size_40" / "at_32.pt", weights_only=False)
    same = torch.load(short / "size_40" / "final.pt", weights_only=False)
    # The kept point is the run that stopped there: weights, optimizer and sampler alike.
    assert all(torch.equal(kept["model"][k], v) for k, v in same["model"].items())
    for i, st in same["optimizer"]["state"].items():
        assert all(torch.equal(kept["optimizer"]["state"][i][k], v) for k, v in st.items())
    assert kept["sampler_rng"] == same["sampler_rng"] and kept["samples"] == 32
    assert kept["select"] == "at" and kept["updates_skipped"] == 0
    res = json.loads((long / "size_40" / "result.json").read_text())
    assert res["kept_at"] == [32] and res["settings"]["keep_at"] == [32]
    assert res["updates_attempted"] == 8 and res["updates_skipped"] == 0
    assert res["optimizer_steps"] == 8 and res["samples_at_best"] == 64
    # 20 is between measurements; asking for another kept point of a finished size is refused.
    assert main([*args, "--out", str(tmp_path / "off"), "--keep-at", "20"]) == 1
    assert not (tmp_path / "off").exists() or not any((tmp_path / "off").glob("size_*/log.jsonl"))
    assert main([*args, "--out", str(long), "--keep-at", "48"]) == 1


def _same_state(a: dict, b: dict) -> bool:
    import torch

    return (
        all(torch.equal(a["model"][k], v) for k, v in b["model"].items())
        and all(
            torch.equal(b["optimizer"]["state"][i][k], v)
            for i, st in a["optimizer"]["state"].items()
            for k, v in st.items()
        )
        and a["sampler_rng"] == b["sampler_rng"]
        and a["samples"] == b["samples"]
    )


def test_distill_curve_extends_a_finished_run_as_an_uninterrupted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil

    import torch

    import tinyalphazero.distill as distill
    from scripts.distill_curve import main

    args = _tiny_distill_setup(tmp_path)  # batch 8, a measurement every 16, to 64, final
    to_32 = [a if a != "64" else "32" for a in args]
    short, long, ext = tmp_path / "short", tmp_path / "long", tmp_path / "ext"
    assert main([*to_32, "--out", str(short)]) == 0
    assert main([*args, "--out", str(long), "--keep-at", "48"]) == 0
    kept = short / "size_40" / "final.pt"
    more = [*args, "--keep-at", "48", "--extend", str(kept)]
    assert main([*more, "--out", str(ext)]) == 0

    # The run to 32 carried on to 64 is the run to 64: weights, optimizer, sampler and log.
    whole = torch.load(long / "size_40" / "final.pt", weights_only=False)
    got = torch.load(ext / "size_40" / "final.pt", weights_only=False)
    assert _same_state(whole, got) and got["samples"] == 64
    assert _same_state(
        torch.load(long / "size_40" / "at_48.pt", weights_only=False),
        torch.load(ext / "size_40" / "at_48.pt", weights_only=False),
    )
    assert (ext / "size_40" / "log.jsonl").read_text() == (
        long / "size_40" / "log.jsonl"
    ).read_text()
    assert np.array_equal(
        np.load(ext / "size_40" / "ce_rows.npy"), np.load(long / "size_40" / "ce_rows.npy")
    )
    res = json.loads((ext / "size_40" / "result.json").read_text())
    assert res["settings"]["extend"]["samples"] == 32 and res["settings"]["max_samples"] == 64
    assert res["extend_check"]["samples"] == 32 and res["extend_check"]["diff"] == 0.0
    assert res["updates_attempted"] == 8 and res["optimizer_steps"] == 8 and res["kept_at"] == [48]
    assert not (ext / "size_40" / "last.pt").exists()
    # The same command again reuses the result; without --extend the settings are another run's.
    assert main([*more, "--out", str(ext)]) == 0
    assert main([*args, "--keep-at", "48", "--out", str(ext)]) == 1

    # An extension that dies after its first new measurement resumes from its own last.pt.
    class Crash(Exception):
        pass

    real = distill.train_to_best

    def crash_on_first_save(*a: object, **kw: object) -> object:
        save = kw["on_checkpoint"]

        def wrapped(state: dict) -> None:
            save(state)
            raise Crash

        kw["on_checkpoint"] = wrapped
        return real(*a, **kw)

    broken = tmp_path / "broken"
    monkeypatch.setattr(distill, "train_to_best", crash_on_first_save)
    with pytest.raises(Crash):
        main([*more, "--out", str(broken)])
    assert torch.load(broken / "size_40" / "last.pt", weights_only=False)["samples"] == 48
    monkeypatch.setattr(distill, "train_to_best", real)
    assert main([*more, "--out", str(broken)]) == 0
    assert _same_state(whole, torch.load(broken / "size_40" / "final.pt", weights_only=False))
    assert (broken / "size_40" / "log.jsonl").read_text() == (
        long / "size_40" / "log.jsonl"
    ).read_text()

    # Refused, with nothing trained: other settings; a cap the checkpoint has already reached;
    # --select best; a kept point that is not a run's final state; a log that is not the run's.
    def refused(extra: list[str], base: list[str] = args) -> bool:
        out = tmp_path / f"no{len(list(tmp_path.glob('no*')))}"
        code = main([*base, "--out", str(out), *extra])
        return code == 1 and not any(out.glob("size_*/*.pt"))

    assert refused(["--extend", str(kept), "--lr", "3e-5"])
    assert refused(["--extend", str(kept), "--seed", "1"])
    assert refused(["--extend", str(kept)], base=to_32)
    assert refused(["--extend", str(kept), "--select", "best"])
    assert refused(["--extend", str(long / "size_40" / "at_48.pt")])
    lone = tmp_path / "lone" / "final.pt"
    lone.parent.mkdir()
    shutil.copy(kept, lone)
    assert refused(["--extend", str(lone)])  # no log beside it
    rows = (short / "size_40" / "log.jsonl").read_text().splitlines()
    (lone.parent / "log.jsonl").write_text("\n".join(rows[:-1]) + "\n")
    assert refused(["--extend", str(lone)])  # a log that stops short of the checkpoint

    # The gate: a state that does not read as its log says is stopped before any update.
    last = json.loads(rows[-1])
    last["teacher_policy_ce"] += 0.5
    (lone.parent / "log.jsonl").write_text("\n".join([*rows[:-1], json.dumps(last)]) + "\n")
    gated = tmp_path / "gated"
    assert main([*args, "--out", str(gated), "--extend", str(lone)]) == 1
    check = json.loads((gated / "size_40" / "extend_check.json").read_text())
    assert abs(check["diff"] + 0.5) < 1e-9 and not any(gated.glob("size_*/*.pt"))
