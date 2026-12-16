"""Train on teacher rows only, at nested data sizes (DIAG-2026-11-13 capacity-or-data).

The diagnostic asks whether the network's distance from the teacher is set by its size
or by how many labelled positions it has seen. Each training set is ``D1`` (an existing
teacher ring, whole) plus a prefix of a second ring whose rows were pooled in a seeded
order (``teacher.pool_rows``), so the sets nest by construction. Each is trained from
one start checkpoint with the loss Phase 2 applies to teacher rows (``train_step_phase2``
on ``ReplayBuffer.sample`` batches), measured on a held-out teacher ring at a fixed
cadence, and stopped when the held-out cross-entropy has not improved for ``patience``
measurements. :func:`read_curve` is the reading rule of the plan, as code.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from tinyalphazero.replay import ReplayBuffer

# The plan's thresholds (DIAG-2026-11-13 §3), in nats.
DELTA_TOP_THRESHOLD = -0.01
FIT_GAP_THRESHOLD = 0.05


class PrefixRing(ReplayBuffer):
    """A ring read as its first ``prefix`` rows: ``sample`` and ``len`` see no further."""

    prefix: int | None = None

    def __len__(self) -> int:
        n = super().__len__()
        return n if self.prefix is None else min(n, self.prefix)


def open_prefix(path: Any, prefix: int | None) -> PrefixRing:
    ring = PrefixRing.open(path, readonly=True)
    ring.prefix = prefix
    return ring


def sample_union(parts: Sequence[Any], batch: int, rng: np.random.Generator) -> dict[str, Any]:
    """A uniform draw, with replacement, over the union of ``parts``' rows.

    The draw is split across rings by a multinomial on their sizes, then each ring
    samples its share; the result is concatenated in ring order. Every row of the union
    is equally likely, as one ``sample`` over a single ring of all of them would be.
    """
    import torch

    sizes = np.array([len(p) for p in parts], dtype=np.float64)
    counts = rng.multinomial(batch, sizes / sizes.sum())
    pieces = [p.sample(int(c), rng) for p, c in zip(parts, counts, strict=True) if c > 0]
    return {k: torch.cat([b[k] for b in pieces], dim=0) for k in pieces[0]}


SELECT_RULES = ("best", "final")


def cpu_copy(obj: Any) -> Any:
    """A deep copy with every tensor detached and moved to the CPU (state dicts, nested)."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu").clone()
    if isinstance(obj, dict):
        return {k: cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_copy(v) for v in obj)
    return copy.deepcopy(obj)


@dataclass
class CurvePoint:
    """One training set's result: the kept checkpoint's measurement and the per-row CE behind it.

    ``samples_at_best`` is the sample count of the *kept* checkpoint: the best held-out CE
    under ``select="best"``, the last measurement under ``select="final"``. ``state_dict``,
    ``optimizer_state`` and ``rng_state`` are all taken at that same moment (REVIEW
    2026-12-05: before this, a best checkpoint carried the optimizer from the end of the run).
    """

    rows: int
    samples_at_best: int
    samples_run: int
    best: dict[str, Any]
    ce_rows: np.ndarray
    state_dict: dict[str, Any]
    log: list[dict[str, Any]]
    optimizer_state: dict[str, Any] | None = None
    rng_state: dict[str, Any] | None = None
    select: str = "best"
    # Updates up to the kept point that the step reported as skipped (a non-finite
    # gradient: train._apply_update). Draws are counted either way, so the successful
    # updates at the kept point are ``samples_at_best / batch - skipped``.
    skipped: int = 0


def train_to_best(
    net: Any,
    optimizer: Any,
    parts: Sequence[Any],
    measure: Callable[[Any], dict[str, Any]],
    step: Callable[[dict[str, Any]], dict[str, float]],
    batch: int,
    eval_every: int,
    patience: int,
    max_samples: int,
    rng: np.random.Generator,
    on_measure: Callable[[dict[str, Any]], None] | None = None,
    *,
    select: str = "best",
    on_checkpoint: Callable[[dict[str, Any]], None] | None = None,
    resume: dict[str, Any] | None = None,
) -> CurvePoint:
    """Train on ``parts``; return the kept point (the best held-out CE, or the last).

    ``measure(net)`` returns a dict with at least ``teacher_policy_ce`` and ``ce_rows``
    (``teacher.agreement`` on the held-out ring, plus whatever else the caller adds);
    ``step(batch)`` is one optimizer step; if it returns a dict with a truthy ``skipped``
    (the update was not applied) that is counted, and every log row carries the running
    count as ``skipped_updates``. The start is measured first (samples 0), then every
    ``eval_every`` samples, and at ``max_samples``.

    ``select="best"`` (every run up to p2_ae): a measurement that does not beat the best by
    any amount counts toward ``patience``, training stops at ``patience`` misses, and the
    best point is kept -- its weights, optimizer state and sampler RNG state, all copied
    (to CPU) at the same moment. ``select="final"`` (PREREG-p2_af): patience is ignored,
    training runs to ``max_samples`` and the last state is kept; the best CE is still
    tracked and logged.

    ``on_checkpoint(state)`` is called after every measurement with everything needed to
    continue: the net, optimizer and RNG state, the loop counters, the log and the best
    point so far. Passing such a ``state`` back as ``resume`` continues the run from it,
    and on CPU ends where an uninterrupted run would.
    """
    if select not in SELECT_RULES:
        raise ValueError(f"select must be one of {SELECT_RULES}, got {select!r}")
    keep_best = select == "best"
    rows = int(sum(len(p) for p in parts))
    log: list[dict[str, Any]] = []

    def record(samples: int) -> tuple[dict[str, Any], dict[str, Any]]:
        m = measure(net)
        row = {k: v for k, v in m.items() if not isinstance(v, np.ndarray)}
        # ``agreement``'s ``rows`` counts the held-out ring; the log's ``rows`` is the set.
        row["heldout_rows"] = row.pop("rows", None)
        row.update({"rows": rows, "samples": samples, "skipped_updates": skipped})
        log.append(row)
        if on_measure is not None:
            on_measure(row)
        return m, row

    def snapshot() -> dict[str, Any]:
        return {k: v.detach().to("cpu").clone() for k, v in net.state_dict().items()}

    def opt_snapshot() -> dict[str, Any] | None:
        return None if optimizer is None else cpu_copy(optimizer.state_dict())

    def rng_snapshot() -> dict[str, Any]:
        return copy.deepcopy(rng.bit_generator.state)

    skipped = 0 if resume is None else int(resume.get("skipped", 0))
    if resume is None:
        last_m, last_row = record(0)
        best_m, best_row, best_samples = last_m, last_row, 0
        best_state = snapshot() if keep_best else None
        best_opt = opt_snapshot() if keep_best else None
        best_rng = rng_snapshot() if keep_best else None
        since_best, samples, next_eval = 0, 0, eval_every
        best_skipped = 0
    else:
        net.load_state_dict(resume["net"])
        if optimizer is not None and resume["optimizer"] is not None:
            optimizer.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = copy.deepcopy(resume["rng"])
        log.extend(resume["log"])
        samples, next_eval, since_best = (
            resume["samples"],
            resume["next_eval"],
            resume["since_best"],
        )
        last_m, last_row = resume["last_m"], resume["last_row"]
        best_m, best_row, best_samples = (
            resume["best_m"],
            resume["best_row"],
            resume["best_samples"],
        )
        best_state, best_opt, best_rng = (
            resume["best_state"],
            resume["best_optimizer"],
            resume["best_rng"],
        )
        best_skipped = int(resume.get("best_skipped", 0))

    def emit() -> None:
        if on_checkpoint is None:
            return
        on_checkpoint(
            {
                "select": select,
                "samples": samples,
                "next_eval": next_eval,
                "since_best": since_best,
                "net": snapshot(),
                "optimizer": opt_snapshot(),
                "rng": rng_snapshot(),
                "log": list(log),
                "last_m": last_m,
                "last_row": last_row,
                "best_m": best_m,
                "best_row": best_row,
                "best_samples": best_samples,
                "best_state": best_state,
                "best_optimizer": best_opt,
                "best_rng": best_rng,
                "skipped": skipped,
                "best_skipped": best_skipped,
            }
        )

    if resume is None:
        emit()
    while samples < max_samples and (not keep_best or since_best < patience):
        out = step(sample_union(parts, batch, rng))
        skipped += int(bool(out and out.get("skipped")))
        samples += batch
        if samples >= next_eval or samples >= max_samples:
            next_eval += eval_every
            last_m, last_row = record(samples)
            if last_m["teacher_policy_ce"] < best_m["teacher_policy_ce"]:
                best_m, best_row, best_samples, since_best = last_m, last_row, samples, 0
                best_skipped = skipped
                if keep_best:
                    best_state, best_opt, best_rng = snapshot(), opt_snapshot(), rng_snapshot()
            else:
                since_best += 1
            emit()
    if keep_best:
        return CurvePoint(
            rows=rows,
            samples_at_best=best_samples,
            samples_run=samples,
            best=best_row,
            ce_rows=np.asarray(best_m["ce_rows"], dtype=np.float64),
            state_dict=best_state,
            log=log,
            optimizer_state=best_opt,
            rng_state=best_rng,
            select=select,
            skipped=best_skipped,
        )
    return CurvePoint(
        rows=rows,
        samples_at_best=samples,
        samples_run=samples,
        best=last_row,
        ce_rows=np.asarray(last_m["ce_rows"], dtype=np.float64),
        state_dict=snapshot(),
        log=log,
        optimizer_state=opt_snapshot(),
        rng_state=rng_snapshot(),
        select=select,
        skipped=skipped,
    )


def paired_mean_diff(
    a: np.ndarray, b: np.ndarray, resamples: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> dict[str, Any]:
    """Mean of ``b - a`` over paired rows, with a percentile interval resampling rows."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("need two equal-length 1-d arrays of at least two rows")
    d = b - a
    rng = np.random.default_rng(seed)
    means = np.empty(resamples)
    for k in range(resamples):
        means[k] = d[rng.integers(0, len(d), size=len(d))].mean()
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "mean": float(d.mean()),
        "ci95": [float(lo), float(hi)],
        "resamples": resamples,
        "seed": seed,
    }


def read_curve(delta_top: dict[str, Any], fit_gap: float) -> str:
    """The plan's reading rule (DIAG-2026-11-13 §3), from ``Δ_top`` and the D4 fit gap.

    ``delta_top`` is :func:`paired_mean_diff` of D3's and D4's held-out per-row CE
    (D4 minus D3); ``fit_gap`` is D4's held-out CE minus its training-probe CE.
    """
    lo, hi = delta_top["ci95"]
    if hi < DELTA_TOP_THRESHOLD:
        return "data-limited"
    if lo > DELTA_TOP_THRESHOLD:
        return "capacity-limited" if fit_gap < FIT_GAP_THRESHOLD else "in between"
    return "not resolved"


def prefix_plan(lengths: Sequence[int], extra: int) -> list[int]:
    """How many rows of each ring, in order, make ``extra`` rows (p2_ab: several pooled rings).

    Each ring is used whole before the next is touched, so a size's rows are the
    previous size's plus more: the nested property one pooled ring had, kept across
    rings given in the order they were pooled. Raises if the rings hold too few rows.
    """
    if extra < 0:
        raise ValueError("extra must be >= 0")
    plan: list[int] = []
    for n in lengths:
        take = min(n, extra)
        plan.append(take)
        extra -= take
    if extra > 0:
        raise ValueError(f"the rings hold {sum(lengths)} rows, {extra} short")
    return plan
