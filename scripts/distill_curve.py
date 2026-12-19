#!/usr/bin/env python3
"""The capacity-or-data curve (DIAG-2026-11-13): train on teacher rows at nested sizes.

    python scripts/distill_curve.py --start runs/p2_w_quarter_down/ckpt_iter0010.pt \\
        --d1 runs/p2_u_fresh/teacher --new runs/diag_cod/teacher \\
        --holdout runs/p2_u_fresh/teacher_holdout --out runs/diag_cod/curve

Each size is D1 (whole) plus the first ``size - len(D1)`` rows of ``--new`` (several ``--new``
rings are read in the order given, each whole before the next: ``distill.prefix_plan``), trained from
``--start`` with a fresh AdamW at ``--lr`` (weight decay and loss weights from the start's
``config.yaml``), teacher rows only, by ``distill.train_to_best``: the held-out ring is
measured at the start and every ``--eval-every`` samples, and training stops after
``--patience`` measurements without a new best, or at ``--max-samples``. Each measurement
also reads a fixed ``--probe-rows`` sample of D1 (in every set), for the fit gap.

Per size, under ``<out>/size_<rows>/``: ``log.jsonl`` (one row per measurement),
``best.pt`` (or ``final.pt`` under ``--select final``), ``ce_rows.npy`` (the kept
checkpoint's held-out per-row CE) and ``result.json``. The kept checkpoint holds the
weights, optimizer state and sampler RNG state of one moment (REVIEW 2026-12-05).

``--select final`` (PREREG-p2_af) ignores ``--patience``: training runs to
``--max-samples`` and the last state is kept. ``--keep-at SAMPLES`` also keeps the full
state at an earlier measurement point as ``at_<SAMPLES>.pt`` (the trajectory's own
checkpoint at another run's stopping point, for a like-for-like comparison).

Resuming: after every measurement the full training state goes to
``size_<rows>/last.pt`` (written atomically); a rerun with the same settings continues
from it, and on cpu ends with the same weights as an uninterrupted run. ``last.pt`` is
removed once the size's ``result.json`` is written. Every result records the run's
settings, and a rerun whose settings differ from a size's recorded ones stops with an
error instead of reusing it (a ``result.json`` from before settings were recorded is
reused with a warning).

``--extend CKPT`` (PREREG-p2_ah) continues a finished ``--select final`` run to a larger
``--max-samples``: ``CKPT`` is that run's ``final.pt``, whose weights, optimizer state and
sampler RNG state are of one moment, and its ``log.jsonl`` is read from beside it. The settings
must be the earlier run's in everything but ``--max-samples`` and ``--keep-at``, and the
checkpoint must stand at a measurement point of the new schedule, so the run goes on as an
uninterrupted run to the new cap would have (on cpu it ends with the same weights). Before any
update the loaded state is measured once on the held-out ring and must read within
``--extend-tolerance`` of the reading logged for it (``extend_check.json``); outside it the run
stops. The extension is part of the recorded settings. At the end,
``<out>/summary.json`` holds the curve, Δ_top (paired bootstrap, D4 minus D3) and the
plan's reading (``distill.read_curve``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--start", required=True, type=Path)
    ap.add_argument("--config", default=None, help="Default: config.yaml beside --start")
    ap.add_argument("--d1", required=True, type=Path, help="existing teacher ring, used whole")
    ap.add_argument(
        "--new",
        required=True,
        type=Path,
        action="append",
        help="pooled teacher ring, used as prefixes; repeat for several, in pooling order",
    )
    ap.add_argument("--holdout", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--sizes", default="475696,1000000,2000000,4000000")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--eval-every", type=int, default=250_000)
    ap.add_argument("--patience", type=int, default=4, help="ignored under --select final")
    ap.add_argument(
        "--select",
        choices=("best", "final"),
        default="best",
        help="keep the best held-out CE (stop on patience), or the state at --max-samples",
    )
    ap.add_argument("--max-samples", type=int, default=16_000_000)
    ap.add_argument(
        "--keep-at",
        type=int,
        action="append",
        default=[],
        metavar="SAMPLES",
        help="also keep the full state at this sample count as at_<SAMPLES>.pt; it must be a "
        "measurement point (the first batch multiple at or past a multiple of --eval-every); "
        "repeatable",
    )
    ap.add_argument(
        "--extend",
        type=Path,
        default=None,
        metavar="CKPT",
        help="continue the --select final run that kept CKPT (its final.pt; log.jsonl beside it) "
        "to this --max-samples; one size only, the other settings as that run's",
    )
    ap.add_argument(
        "--extend-tolerance",
        type=float,
        default=0.003,
        help="largest allowed gap between the loaded state's held-out CE and its logged reading",
    )
    ap.add_argument("--probe-rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    import torch

    from tinyalphazero.config import load_config
    from tinyalphazero.distill import (
        open_prefix,
        paired_mean_diff,
        prefix_plan,
        read_curve,
        train_to_best,
    )
    from tinyalphazero.provenance import git_sha
    from tinyalphazero.replay import ReplayBuffer
    from tinyalphazero.teacher import agreement
    from tinyalphazero.train import load_checkpoint, save_checkpoint, train_step_phase2

    def file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    config_path = args.config
    if config_path is None and (args.start.parent / "config.yaml").exists():
        config_path = str(args.start.parent / "config.yaml")
    cfg = load_config(config_path)
    cfg = replace(cfg, train=replace(cfg.train, lr=args.lr))
    device = torch.device(args.device)
    use_bf16 = device.type == "cuda"
    sha = git_sha()

    d1 = open_prefix(args.d1, None)
    new_lengths = [len(ReplayBuffer.open(p, readonly=True)) for p in args.new]
    holdout = ReplayBuffer.open(args.holdout, readonly=True)
    probe = np.sort(
        np.random.default_rng(args.seed).choice(len(d1), size=args.probe_rows, replace=False)
    )
    available = len(d1) + sum(new_lengths)
    sizes = sorted({min(int(s), available) for s in args.sizes.split(",")})
    if sizes[0] < len(d1):
        print(f"every size must hold D1 ({len(d1)} rows)", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"distill_curve: sizes {sizes} (available {available}); lr {args.lr}, batch "
        f"{args.batch}, eval every {args.eval_every}, patience {args.patience}, cap "
        f"{args.max_samples}; device {device}",
        flush=True,
    )

    # Everything that decides what a size's training does. Paths are compared as given
    # (a ring moved behind a symlink keeps its name); the start is compared by content.
    base_settings = {
        "start": str(args.start),
        "start_sha256": file_sha256(args.start),
        "config": config_path,
        "d1": str(args.d1),
        "new": [str(p) for p in args.new],
        "holdout": str(args.holdout),
        "lr": args.lr,
        "batch": args.batch,
        "eval_every": args.eval_every,
        "patience": args.patience,
        "max_samples": args.max_samples,
        "probe_rows": args.probe_rows,
        "seed": args.seed,
        "select": args.select,
        "keep_at": sorted(args.keep_at),
    }
    kept_name = "best.pt" if args.select == "best" else "final.pt"
    # Where train_to_best measures: the first batch multiple at or past each multiple of
    # --eval-every, and the first at or past --max-samples.
    last_point = -(-args.max_samples // args.batch) * args.batch
    points = {
        -(-j * args.eval_every // args.batch) * args.batch
        for j in range(1, args.max_samples // args.eval_every + 2)
    }
    points = {p for p in points if p < last_point} | {last_point}
    off = sorted(k for k in args.keep_at if k not in points)
    if off:
        print(f"--keep-at {off}: not a measurement point of this schedule", file=sys.stderr)
        return 1

    extend_from: dict | None = None
    prior_log: list[dict] = []
    if args.extend is not None:
        if args.select != "final" or len(sizes) != 1:
            print("--extend needs --select final and exactly one size", file=sys.stderr)
            return 1
        extend_from = torch.load(args.extend, map_location="cpu", weights_only=False)
        was = extend_from.get("settings") or {}
        want = {**base_settings, "rows": sizes[0]}
        diff = sorted(
            k for k in want if k not in ("max_samples", "keep_at") and was.get(k) != want[k]
        )
        if extend_from.get("select") != "final" or diff:
            print(
                f"--extend {args.extend}: not the final state of a --select final run with these "
                f"settings (differs in: {', '.join(diff) or 'select'})",
                file=sys.stderr,
            )
            return 1
        at = int(extend_from["samples"])
        j = at // args.eval_every
        if (
            at >= last_point
            or at not in points
            or -(-j * args.eval_every // args.batch) * args.batch != at
        ):
            print(
                f"--extend {args.extend}: stands at {at} samples, which is not a measurement point "
                f"before the end of this schedule (cap {args.max_samples})",
                file=sys.stderr,
            )
            return 1
        log_file = args.extend.parent / "log.jsonl"
        prior_log = (
            [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
            if log_file.exists()
            else []
        )
        if not prior_log or prior_log[-1]["samples"] != at or prior_log[0]["samples"] != 0:
            print(
                f"--extend: {log_file} is not the log of the run that ended at {at}",
                file=sys.stderr,
            )
            return 1
        base_settings["extend"] = {
            "from": str(args.extend),
            "sha256": file_sha256(args.extend),
            "samples": at,
        }

    results: dict[int, dict] = {}
    ce: dict[int, np.ndarray] = {}
    for size in sizes:
        d = args.out / f"size_{size}"
        settings = {**base_settings, "rows": size}
        if (d / "result.json").exists():
            done = json.loads((d / "result.json").read_text())
            if "settings" not in done:
                print(
                    f"size {size}: WARNING result.json predates recorded settings; reused unchecked",
                    flush=True,
                )
            elif done["settings"] != settings:
                diff = sorted(k for k in settings if done["settings"].get(k) != settings[k])
                print(
                    f"size {size}: result.json was made with other settings ({', '.join(diff)}); "
                    "refusing to reuse it. Use another --out, or move the old result away.",
                    file=sys.stderr,
                )
                return 1
            results[size] = done
            ce[size] = np.load(d / "ce_rows.npy")
            print(f"size {size}: done before, skipped", flush=True)
            continue
        d.mkdir(parents=True, exist_ok=True)
        net, _ = load_checkpoint(args.start, device=device)
        net.train()
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=args.lr, weight_decay=cfg.train.weight_decay
        )
        last_path = d / "last.pt"
        resume = None
        if last_path.exists():
            resume = torch.load(last_path, map_location="cpu", weights_only=False)
            if resume.get("settings") != settings:
                print(
                    f"size {size}: {last_path} was made with other settings; refusing to resume. "
                    "Move it away to start this size afresh.",
                    file=sys.stderr,
                )
                return 1
            print(
                f"size {size}: resuming from {last_path} at {resume['samples']} samples", flush=True
            )

        def on_checkpoint(
            state: dict,
            path: Path = last_path,
            settings: dict = settings,
            net: object = net,
            optimizer: object = optimizer,
        ) -> None:
            # A kept point first, then last.pt: a crash between the two resumes from the
            # older last.pt and writes the kept point again. The live net and optimizer are
            # at this state (train_to_best calls here straight after the measurement).
            if state["samples"] in args.keep_at:
                save_checkpoint(
                    path.with_name(f"at_{state['samples']}.pt"), net, optimizer, cfg,
                    state["samples"], "diag", sha,
                    extra={"samples": state["samples"], "sampler_rng": state["rng"],
                           "select": "at", "settings": settings,
                           "updates_skipped": state["skipped"]},
                )  # fmt: skip
            tmp = path.with_suffix(".pt.tmp")
            torch.save({"settings": settings, **state}, tmp)
            os.replace(tmp, path)

        plan = prefix_plan(new_lengths, size - len(d1))
        parts = [d1] + [open_prefix(p, k) for p, k in zip(args.new, plan, strict=True) if k > 0]

        def measure(model: object) -> dict:
            h = agreement(model, holdout, device)
            p = agreement(model, d1, device, rows=probe)
            return {**h, "probe_ce": p["teacher_policy_ce"]}

        def step(batch: dict, net: object = net, optimizer: object = optimizer) -> dict:
            return train_step_phase2(
                batch, net, optimizer, device, cfg.train, use_bf16=use_bf16,
                masked_policy=cfg.phase2.masked_policy,
            )  # fmt: skip

        if resume is None and extend_from is not None:
            # The earlier run's last state, as train_to_best's own saved state: the counters of
            # an uninterrupted run at that measurement (the next one falls at the next multiple
            # of --eval-every), the earlier log, and the best reading so far (logged, not kept).
            net.load_state_dict(extend_from["model"])
            got = measure(net)["teacher_policy_ce"]
            logged = prior_log[-1]["teacher_policy_ce"]
            check = {
                "from": str(args.extend),
                "samples": int(extend_from["samples"]),
                "logged_ce": logged,
                "measured_ce": got,
                "diff": got - logged,
                "tolerance": args.extend_tolerance,
            }
            (d / "extend_check.json").write_text(json.dumps(check, indent=2) + "\n")
            print(
                f"size {size}: extending {args.extend} from {check['samples']} samples; held-out "
                f"CE {got:.4f}, logged {logged:.4f}",
                flush=True,
            )
            if abs(got - logged) > args.extend_tolerance:
                print(
                    f"size {size}: the loaded state reads {got:.4f}, its log {logged:.4f}: not the "
                    "same network or data; stopping before any update",
                    file=sys.stderr,
                )
                return 1
            best_before = min(prior_log, key=lambda r: r["teacher_policy_ce"])
            resume = {
                "select": "final",
                "samples": int(extend_from["samples"]),
                "next_eval": (int(extend_from["samples"]) // args.eval_every + 1) * args.eval_every,
                "since_best": 0,
                "net": extend_from["model"],
                "optimizer": extend_from["optimizer"],
                "rng": extend_from["sampler_rng"],
                "log": prior_log,
                "last_m": {"teacher_policy_ce": logged},
                "last_row": prior_log[-1],
                "best_m": {"teacher_policy_ce": best_before["teacher_policy_ce"]},
                "best_row": best_before,
                "best_samples": best_before["samples"],
                "best_state": None,
                "best_optimizer": None,
                "best_rng": None,
                "skipped": int(extend_from.get("updates_skipped", 0)),
                "best_skipped": int(extend_from.get("updates_skipped", 0)),
            }

        log_path = d / "log.jsonl"
        # On resume the log is rewritten from the saved state: a row written after the last
        # save, by a run that then died, is not part of the resumed run.
        log_path.write_text("".join(json.dumps(r) + "\n" for r in (resume or {}).get("log", [])))

        def on_measure(row: dict, log_path: Path = log_path, size: int = size) -> None:
            with log_path.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(
                f"size {size} samples {row['samples']}: held-out CE "
                f"{row['teacher_policy_ce']:.4f} top1 {row['top1_agreement']:.4f} probe CE "
                f"{row['probe_ce']:.4f}",
                flush=True,
            )

        point = train_to_best(
            net, optimizer, parts, measure, step, args.batch, args.eval_every, args.patience,
            args.max_samples, np.random.default_rng(args.seed), on_measure,
            select=args.select, on_checkpoint=on_checkpoint, resume=resume,
        )  # fmt: skip
        # The kept checkpoint's weights, optimizer state and sampler RNG state are of one moment.
        net.load_state_dict(point.state_dict)
        optimizer.load_state_dict(point.optimizer_state)
        save_checkpoint(
            d / kept_name, net, optimizer, cfg, point.samples_at_best, "diag", sha,
            extra={"samples": point.samples_at_best, "sampler_rng": point.rng_state,
                   "select": args.select, "settings": settings,
                   "updates_skipped": point.skipped},
        )  # fmt: skip
        np.save(d / "ce_rows.npy", point.ce_rows)
        opt_steps = [
            float(v["step"]) for v in point.optimizer_state["state"].values() if "step" in v
        ]
        result = {
            **point.best,
            "samples_at_best": point.samples_at_best,
            "samples_run": point.samples_run,
            "select": args.select,
            "checkpoint": kept_name,
            # Draws are counted whether or not the update was applied (a non-finite gradient
            # skips it): attempted - skipped is the number applied, and optimizer_steps is the
            # count AdamW itself holds for the parameters updated most often (the trunk).
            "updates_attempted": point.samples_at_best // args.batch,
            "updates_skipped": point.skipped,
            "optimizer_steps": int(max(opt_steps)) if opt_steps else 0,
            "kept_at": sorted(k for k in args.keep_at if (d / f"at_{k}.pt").exists()),
            "settings": settings,
            "git_sha": sha,
        }
        if (d / "extend_check.json").exists():
            result["extend_check"] = json.loads((d / "extend_check.json").read_text())
        (d / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        last_path.unlink(missing_ok=True)
        results[size], ce[size] = result, point.ce_rows

    start = json.loads((args.out / f"size_{sizes[0]}" / "log.jsonl").read_text().splitlines()[0])
    summary: dict = {
        "start": {k: start[k] for k in ("teacher_policy_ce", "top1_agreement", "probe_ce")},
        "curve": [
            {
                "rows": results[s]["rows"],
                "teacher_policy_ce": results[s]["teacher_policy_ce"],
                "top1_agreement": results[s]["top1_agreement"],
                "value_mse_vs_teacher": results[s]["value_mse_vs_teacher"],
                "probe_ce": results[s]["probe_ce"],
                "samples_at_best": results[s]["samples_at_best"],
            }
            for s in sizes
        ],
        "teacher_entropy": results[sizes[-1]]["teacher_entropy"],
    }
    if len(sizes) >= 2:
        d3, d4 = sizes[-2], sizes[-1]
        delta_top = paired_mean_diff(ce[d3], ce[d4], resamples=args.resamples, seed=0)
        fit_gap = results[d4]["teacher_policy_ce"] - results[d4]["probe_ce"]
        summary.update(
            {
                "delta_top": {"from_rows": d3, "to_rows": d4, **delta_top},
                "delta_first_to_last": paired_mean_diff(
                    ce[sizes[0]], ce[d4], resamples=args.resamples, seed=0
                ),
                "fit_gap_top": fit_gap,
                "reading": read_curve(delta_top, fit_gap),
            }
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary.get(k) for k in ("delta_top", "fit_gap_top", "reading")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
