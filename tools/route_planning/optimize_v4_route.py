#!/usr/bin/env python3
"""Choose lane orders that reduce moving-target temporal blind spots."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


V3_NORTH = (0, 1, 3, 6, 7, 5, 4, 2)
V3_SOUTH = (7, 6, 4, 1, 0, 2, 3, 5)
LANE_SPACING_M = 75.0
LANE_LENGTH_M = 1760.0
X_LO = 120.0
X_HI = 1880.0


def _route_cost(order, home_y, band_min, speed_mps):
    ys = [band_min + (index + 0.5) * LANE_SPACING_M for index in order]
    ingress = math.hypot(X_LO - 2.3, ys[0] - home_y)
    cross = sum(abs(second - first) for first, second in zip(ys, ys[1:]))
    egress = math.hypot(X_LO - 2.3, ys[-1] - home_y)
    return (2.0 * LANE_LENGTH_M * 0.0 + 8.0 * LANE_LENGTH_M
            + ingress + cross + egress) / speed_mps


def _coarse_max_distance(order):
    early = sorted(order[:4])
    samples = np.linspace(0.0, 8.0, 257)
    centres = np.asarray([value + 0.5 for value in early])
    return float(np.max(np.min(np.abs(
        samples[:, None] - centres[None, :]), axis=1))) * LANE_SPACING_M


def _target_walks(seed, layouts, band_min, band_max, duration_sec):
    rng = np.random.default_rng(seed)
    xs = np.empty((layouts, duration_sec + 1), dtype=np.float32)
    ys = np.empty_like(xs)
    xs[:, 0] = rng.uniform(500.0, 1700.0, layouts)
    ys[:, 0] = rng.uniform(band_min + 20.0, band_max - 20.0, layouts)
    heading = rng.uniform(0.0, 2.0 * math.pi, layouts)
    for stamp in range(duration_sec):
        heading += rng.normal(0.0, 0.16, layouts)
        vx = np.cos(heading)
        vy = np.sin(heading)
        x = xs[:, stamp]
        y = ys[:, stamp]
        vx += np.where(x < 560.0, (560.0 - x) * 0.08, 0.0)
        vx -= np.where(x > 1640.0, (x - 1640.0) * 0.08, 0.0)
        vy += np.where(y < band_min + 60.0,
                       (band_min + 60.0 - y) * 0.08, 0.0)
        vy -= np.where(y > band_max - 60.0,
                       (y - (band_max - 60.0)) * 0.08, 0.0)
        xs[:, stamp + 1] = x + vx
        ys[:, stamp + 1] = y + vy
    return xs, ys


def _evaluate(order, xs, ys, band_min, speed_mps, usable_range_m):
    layouts, sample_count = xs.shape
    elapsed = np.zeros(layouts, dtype=np.float64)
    contacts = np.zeros(layouts, dtype=np.int16)
    first = np.full(layouts, np.inf)
    previous_y = None
    for visit, physical in enumerate(order):
        lane_y = band_min + (physical + 0.5) * LANE_SPACING_M
        if previous_y is not None:
            elapsed += abs(lane_y - previous_y) / speed_mps
        # Solve the approximate encounter time at the target's current x,
        # then sample the correlated 1 m/s walk at that time.  A second pass
        # refines the index after target motion without expensive rendering.
        base = elapsed.copy()
        initial_index = np.minimum(sample_count - 1, base.astype(np.int64))
        target_x = xs[np.arange(layouts), initial_index]
        along = ((target_x - X_LO) if visit % 2 == 0
                 else (X_HI - target_x)) / speed_mps
        encounter = np.maximum(0.0, base + along)
        index = np.minimum(sample_count - 1, encounter.astype(np.int64))
        cross_error = np.abs(ys[np.arange(layouts), index] - lane_y)
        visible = cross_error <= usable_range_m
        contacts += visible.astype(np.int16)
        first = np.minimum(first, np.where(visible, encounter, np.inf))
        elapsed += LANE_LENGTH_M / speed_mps
        previous_y = lane_y
    return {
        "p_zero": float(np.mean(contacts == 0)),
        "p_under_two_contacts": float(np.mean(contacts < 2)),
        "contacts_median": float(np.median(contacts)),
        "first_contact_p90_sec": (
            float(np.percentile(first[np.isfinite(first)], 90.0))
            if np.any(np.isfinite(first)) else None),
    }


def optimize(seed, layouts, speed_mps, band_min, band_max, home_y,
             usable_range_m, baseline):
    duration = 1800
    xs, ys = _target_walks(seed, layouts, band_min, band_max, duration)
    baseline_cost = _route_cost(baseline, home_y, band_min, speed_mps)
    ranked = []
    eligible = 0
    for order in itertools.permutations(range(8)):
        if _coarse_max_distance(order) > 112.5 + 1e-9:
            continue
        cost = _route_cost(order, home_y, band_min, speed_mps)
        if cost > baseline_cost + 1e-9:
            continue
        eligible += 1
        metrics = _evaluate(
            order, xs, ys, band_min, speed_mps, usable_range_m)
        key = (
            metrics["p_zero"],
            metrics["p_under_two_contacts"],
            metrics["first_contact_p90_sec"],
            -metrics["contacts_median"],
            cost,
            order,
        )
        ranked.append((key, order, cost, metrics))
    ranked.sort(key=lambda row: row[0])
    _key, order, cost, metrics = ranked[0]
    return {
        "selected_order": list(order),
        "eligible_order_count": eligible,
        "estimated_route_sec": cost,
        "metrics": metrics,
        "baseline": {
            "order": list(baseline),
            "estimated_route_sec": baseline_cost,
            "metrics": _evaluate(
                baseline, xs, ys, band_min, speed_mps, usable_range_m),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=20260813)
    parser.add_argument("--layouts", type=int, default=1000)
    parser.add_argument("--speed-mps", type=float, default=9.5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; refusing to overwrite")
    if args.layouts < 1000:
        parser.error("v4 qualification search requires at least 1000 layouts")
    north = optimize(
        args.seed, args.layouts, args.speed_mps, 300.0, 900.0, 8.0,
        55.0, V3_NORTH)
    middle = optimize(
        args.seed + 1, args.layouts, args.speed_mps, -300.0, 300.0, 0.0,
        80.0, V3_NORTH)
    south = optimize(
        args.seed + 2, args.layouts, args.speed_mps, -900.0, -300.0, -8.0,
        80.0, V3_SOUTH)
    report = {
        "schema_version": 1,
        "seed": args.seed,
        "layout_count": args.layouts,
        "speed_mps": args.speed_mps,
        "objective_priority": [
            "zero-contact rate", "fewer-than-two-contacts rate",
            "first-contact P90", "median contacts", "route time"],
        "uav0_north_person": north,
        "uav1_middle_suv": middle,
        "uav2_south_suv": south,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
