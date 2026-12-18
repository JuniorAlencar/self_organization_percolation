#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from topology_parallel import default_jobs, ordered_parallel_map, positive_jobs


FILENAME_TAG_RE = re.compile(
    r"_seed_(?P<seed>-?\d+)_.*_P0_(?P<P0>[^_]+)_p0_(?P<p0>[^_.]+(?:\.[^_.]+)?)"
)


BOX_OBSERVABLES = {
    "d_bulk": ("box_counting_component", "counts"),
    "d_f": ("box_counting_component", "counts"),
    "d_hull": ("hull_complete", "box_counts"),
    "d_hull_ext": ("hull_external", "box_counts"),
}


PARAM_COLUMNS = [
    "type_percolation",
    "num_colors",
    "dim",
    "L",
    "f_T",
    "c",
    "rho",
    "gap_over_L",
    "P0",
    "p0",
]


GROUP_DIR_COLUMNS = ["type_percolation", "dim", "L", "f_T", "c", "rho"]


def parse_prefixed_int(text: str, prefix: str) -> int:
    if not text.startswith(prefix):
        raise ValueError(f"expected {prefix!r} in {text!r}")
    return int(text.removeprefix(prefix))


def parse_prefixed_float(text: str, prefix: str) -> float:
    if not text.startswith(prefix):
        raise ValueError(f"expected {prefix!r} in {text!r}")
    value = text.removeprefix(prefix)
    if value.endswith("L"):
        value = value[:-1]
    return float(value)


def parse_params_from_path(path: Path, raw_root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    rel = path.relative_to(raw_root)
    parts = rel.parts
    if len(parts) < 11:
        raise ValueError(f"unexpected counts path: {path}")

    filename_match = FILENAME_TAG_RE.search(path.name)
    meta = payload.get("meta", {}) if isinstance(payload.get("meta"), dict) else {}
    return {
        "type_percolation": parts[0].removesuffix("_percolation"),
        "num_colors": parse_prefixed_int(parts[1], "num_colors_"),
        "dim": parse_prefixed_int(parts[2], "dim_"),
        "L": parse_prefixed_int(parts[3], "L_"),
        "f_T": parse_prefixed_float(parts[5], "fT_"),
        "c": parse_prefixed_float(parts[6], "c_"),
        "rho": parse_prefixed_float(parts[7], "rho_"),
        "gap_over_L": parse_prefixed_float(parts[8], "gap_"),
        "P0": float(filename_match.group("P0")) if filename_match else None,
        "p0": float(filename_match.group("p0")) if filename_match else None,
        "file_seed": int(filename_match.group("seed")) if filename_match else meta.get("seed"),
    }


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def group_key(params: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(params.get(col) for col in PARAM_COLUMNS)


def key_to_params(key: tuple[Any, ...]) -> dict[str, Any]:
    return dict(zip(PARAM_COLUMNS, key, strict=True))


def compact_value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def param_token(name: str, value: Any) -> str:
    return f"{name}_{compact_value(value)}"


def group_output_dir(out_root: Path, params: dict[str, Any]) -> Path:
    return out_root.joinpath(
        f"{params['type_percolation']}_percolation",
        param_token("dim", params["dim"]),
        param_token("L", params["L"]),
        param_token("fT", params["f_T"]),
        param_token("c", params["c"]),
        param_token("rho", params["rho"]),
    )


def processed_counts_name(params: dict[str, Any]) -> str:
    return f"counts_P0_{compact_value(params['P0'])}_p0_{compact_value(params['p0'])}.json"


def sample_key(sample: dict[str, Any]) -> tuple[Any, Any]:
    return (
        sample.get("source_file", sample.get("sample_id")),
        sample.get("sample_index"),
    )


def load_existing_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        return {}
    return payload


def params_from_meta(meta: dict[str, Any]) -> dict[str, Any] | None:
    params = {col: meta.get(col) for col in PARAM_COLUMNS}
    if any(params[col] is None for col in PARAM_COLUMNS):
        return None
    return params


def discover_existing_outputs(out_root: Path) -> dict[tuple[Any, ...], list[dict[str, Any]]]:
    existing: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(out_root.glob("**/counts_P0_*_p0_*.json")):
        payload = load_existing_payload(path)
        meta = payload.get("meta", {})
        if not isinstance(meta, dict):
            continue
        params = params_from_meta(meta)
        if params is None:
            continue
        existing[group_key(params)].append({
            "path": path,
            "params": params,
            "samples": payload.get("samples", []) if isinstance(payload.get("samples"), list) else [],
        })
    return existing


def normalize_existing_processed_sample(sample: dict[str, Any]) -> dict[str, Any]:
    if "spanning_clusters" not in sample:
        sample["cluster_role"] = "legacy_largest_component_spanning_unknown"
        sample["num_spanning_clusters"] = None
    properties = sample.get("properties")
    if not isinstance(properties, dict):
        return sample
    d_min = properties.get("d_min")
    if isinstance(d_min, dict):
        if "ell_min" not in d_min and "ell" in d_min:
            d_min["ell_mean"] = d_min.get("ell_mean", d_min["ell"])
            d_min["ell_min"] = d_min["ell"]
            d_min["legacy_d_min_fallback"] = True
            d_min["legacy_d_min_fallback_reason"] = (
                "Processed sample did not contain ell_min and raw counts were not available; "
                "ell_min was set to the existing ell series for backward compatibility."
            )
        d_min["y_name"] = "ell_min"
        d_min["default_y"] = "ell_min"
        d_min["ell"] = d_min["ell_min"]
    if "d_min_yardstick" not in properties:
        properties["d_min_yardstick"] = {
            "x_name": "L_over_R",
            "y_name": "N_R",
            "defined": False,
            "reason_if_undefined": "missing_in_existing_processed_sample",
            "path_length": None,
            "R": [],
            "L_over_R": [],
            "N_R": [],
        }
    return sample


def merge_samples(
    existing_samples: list[dict[str, Any]],
    new_samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int, int]:
    merged_by_key: dict[tuple[Any, Any], dict[str, Any]] = {}
    order: list[tuple[Any, Any]] = []

    for sample in existing_samples:
        sample = normalize_existing_processed_sample(sample)
        key = sample_key(sample)
        if key not in merged_by_key:
            order.append(key)
        merged_by_key[key] = sample

    appended = 0
    updated = 0
    for sample in new_samples:
        key = sample_key(sample)
        if key in merged_by_key:
            updated += 1
        else:
            appended += 1
            order.append(key)
        merged_by_key[key] = sample

    return [merged_by_key[key] for key in order], appended, updated


def box_curve_for_sample(
    sample: dict[str, Any],
    observable: str,
    L: int,
    epsilon_min: float | None,
    epsilon_max: float | None,
) -> list[dict[str, Any]]:
    section_key, rows_key = BOX_OBSERVABLES[observable]
    section = sample.get(section_key)
    if not isinstance(section, dict):
        return []
    if section_key.startswith("hull") and not section.get("defined", False):
        return []
    rows = section.get(rows_key, [])
    by_eps: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        eps = finite_float(row.get("epsilon"))
        count = finite_float(row.get("num_boxes"))
        if eps is None or count is None or eps <= 0 or count <= 0:
            continue
        if epsilon_min is not None and eps < epsilon_min:
            continue
        if epsilon_max is not None and eps > epsilon_max:
            continue
        by_eps[int(eps)].append(count)

    curve = []
    for eps in sorted(by_eps):
        counts = by_eps[eps]
        avg_count = mean(counts)
        curve.append({
            "observable": observable,
            "epsilon": eps,
            "L_over_epsilon": float(L) / float(eps),
            "mean_count": avg_count,
            "n_offsets": len(counts),
        })
    return curve


def box_series(curve: list[dict[str, Any]], y_name: str) -> dict[str, Any]:
    return {
        "x_name": "L_over_epsilon",
        "y_name": y_name,
        "epsilon": [row["epsilon"] for row in curve],
        "L_over_epsilon": [row["L_over_epsilon"] for row in curve],
        y_name: [row["mean_count"] for row in curve],
        "n_offsets": [row["n_offsets"] for row in curve],
    }


def minimum_path_yardstick_series(sample: dict[str, Any], L: int) -> dict[str, Any]:
    path = sample.get("minimum_path_yardstick")
    if not isinstance(path, dict) or not path.get("defined", False):
        return {
            "x_name": "L_over_R",
            "y_name": "N_R",
            "defined": False,
            "reason_if_undefined": (
                path.get("reason_if_undefined", "missing_minimum_path_yardstick")
                if isinstance(path, dict)
                else "missing_minimum_path_yardstick"
            ),
            "path_length": None,
            "R": [],
            "L_over_R": [],
            "N_R": [],
        }

    radii: list[int] = []
    l_over_r: list[float] = []
    counts: list[int] = []
    for row in path.get("counts", []):
        if not isinstance(row, dict):
            continue
        radius = finite_float(row.get("R"))
        num_spheres = finite_float(row.get("num_spheres"))
        if radius is None or num_spheres is None or radius <= 0 or num_spheres <= 0:
            continue
        radii.append(int(radius))
        l_over_r.append(float(L) / float(radius))
        counts.append(int(num_spheres))

    return {
        "x_name": "L_over_R",
        "y_name": "N_R",
        "defined": True,
        "path_length": path.get("path_length"),
        "base_site": path.get("base_site"),
        "top_site": path.get("top_site"),
        "base_coordinates": path.get("base_coordinates", []),
        "top_coordinates": path.get("top_coordinates", []),
        "R": radii,
        "L_over_R": l_over_r,
        "N_R": counts,
    }


def chemical_curve_for_sample(
    sample: dict[str, Any],
    r_min: float | None,
    r_max: float | None,
) -> list[dict[str, Any]]:
    chemical = sample.get("chemical_distance")
    if not isinstance(chemical, dict):
        return []
    radial_min_path = chemical.get("radial_min_path")
    if isinstance(radial_min_path, list):
        curve = []
        for fallback_idx, row in enumerate(radial_min_path):
            if not isinstance(row, dict):
                continue
            r_at_min_ell = finite_float(row.get("r_at_min_ell"))
            r_center = finite_float(row.get("r_center"))
            r_mean = finite_float(row.get("r_mean"))
            min_ell = finite_float(row.get("ell_min"))
            max_ell = finite_float(row.get("ell_max"))
            pairs = finite_float(row.get("pairs"))
            r_value = r_at_min_ell if r_at_min_ell is not None else r_center if r_center is not None else r_mean
            if r_value is None or min_ell is None or r_value <= 0 or min_ell <= 0:
                continue
            if r_min is not None and r_value < r_min:
                continue
            if r_max is not None and r_value > r_max:
                continue
            curve.append({
                "observable": "d_min",
                "bin_index": int(row.get("bin_index", fallback_idx)),
                "mean_r": r_mean if r_mean is not None else r_value,
                "r_at_min_ell": r_value,
                "mean_ell": finite_float(row.get("ell_mean")) or min_ell,
                "ell_std": finite_float(row.get("ell_std")) or 0.0,
                "min_ell": min_ell,
                "max_ell": max_ell if max_ell is not None else min_ell,
                "truncated": bool(row.get("truncated", False)),
                "pairs": int(pairs) if pairs is not None else 0,
            })
        if curve:
            return curve
    bins: dict[int, dict[str, float]] = defaultdict(
        lambda: {
            "count": 0.0,
            "sum_r": 0.0,
            "sum_ell": 0.0,
            "sum_ell2": 0.0,
            "min_ell": math.inf,
            "max_ell": 0.0,
        }
    )
    max_chemical_distance = finite_float(chemical.get("max_chemical_distance"))
    for origin in chemical.get("origins", []):
        for idx, row in enumerate(origin.get("bins", [])):
            count = finite_float(row.get("count"))
            sum_r = finite_float(row.get("sum_r"))
            sum_ell = finite_float(row.get("sum_ell"))
            sum_ell2 = finite_float(row.get("sum_ell2"))
            if count is None or sum_r is None or sum_ell is None or count <= 0:
                continue
            mean_r = sum_r / count
            mean_ell = sum_ell / count
            if mean_r <= 0 or mean_ell <= 0:
                continue
            if r_min is not None and mean_r < r_min:
                continue
            if r_max is not None and mean_r > r_max:
                continue
            bins[idx]["count"] += count
            bins[idx]["sum_r"] += sum_r
            bins[idx]["sum_ell"] += sum_ell
            bins[idx]["sum_ell2"] += sum_ell2 if sum_ell2 is not None else 0.0
            min_ell = finite_float(row.get("min_ell"))
            max_ell = finite_float(row.get("max_ell"))
            r_at_min_ell = finite_float(row.get("r_at_min_ell"))
            r_center = finite_float(row.get("r_center"))
            if min_ell is not None:
                current_min_ell = bins[idx]["min_ell"]
                current_r_at_min = bins[idx].get("r_at_min_ell", math.inf)
                candidate_r_at_min = (
                    r_at_min_ell
                    if r_at_min_ell is not None
                    else r_center if r_center is not None
                    else mean_r
                )
                if (
                    min_ell < current_min_ell or
                    (
                        min_ell == current_min_ell and
                        candidate_r_at_min < current_r_at_min
                    )
                ):
                    bins[idx]["min_ell"] = min_ell
                    bins[idx]["r_at_min_ell"] = candidate_r_at_min
            if max_ell is not None:
                bins[idx]["max_ell"] = max(bins[idx]["max_ell"], max_ell)

    curve = []
    for idx in sorted(bins):
        row = bins[idx]
        count = row["count"]
        if count <= 0:
            continue
        mean_ell = row["sum_ell"] / count
        ell_var = max(0.0, row["sum_ell2"] / count - mean_ell * mean_ell)
        max_ell = row["max_ell"]
        curve.append({
            "observable": "d_min",
            "bin_index": idx,
            "mean_r": row["sum_r"] / count,
            "r_at_min_ell": row.get("r_at_min_ell"),
            "mean_ell": mean_ell,
            "ell_std": math.sqrt(ell_var),
            "min_ell": None if math.isinf(row["min_ell"]) else row["min_ell"],
            "max_ell": max_ell,
            "truncated": (
                max_chemical_distance is not None and
                max_chemical_distance > 0 and
                max_ell >= max_chemical_distance
            ),
            "pairs": int(count),
        })
    return curve


def chemical_series(curve: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "x_name": "r",
        "y_name": "ell_min",
        "default_y": "ell_min",
        "bin_index": [row["bin_index"] for row in curve],
        "r": [
            row["r_at_min_ell"] if row.get("r_at_min_ell") is not None else row["mean_r"]
            for row in curve
        ],
        "r_mean": [row["mean_r"] for row in curve],
        "r_at_min_ell": [row.get("r_at_min_ell") for row in curve],
        "ell": [row["min_ell"] for row in curve],
        "ell_mean": [row["mean_ell"] for row in curve],
        "ell_std": [row["ell_std"] for row in curve],
        "ell_min": [row["min_ell"] for row in curve],
        "ell_max": [row["max_ell"] for row in curve],
        "truncated": [row["truncated"] for row in curve],
        "pairs": [row["pairs"] for row in curve],
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def remove_legacy_flat_outputs(out_root: Path) -> None:
    for filename in [
        "fractal_dimension_samples.csv",
        "fractal_dimensions.csv",
        "fractal_dimensions_long.csv",
        "box_counting_curves.csv",
        "chemical_distance_curves.csv",
    ]:
        path = out_root / filename
        if path.exists():
            path.unlink()


def remove_legacy_group_outputs(group_dir: Path) -> None:
    for filename in [
        "fractal_dimension_samples.csv",
        "fractal_dimensions.csv",
        "fractal_dimensions_long.csv",
        "box_counting_curves.csv",
        "chemical_distance_curves.csv",
    ]:
        path = group_dir / filename
        if path.exists():
            path.unlink()


def process_spanning_sample(sample: dict[str, Any], L: int,
                            args: argparse.Namespace) -> dict[str, Any]:
    clusters = sample["spanning_clusters"]
    if not isinstance(clusters, list) or sample.get("num_spanning_clusters") != len(clusters):
        raise ValueError("num_spanning_clusters must match spanning_clusters")
    ordered = sorted(clusters, key=lambda cluster: (
        -cluster["component"]["num_sites"], cluster["component"]["component_seed"]
    ))
    processed = []
    for index, cluster in enumerate(ordered):
        bulk = box_series(box_curve_for_sample(
            cluster, "d_bulk", L, args.box_epsilon_min, args.box_epsilon_max
        ), "N_bulk")
        sp_edges = cluster.get("shortest_path_edges")
        if sp_edges is None:
            sp_edges = cluster.get("minimum_path_yardstick", {}).get("path_length")
        processed.append({
            "cluster_index": index,
            "source_cluster_index": cluster.get("cluster_index", index),
            "cluster_role": "largest_spanning" if index == 0 else "other_spanning",
            "is_largest_spanning": index == 0,
            "species": cluster.get("species"),
            "component": cluster["component"],
            "hull_length": cluster.get("hull_length"),
            "full_boundary_length": cluster.get("full_boundary_length"),
            "interspecies_boundary_length": cluster.get("interspecies_boundary_length"),
            "shortest_path_edges": sp_edges,
            "d_bulk": cluster.get("d_bulk"),
            "d_min": cluster.get("d_min"),
            "properties": {
                "d_bulk": bulk,
                "d_min": minimum_path_yardstick_series(cluster, L),
                "d_min_chemical": chemical_series(chemical_curve_for_sample(
                    cluster, args.chemical_r_min, args.chemical_r_max
                )),
            },
        })
    return {
        "topology_schema_version": 3,
        "anchor_z": sample.get("anchor_z"),
        "slab_top_z": sample.get("slab_top_z"),
        "t_stab": sample.get("t_stab"),
        "num_spanning_clusters": len(processed),
        "largest_spanning_cluster_index": 0 if processed else None,
        "interspecies_contact_bonds": sample.get("interspecies_contact_bonds"),
        "interspecies_contact_sites": sample.get("interspecies_contact_sites"),
        "spanning_interspecies_bonds": sample.get("spanning_interspecies_bonds"),
        "spanning_interspecies_sites": sample.get("spanning_interspecies_sites"),
        "spanning_clusters": processed,
    }


def cluster_summary_rows(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for sample in samples:
        for cluster in sample.get("spanning_clusters", []):
            row = {key: sample.get(key) for key in
                   ("sample_id", "source_file", "sample_index", "seed", "num_spanning_clusters")}
            row.update({key: cluster.get(key) for key in
                        ("cluster_index", "cluster_role", "is_largest_spanning", "species",
                         "hull_length", "full_boundary_length",
                         "interspecies_boundary_length", "shortest_path_edges")})
            row.update({key: cluster["component"].get(key) for key in ("num_sites", "num_bonds")})
            for name in ("d_bulk", "d_min"):
                fit = cluster.get(name) or {}
                for metric in ("value", "r_squared", "num_scales", "min_scale", "max_scale", "reason_if_undefined"):
                    row[f"{name}_{metric}"] = fit.get(metric)
            rows.append(row)
    return rows


CLUSTER_COLUMNS = [
    "sample_id", "source_file", "sample_index", "seed", "num_spanning_clusters",
    "cluster_index", "cluster_role", "is_largest_spanning", "species",
    "num_sites", "num_bonds",
    "hull_length", "full_boundary_length", "interspecies_boundary_length", "shortest_path_edges",
    *[f"{name}_{metric}" for name in ("d_bulk", "d_min") for metric in
      ("value", "r_squared", "num_scales", "min_scale", "max_scale", "reason_if_undefined")],
]


def process_count_file(task):
    path, raw_root, args = task
    payload = json.loads(path.read_text())
    params = parse_params_from_path(path, raw_root, payload)
    gkey = group_key(params)
    samples = []

    for sample_pos, sample in enumerate(payload.get("samples", [])):
        if not isinstance(sample, dict) or not sample.get("eligible", True):
            continue
        sample_index = sample.get("sample_index", sample_pos)
        sample_id = f"{path.stem}:sample_{sample_index}"
        L = int(sample.get("L", params["L"]))
        if "spanning_clusters" in sample:
            samples.append({
                "sample_id": sample_id,
                "source_file": str(path.relative_to(raw_root)),
                "sample_index": sample_index,
                "seed": params.get("file_seed"),
                **process_spanning_sample(sample, L, args),
            })
            continue
        properties: dict[str, Any] = {}

        for observable, y_name in [
            ("d_f", "N_bulk"),
            ("d_hull", "N_hull"),
            ("d_hull_ext", "N_hull_ext"),
        ]:
            curve = box_curve_for_sample(
                sample,
                observable,
                L,
                args.box_epsilon_min,
                args.box_epsilon_max,
            )
            properties[observable] = box_series(curve, y_name)

        curve = chemical_curve_for_sample(sample, args.chemical_r_min, args.chemical_r_max)
        properties["d_min"] = chemical_series(curve)
        properties["d_min_yardstick"] = minimum_path_yardstick_series(sample, L)

        samples.append({
            "sample_id": sample_id,
            "source_file": str(path.relative_to(raw_root)),
            "sample_index": sample_index,
            "seed": params.get("file_seed"),
            "properties": properties,
            "cluster_role": "legacy_largest_component_spanning_unknown",
            "num_spanning_clusters": None,
        })

    return gkey, str(path.relative_to(raw_root)), samples


def stat_signature(paths, root):
    signature = []
    for path in sorted(paths):
        stat = path.stat()
        signature.append([str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns])
    return signature


def counts_input_state(args, raw_root, count_paths):
    implementation = hashlib.sha256()
    for name in ("process_counts.py", "topology_parallel.py"):
        implementation.update(Path(__file__).with_name(name).read_bytes())
    return {
        "implementation": implementation.hexdigest(),
        "raw_root": str(raw_root),
        "filters": [args.box_epsilon_min, args.box_epsilon_max,
                    args.chemical_r_min, args.chemical_r_max],
        "files": stat_signature(count_paths, raw_root),
    }


def counts_output_state(out_root):
    paths = [
        path for path in out_root.rglob("*")
        if path.is_file()
        and not path.name.startswith(".counts_state")
        and not path.name.startswith(".stfolder")
        and not path.name.startswith(".syncthing")
    ]
    return stat_signature(paths, out_root)


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
        fh.write("\n")
    temporary.replace(path)


def process_counts(args: argparse.Namespace) -> dict[str, Any]:
    sop_root = args.sop_root.resolve()
    raw_root = sop_root / args.raw_dir
    out_root = sop_root / args.out_dir
    count_paths = sorted(
        set(raw_root.glob("**/counts/*_counts.topology"))
        | set(raw_root.glob("**/counts/*_counts.json"))
    )
    input_state = counts_input_state(args, raw_root, count_paths)
    state_path = out_root / ".counts_state.json"
    if not state_path.exists():
        conflicts = sorted(out_root.glob(".counts_state.sync-conflict*.json"))
        if conflicts:
            state_path = conflicts[-1]

    require_manifests = getattr(args, "require_manifests", True)
    if not args.refresh and not require_manifests:
        manifest_file = out_root / "manifest.json"
        if manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text())
                manifest["dry_run"] = args.dry_run
                manifest["skipped_unchanged"] = True
                print("[process_counts] adopted existing published counts from manifest; skipped reprocessing (manifests not required)")
                if not args.dry_run and not (out_root / ".counts_state.json").exists():
                    write_json_atomic(out_root / ".counts_state.json", {"inputs": input_state, "outputs": counts_output_state(out_root)})
                return manifest
            except Exception:
                pass
        elif (out_root / "split_outputs.csv").exists():
            print("[process_counts] adopted existing split_outputs.csv; skipped reprocessing (manifests not required)")
            return {
                "processing": "counts",
                "dry_run": args.dry_run,
                "skipped_unchanged": True,
                "n_raw_count_files_this_run": 0,
                "n_parameter_sets": 0,
            }

    if not args.refresh and state_path.exists():
        try:
            state = json.loads(state_path.read_text())
            if (isinstance(state, dict) and state.get("inputs") == input_state
                    and (out_root / "manifest.json").exists()
                    and state.get("outputs") == counts_output_state(out_root)):
                manifest = json.loads((out_root / "manifest.json").read_text())
                manifest["dry_run"] = args.dry_run
                manifest["skipped_unchanged"] = True
                print("[process_counts] unchanged inputs/options/outputs; skipped JSON parsing and publishing")
                return manifest
        except (OSError, ValueError, TypeError):
            pass  # A missing/corrupt cache is always safe to rebuild.
    if not args.dry_run:
        # Invalidate before writing so a partial failed run cannot be skipped.
        state_path.unlink(missing_ok=True)
        remove_legacy_flat_outputs(out_root)
    existing_outputs = discover_existing_outputs(out_root)

    files_by_group: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    samples_by_group: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)

    tasks = ((path, raw_root, args) for path in count_paths)
    for gkey, source_file, samples in ordered_parallel_map(process_count_file, tasks, args.jobs):
        files_by_group[gkey].add(source_file)
        samples_by_group[gkey].extend(samples)

    split_outputs = []
    all_groups = sorted(set(existing_outputs) | set(samples_by_group))
    for gkey in all_groups:
        params = (
            existing_outputs[gkey][0]["params"]
            if gkey in existing_outputs and existing_outputs[gkey]
            else key_to_params(gkey)
        )
        group_dir = group_output_dir(out_root, params)
        if not args.dry_run:
            remove_legacy_group_outputs(group_dir)
            group_dir.mkdir(parents=True, exist_ok=True)
        output_path = group_dir / processed_counts_name(params)
        existing_samples = []
        existing_paths = []
        for item in existing_outputs.get(gkey, []):
            existing_paths.append(item["path"])
            existing_samples.extend([
                sample for sample in item["samples"]
                if isinstance(sample, dict)
            ])
        merged_samples, appended_samples, updated_samples = merge_samples(
            existing_samples,
            samples_by_group.get(gkey, []),
        )
        merged_source_files = {
            sample["source_file"]
            for sample in merged_samples
            if isinstance(sample.get("source_file"), str)
        }
        legacy_d_min_fallback_samples = sum(
            1
            for sample in merged_samples
            if sample.get("properties", {}).get("d_min", {}).get("legacy_d_min_fallback") is True
        )
        d_min_yardstick_samples = sum(
            1
            for sample in merged_samples
            if (sample.get("properties", {}).get("d_min_yardstick", {}).get("defined") is True
                or any(cluster.get("properties", {}).get("d_min", {}).get("defined") is True
                       for cluster in sample.get("spanning_clusters", [])))
        )
        cluster_rows = cluster_summary_rows(merged_samples)
        spanning_stats = {
            "n_spanning_clusters": len(cluster_rows),
            "n_largest_spanning_clusters": sum(row["is_largest_spanning"] for row in cluster_rows),
            "n_other_spanning_clusters": sum(not row["is_largest_spanning"] for row in cluster_rows),
            "n_samples_without_spanning": sum(sample.get("num_spanning_clusters") == 0 for sample in merged_samples),
            "n_legacy_samples": sum("spanning_clusters" not in sample for sample in merged_samples),
        }
        output_payload = {
            "meta": {
                **{col: params.get(col) for col in PARAM_COLUMNS},
                "schema_version": 2,
                "cluster_roles": {
                    "largest_spanning": "largest spanning cluster by number of sites in its sample",
                    "other_spanning": "each remaining spanning cluster, kept separately",
                    "legacy_largest_component_spanning_unknown": "legacy data without spanning classification",
                },
                "spanning_relations": {
                    "d_bulk": "N_bulk ~ (L_over_epsilon)^d_bulk",
                    "d_min": "N_R ~ (L_over_R)^d_min (shortest bottom-to-top path)",
                    "d_min_chemical": "ell_min ~ r^d_min (alternative radial series)",
                },
                "estimates_note": "d_bulk/d_min fits are copied from C++; curve filters do not refit them",
                "legacy_relations": {
                    "d_f": "N_bulk ~ (L_over_epsilon)^d_f",
                    "d_hull": "N_hull ~ (L_over_epsilon)^d_hull",
                    "d_hull_ext": "N_hull_ext ~ (L_over_epsilon)^d_hull_ext",
                    "d_min": "ell ~ r^d_min",
                    "d_min_yardstick": "N_R ~ (L_over_R)^d_min_yardstick",
                },
                "chemical_distance_note": (
                    "No L rescaling is applied to chemical-distance curves. The radial series "
                    "uses ell_min over all bins. ell_mean, ell_max and truncated flags "
                    "are kept only as diagnostics."
                ),
                **spanning_stats,
                "n_count_files": len(merged_source_files),
                "n_samples": len(merged_samples),
                "n_legacy_d_min_fallback_samples": legacy_d_min_fallback_samples,
                "n_d_min_yardstick_samples": d_min_yardstick_samples,
                "last_run_new_samples": appended_samples,
                "last_run_updated_samples": updated_samples,
            },
            "samples": merged_samples,
        }
        if not args.dry_run:
            write_json_atomic(output_path, output_payload)
            write_csv(output_path.with_suffix(".clusters.csv"), cluster_rows, CLUSTER_COLUMNS)
            write_csv(output_path.with_suffix(".samples.csv"), merged_samples, [
                "sample_id", "source_file", "sample_index", "seed", "anchor_z", "slab_top_z", "t_stab",
                "num_spanning_clusters", "largest_spanning_cluster_index",
                "interspecies_contact_bonds", "interspecies_contact_sites",
                "spanning_interspecies_bonds", "spanning_interspecies_sites",
                "cluster_role",
            ])
        split_outputs.append({
            **params,
            **spanning_stats,
            "path": str(output_path),
            "n_count_files": len(merged_source_files),
            "n_samples": len(merged_samples),
            "n_legacy_d_min_fallback_samples": legacy_d_min_fallback_samples,
            "n_d_min_yardstick_samples": d_min_yardstick_samples,
            "last_run_new_samples": appended_samples,
            "last_run_updated_samples": updated_samples,
            "raw_count_files_this_run": len(files_by_group.get(gkey, set())),
            "existing_processed_files": len(existing_paths),
        })

    if not args.dry_run:
        write_csv(
            out_root / "split_outputs.csv",
            split_outputs,
            [
                *PARAM_COLUMNS,
                "path",
                "n_spanning_clusters", "n_largest_spanning_clusters", "n_other_spanning_clusters",
                "n_samples_without_spanning", "n_legacy_samples",
                "n_count_files",
                "n_samples",
                "n_legacy_d_min_fallback_samples",
                "n_d_min_yardstick_samples",
                "last_run_new_samples",
                "last_run_updated_samples",
                "raw_count_files_this_run",
                "existing_processed_files",
            ],
        )

    manifest = {
        "processing": "counts",
        "dry_run": args.dry_run,
        "n_raw_count_files_this_run": len(count_paths),
        "n_existing_processed_files": sum(len(items) for items in existing_outputs.values()),
        "n_parameter_sets": len(all_groups),
        "grouping": GROUP_DIR_COLUMNS,
        "state_source": "published_counts plus raw_fractions updates",
        "outputs": [
            str(out_root / "split_outputs.csv"),
        ],
        "split_outputs": split_outputs,
    }
    if not args.dry_run:
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    if not args.dry_run and counts_input_state(args, raw_root, sorted(
            set(raw_root.glob("**/counts/*_counts.topology"))
            | set(raw_root.glob("**/counts/*_counts.json")))) == input_state:
        write_json_atomic(state_path, {"inputs": input_state, "outputs": counts_output_state(out_root)})
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process topology counts into per-sample, per-spanning-cluster JSON curves and CSV summaries."
    )
    parser.add_argument("-j", "--jobs", type=positive_jobs, default=default_jobs())
    parser.add_argument("--refresh", action="store_true", help="Bypass unchanged-counts cache.")
    parser.add_argument("--sop-root", type=Path, default=Path("SOP_data"))
    parser.add_argument("--raw-dir", default="raw_fractions")
    parser.add_argument("--out-dir", default="published_counts")
    parser.add_argument("--box-epsilon-min", type=float, default=None)
    parser.add_argument("--box-epsilon-max", type=float, default=None)
    parser.add_argument("--chemical-r-min", type=float, default=None)
    parser.add_argument("--chemical-r-max", type=float, default=None)
    parser.add_argument(
        "--require-manifests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Require strict manifest and input state cache. When disabled, existing published counts are adopted directly without reprocessing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and merge counts in memory without writing published_counts outputs.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    manifest = process_counts(args)
    print(
        "[process_counts] "
        f"dry_run={manifest['dry_run']} "
        f"raw_count_files_this_run={manifest['n_raw_count_files_this_run']} "
        f"parameter_sets={manifest['n_parameter_sets']} "
        f"out={args.sop_root.resolve() / args.out_dir}"
    )


if __name__ == "__main__":
    main()
