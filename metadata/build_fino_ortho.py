#!/usr/bin/env python3
"""Build a compact metadata/fino_meta.json for the FINO+orthogonal run.

Uses only the standard library + csv; no pandas dependency for local metadata build.
Selects a small set of M+ and M- factors so the committed JSON stays small
(< 2 MB) and submission packaging stays well under Labless limits.
"""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


FACTORS = {
    "discrete_plus": ["subtype"],          # M+ : molecular subtype
    "continuous_plus": ["fga"],            # M+ : fraction genome altered
    "discrete_minus": ["cancer", "tss", "gender", "year"],  # M- : cancer/site/batch proxies
    "continuous_minus": ["age_at_index"],  # M- : age confounder
}


def load_csv(path, key_col):
    rows = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            k = r.get(key_col, "").strip()
            if k:
                rows[k] = r
    return rows


def clean(s):
    s = str(s).strip()
    return s if s.lower() not in ("", "nan", "none") else None


def add_discrete(meta, name, values):
    # values: dict barcode -> raw string
    ids = {}
    clean_values = {}
    for b, v in values.items():
        cv = clean(v)
        if cv is None:
            continue
        clean_values[b] = cv
        if cv not in ids:
            ids[cv] = len(ids)
    meta["discrete"][name] = {b: ids[v] for b, v in clean_values.items()}
    meta["n"][name] = len(ids)


def add_continuous(meta, name, values):
    nums = {b: float(v) for b, v in values.items() if v is not None and v == v}
    if not nums:
        return
    arr = list(nums.values())
    mean = sum(arr) / len(arr)
    std = math.sqrt(sum((x - mean) ** 2 for x in arr) / len(arr)) + 1e-8
    meta["continuous"][name] = {b: round((v - mean) / std, 4) for b, v in nums.items()}
    meta["cont_dim"][name] = 1


def main(csv_dir, out_path):
    csv_dir = Path(csv_dir)
    out_path = Path(out_path)
    clinical = load_csv(csv_dir / "tcga_master_dataset.csv", "submitter_id")
    genomics = load_csv(csv_dir / "tcga_master_cancer_genomics.csv", "submitter_id")
    # merge genomics into clinical by submitter_id
    for k, v in genomics.items():
        if k not in clinical:
            clinical[k] = v
        else:
            clinical[k].update(v)

    barcodes = sorted(clinical.keys())
    meta = {"discrete": {}, "continuous": {}, "n": {}, "cont_dim": {}}

    # subtype M+
    subtype_vals = {}
    for b in barcodes:
        r = clinical[b]
        proj = clean(r.get("project_id", ""))
        sub = clean(r.get("cbio_subtype", ""))
        if proj and sub and sub != proj.replace("TCGA-", ""):
            subtype_vals[b] = sub
    add_discrete(meta, "subtype", subtype_vals)

    # fga M+
    fga_vals = {b: clinical[b].get("cbio_fraction_genome_altered") for b in barcodes if clinical[b].get("cbio_fraction_genome_altered", "").strip()}
    add_continuous(meta, "fga", fga_vals)

    # M- : cancer type
    cancer_vals = {b: clinical[b].get("project_id") for b in barcodes if clinical[b].get("project_id", "").strip()}
    add_discrete(meta, "cancer", cancer_vals)

    # M- : tss
    tss_vals = {b: b.split("-")[1] for b in barcodes if len(b.split("-")) >= 2}
    add_discrete(meta, "tss", tss_vals)

    # M- : gender
    gender_vals = {b: clinical[b].get("gender") for b in barcodes if clinical[b].get("gender", "").strip()}
    add_discrete(meta, "gender", gender_vals)

    # M- : year (quintile of year_of_diagnosis)
    year_raw = {b: clinical[b].get("year_of_diagnosis") for b in barcodes if clinical[b].get("year_of_diagnosis", "").strip()}
    year_nums = sorted([float(v) for v in year_raw.values() if v == v])
    if year_nums:
        qs = [year_nums[int(len(year_nums) * q / 5)] for q in range(1, 5)]
        def qbin(v):
            v = float(v)
            for i, q in enumerate(qs):
                if v <= q:
                    return str(i)
            return str(len(qs))
        year_vals = {b: qbin(v) for b, v in year_raw.items()}
        add_discrete(meta, "year", year_vals)

    # M- : age
    age_vals = {b: clinical[b].get("age_at_index") for b in barcodes if clinical[b].get("age_at_index", "").strip()}
    add_continuous(meta, "age_at_index", age_vals)

    out_path.write_text(json.dumps(meta, separators=(",", ":")))
    nbytes = out_path.stat().st_size
    print(f"wrote {out_path}: {len(meta['discrete'])} discrete, {len(meta['continuous'])} continuous, {nbytes} bytes")


if __name__ == "__main__":
    csv_dir = sys.argv[1] if len(sys.argv) > 1 else "metadata"
    out_path = sys.argv[2] if len(sys.argv) > 2 else "metadata/fino_meta.json"
    main(csv_dir, out_path)
