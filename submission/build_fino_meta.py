# Standalone FINO metadata builder (runs on the GPU pod). Reads the TCGA patient barcodes from the parquet
# shards in dataset_dir, joins the clinical-master + cBioPortal-genomics CSVs in csv_dir on the 12-char
# barcode, and writes fino_meta.json (per-factor barcode->id for discrete, barcode->z-scored value for
# continuous) beside the dataset where dataloader.py / train.py read it.
#
#   usage: python build_fino_meta.py <dataset_dir> <csv_dir>
#
# Factor selection matches the fino.yaml recipe: discrete=[("subtype", 1)], continuous=[("fga", 1)].
# The CSV->maps part reuses prepare.py's build_fino_meta logic verbatim.

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq


# Verbatim from prepare.py: turns ANY column of the patient-level TCGA tables into a guidance factor. Joins the
# clinical master and cBioPortal genomics CSVs on the 12-char barcode; the factor name IS the CSV column name;
# the encoding is chosen by which config list it appears in: discrete -> categorical column -> dense integer-id
# (prototype-contrastive target); continuous -> numeric column -> z-scored scalar (MLP-regression target).
# Patients missing a value are dropped from that factor (dataloader.py masks them out per-branch).
def build_fino_meta(barcodes, fino_cfg, csv_dir):
    import pandas as pd
    m = pd.read_csv(f"{csv_dir}/tcga_master_dataset.csv", low_memory=False).drop_duplicates("submitter_id").set_index("submitter_id")
    g = pd.read_csv(f"{csv_dir}/tcga_master_cancer_genomics.csv", low_memory=False)
    g = g.assign(_bc=g["submitter_id"].str[:12]).drop_duplicates("_bc").set_index("_bc")
    df = m.join(g[[c for c in g.columns if c not in m.columns]])  # every column of either table selectable by name
    disc, cont, n, cdim = {}, {}, {}, {}
    for f, _ in fino_cfg.get("discrete", []):
        s = df[f].reindex(barcodes).dropna().astype(str); ids = {v: i for i, v in enumerate(sorted(s.unique()))}
        disc[f] = {b: ids[v] for b, v in s.items()}; n[f] = len(ids)
    for f, _ in fino_cfg.get("continuous", []):
        z = pd.to_numeric(df[f].reindex(barcodes), errors="coerce").dropna(); z = (z - z.mean()) / z.std()
        cont[f] = {b: round(float(v), 4) for b, v in z.items()}; cdim[f] = 1
    return {"discrete": disc, "continuous": cont, "n": n, "cont_dim": cdim}


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python build_fino_meta.py <dataset_dir> <csv_dir>")
    dataset_dir = Path(sys.argv[1])
    csv_dir = sys.argv[2]
    fino_cfg = {"discrete": [("subtype", 1)], "continuous": [("fga", 1)]}
    # 12-char barcode = first 3 dash-parts of the slide stem (the part before the first "/" in each tile path).
    bcs = sorted({"-".join(p.split("/", 1)[0].split("-")[:3])
                  for s in sorted(dataset_dir.glob("shard-*.parquet"))
                  for p in pq.read_table(str(s), columns=["path"], memory_map=True)["path"].to_pylist()})
    meta = build_fino_meta(bcs, fino_cfg, csv_dir)
    out_path = dataset_dir / "fino_meta.json"
    out_path.write_text(json.dumps(meta))
    print(f"[done] fino_meta: built {len(meta['discrete']) + len(meta['continuous'])} factors "
          f"from {len(bcs)} barcodes ({csv_dir}) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
