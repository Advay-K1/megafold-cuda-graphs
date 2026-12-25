"""Build real training batches from MegaFold's PDB sample dataset for profile_step.py --batch-file.

The dataset is constructed the way megafold/configs.py (TrainerConfig.create_instance) builds the trainer's train
dataset for configs/megafold_1x1.yaml: same metadata pre-filters, same PDBDataset kwargs (`kwargs` + `train_kwargs`),
same 384-token cropping (contiguous/spatial/spatial-interface), same collation. Two deliberate differences:

* `msa_dir` is set and `msa_cache_dir` is NOT. The stock train_kwargs comment msa_dir out and rely on a pre-built
  MSA feature cache that ships only inside the 150 GB full-dataset archive. PDBDataset.get_item (inputs.py ~5874)
  sets msa_dir=None whenever msa_cache_dir is given but the protein has no cache file, and MegaFold then silently
  installs a 1-row dummy MSA. We parse the real .a3m files from msa_dir (the path valid_kwargs uses) every time,
  and assert that the batch has more than one valid MSA row.
* The shipped input cache was pickled when the package was still called `omnifold`; an import alias maps
  omnifold.* to megafold.* so it unpickles.
* The data lives on /work (see --data); paths are passed explicitly instead of the repo-relative defaults.

Template features come from MegaFold's shipped input cache (val_inputs), which stores the full pre-cropping input
features including templates; rebuilding them would need template mmCIFs + kalign, which the sample set lacks.

Usage:  python profiling/real_data.py --list            # show candidate proteins
        python profiling/real_data.py --ids 7xyz-assembly1,... --out profiling/real_batches
"""

import argparse
import glob
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # megafold resolves data/ccd_data relative to the repo root

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/megafold_1x1.yaml")
ap.add_argument("--data", default="/work/hdd/bcjw/akadam2/megafold_data")
ap.add_argument("--list", action="store_true")
ap.add_argument("--ids", default="")
ap.add_argument("--out", default="profiling/real_batches")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max-seed-tries", type=int, default=20,
                help="spatial crops can return < crop_size tokens; retry crop seeds until exactly crop_size")
ap.add_argument("--scan-templates", type=int, default=0,
                help="also report template_mask statistics over N random input-cache entries")
args = ap.parse_args()

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

D = Path(args.data)
FOLDER = D / "pdb_data/val_mmcifs"
MSA_DIR = D / "pdb_data/data_caches/msa/val_msas"
TPL_DIR = D / "pdb_data/data_caches/template/val_templates"
INPUT_CACHE = D / "val_inputs"

ycfg = yaml.safe_load(open(args.config))
dcfg = ycfg["trainer"]["dataset_config"] if "trainer" in ycfg else None
if dcfg is None:  # conductor-style config: trainers -> <name> -> dataset_config
    for v in ycfg.values():
        if isinstance(v, dict):
            for vv in v.values():
                if isinstance(vv, dict) and "dataset_config" in vv:
                    dcfg = vv["dataset_config"]
assert dcfg is not None, "dataset_config not found in config"
kw = dict(dcfg["kwargs"])
train_kw = dict(dcfg["train_kwargs"])


def filtered_metadata():
    """TrainerConfig's metadata pre-filters (min/max length, max atoms after cropping, alphabetic chains)."""
    df = pl.read_csv(kw["mmcif_metadata_filepath"])
    if kw.get("min_length") is not None:
        df = df.filter(df["num_tokens"] >= kw["min_length"])
    if kw.get("max_length") is not None:
        df = df.filter(df["num_tokens"] <= kw["max_length"])
    if kw.get("max_num_atoms") is not None:
        df = df.filter((df["num_atoms"] / df["num_tokens"]) * kw["crop_size"] <= kw["max_num_atoms"])
    if kw.get("filter_for_alphabetic_chain_orderings"):
        df = df.filter(df["chain_ids"].map_elements(lambda c: c.split("-") == sorted(c.split("-")),
                                                    return_dtype=bool))
    if train_kw.get("cutoff_date") is not None:
        df = df.filter(df["release_date"] <= train_kw["cutoff_date"])
    return df


def candidates():
    df = filtered_metadata()
    have_cif = {Path(p).name.split(".")[0] for p in glob.glob(str(FOLDER / "*" / "*.cif*"))}
    have_inp = {Path(p).name.split(".")[0] for p in glob.glob(str(INPUT_CACHE / "*" / "*.npy.gz"))}
    df = df.filter(pl.col("file_id").is_in(list(have_cif & have_inp)))
    rows = []
    for r in df.iter_rows(named=True):
        fid, code = r["file_id"], r["file_id"][1:3]
        chains = r["chain_ids"].split("-")
        # protein chains need an MSA file; count chains that have one
        n_msa = sum(bool(glob.glob(str(MSA_DIR / code / f"{fid}{c}_*.a3m"))) for c in chains)
        rows.append({**r, "chains_with_msa": n_msa})
    return pl.DataFrame(rows), len(have_cif), len(have_inp)


if args.list:
    c, ncif, ninp = candidates()
    print(f"mmCIFs: {ncif}  input-cache entries: {ninp}  usable after trainer filters: {c.height}")
    big = c.filter(pl.col("num_tokens") >= kw["crop_size"])
    print(f"with >= {kw['crop_size']} tokens (crop is exactly {kw['crop_size']}): {big.height}")
    print(big.group_by("chemtypes").len().sort("len", descending=True).head(10))
    with pl.Config(tbl_rows=40, tbl_width_chars=200, fmt_str_lengths=40):
        print(big.select("file_id", "num_tokens", "num_atoms", "num_chains", "chain_ids", "chemtypes",
                         "chains_with_msa", "resolution").sort("file_id").head(40))
    sys.exit(0)

import importlib  # noqa: E402
import importlib.abc  # noqa: E402
import importlib.util  # noqa: E402


class _OmnifoldAlias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """The val_inputs cache pickles reference `omnifold.*` (MegaFold's former package name)."""

    def find_spec(self, name, path, target=None):
        if name == "omnifold" or name.startswith("omnifold."):
            return importlib.util.spec_from_loader(name, self)

    def create_module(self, spec):
        return importlib.import_module("megafold" + spec.name[len("omnifold"):])

    def exec_module(self, module):
        pass


sys.meta_path.insert(0, _OmnifoldAlias())

from megafold.inputs import PDBDataset, collate_inputs_to_batched_atom_input  # noqa: E402

ids = [x for x in args.ids.split(",") if x]
meta = filtered_metadata()
ds_kwargs = {**kw, **train_kw}
ds_kwargs.update(
    msa_dir=str(MSA_DIR),
    templates_dir=str(TPL_DIR),
    msa_cache_dir=None,  # see module doc: a cache dir without a cache file silently disables msa_dir
    input_cache_dir=str(INPUT_CACHE),
)
ds = PDBDataset(str(FOLDER), sampler=None, sample_only_pdb_ids=set(ids), filter_out_pdb_ids=None, **ds_kwargs)
print(f"PDBDataset: {len(ds)} files", flush=True)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
if args.scan_templates:
    import gzip
    files = sorted(glob.glob(str(INPUT_CACHE / "*" / "*.npy.gz")))
    rng = random.Random(0)
    n_any = n_tot = 0
    for fp in rng.sample(files, min(args.scan_templates, len(files))):
        with gzip.GzipFile(fp, "r") as f:
            feats = np.load(f, allow_pickle=True).item()
        tm = feats.get("template_mask")
        n_tot += 1
        n_any += int(tm is not None and bool(np.asarray(tm).any()))
    print(json.dumps({"template_scan": {"entries": n_tot, "with_any_valid_template": n_any}}), flush=True)

for fid in ids:
    for crop_seed in range(args.seed, args.seed + args.max_seed_tries):
        random.seed(crop_seed)
        np.random.seed(crop_seed)
        torch.manual_seed(crop_seed)
        item = ds.get_item(fid)  # deterministic id; no random-retry fallback to another protein
        assert item is not None, f"{fid}: PDBDataset returned None"
        b = collate_inputs_to_batched_atom_input([item], atoms_per_window=27).dict()
        n_tok = int(b["is_molecule_types"].shape[1])
        print(f"{fid}: crop seed {crop_seed} -> {n_tok} tokens", flush=True)
        if n_tok == kw["crop_size"]:
            break
    row = meta.filter(pl.col("file_id") == fid).row(0, named=True)
    mt = b["is_molecule_types"][0]  # [n, 5]: protein, rna, dna, ligand, metal ion
    msa_mask = b.get("msa_mask")
    tmask = b.get("template_mask")
    tpl = b.get("templates")
    info = dict(
        file_id=fid,
        filepath=str(b.get("filepath")),
        full_num_tokens=row["num_tokens"],
        full_num_atoms=row["num_atoms"],
        num_chains=row["num_chains"],
        chain_ids=row["chain_ids"],
        resolution=row["resolution"],
        release_date=row["release_date"],
        crop_tokens=int(mt.shape[0]),
        crop_atoms=int(b["molecule_atom_lens"].sum()),
        tokens_by_type=dict(zip(["protein", "rna", "dna", "ligand", "metal_ion"],
                                [int(x) for x in mt.sum(0).tolist()])),
        crop_chains=int(len(set(b["additional_molecule_feats"][0, :, 2].tolist()))),
        msa_rows=int(b["msa"].shape[1]) if b.get("msa") is not None else 0,
        msa_rows_valid=int(msa_mask.sum()) if msa_mask is not None else 0,
        templates=int(tpl.shape[1]) if tpl is not None else 0,
        templates_valid=int(tmask.sum()) if tmask is not None else 0,
        templates_nonzero=(int((tpl[0].flatten(1).abs().sum(-1) > 0).sum()) if tpl is not None else 0),
        resolved_atoms=int(b["resolved_labels"].sum()) if b.get("resolved_labels") is not None else None,
        crop_seed=crop_seed,
    )
    assert info["crop_tokens"] == kw["crop_size"], f"{fid}: crop has {info['crop_tokens']} tokens"
    assert info["msa_rows_valid"] > 1, f"{fid}: dummy MSA ({info['msa_rows_valid']} valid rows)"
    torch.save({"batch": b, "info": info}, out / f"{fid}.pt")
    print(json.dumps(info), flush=True)
