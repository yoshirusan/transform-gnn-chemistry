"""Phase 0: locked test split.

Once, at the very start, split ~20% of chemical systems (groups = chemsys,
stratified by family) into clean_data/locked_test_ids.json. Seed 12345.
The locked set is NEVER used for training / feature selection / model
selection / tuning / early stopping. Evaluated exactly once at the end.

Family is a deterministic function of chemsys (family() in make_clean_data.py
depends only on the element set), so grouping by chemsys is automatically
family-stratified; we additionally hit a per-family 20% quota.
"""
import hashlib, json
import numpy as np, pandas as pd

SEED = 12345
FRAC = 0.20

df = pd.read_csv("clean_data/na_electrodes_clean.csv").reset_index(drop=True)

# sanity: one family per chemsys
g = df.groupby("chemsys").family.nunique()
assert (g == 1).all(), "chemsys spans multiple families!"
fam_of = df.groupby("chemsys").family.first().to_dict()
n_of = df.groupby("chemsys").size().to_dict()

rng = np.random.default_rng(SEED)
test_chemsys = []
for fam in sorted(df.family.unique(), key=lambda f: -sum(n_of[c] for c in n_of if fam_of[c] == f)):
    sys_fam = sorted([c for c in fam_of if fam_of[c] == fam])
    quota = FRAC * sum(n_of[c] for c in sys_fam)
    order = rng.permutation(sys_fam)          # deterministic per family, seed 12345
    tot, taken = 0, []
    for c in order:
        if tot >= quota:
            break
        taken.append(c); tot += n_of[c]
    test_chemsys += taken
    print(f"{fam:18s} rows {sum(n_of[c] for c in sys_fam):4d}  quota {quota:5.1f}  "
          f"-> {tot:4d} test rows from {len(taken)}/{len(sys_fam)} systems")

test_chemsys = sorted(test_chemsys)
test_idx = df.index[df.chemsys.isin(test_chemsys)].tolist()
payload = {
    "seed": SEED,
    "frac_target": FRAC,
    "n_total": len(df),
    "n_test": len(test_idx),
    "test_chemsys": test_chemsys,
    "test_indices": [int(i) for i in test_idx],
    "test_rows": df.loc[test_idx, ["battery_formula", "chemsys", "family", "average_voltage"]]
                 .round(6).to_dict(orient="records"),
}
with open("clean_data/locked_test_ids.json", "w") as f:
    json.dump(payload, f, indent=1)
sha = hashlib.sha256(open("clean_data/locked_test_ids.json", "rb").read()).hexdigest()
print(f"\nLOCKED TEST: {len(test_idx)}/{len(df)} rows ({len(test_idx)/len(df)*100:.1f}%) "
      f"over {len(test_chemsys)} chemsys")
print("test family counts:", df.loc[test_idx].family.value_counts().to_dict())
print("SHA256:", sha)
with open("cache/locked_split_sha256.txt", "w") as f:
    f.write(sha + "\n")