import json, re, os
import pandas as pd

RAW = "mp_data_na"
OUT = "clean_data"
os.makedirs(OUT, exist_ok=True)

# ---- thresholds: decide these BEFORE looking at test results, and report them ----
V_MIN, V_MAX = 1.0, 5.0          # volts
CAP_MIN, CAP_MAX = 10, 400       # mAh/g
DVOL_MAX = 0.6                   # max fractional volume change
EHULL_MAX = 0.1                  # eV/atom, stability of charged and discharged states
ANIONS = {"O", "S", "Se", "F", "Cl", "Br", "N", "P"}
TM = {"Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Mo","Nb","W","Zr","Ru","Rh","Ir","Re"}

def elements(formula):
    return set(re.findall(r"[A-Z][a-z]?", formula))

def family(els):
    if "P" in els and "O" in els: return "phosphate"
    if "S" in els and "O" in els: return "sulfate"
    if "F" in els and "O" not in els: return "fluoride"
    if "O" in els: return "oxide"
    if "S" in els or "Se" in els: return "sulfide/selenide"
    return "other"

# ---------------- electrodes ----------------
with open(f"{RAW}/na_electrodes.json") as f:
    electrodes = json.load(f)

report = [f"Electrodes raw: {len(electrodes)}"]
kept, rows = [], []
removed = {"no anion or no transition metal": 0, "voltage": 0, "capacity": 0,
           "volume change": 0, "stability": 0, "missing/invalid": 0}

for d in electrodes:
    try:
        els = elements(d["framework_formula"])
        v, cap, dv = d["average_voltage"], d["capacity_grav"], d["max_delta_volume"]
        sc, sd = d["stability_charge"] or 0, d["stability_discharge"] or 0
        if v is None or cap is None or dv is None or d.get("host_structure") is None:
            removed["missing/invalid"] += 1; continue
    except Exception:
        removed["missing/invalid"] += 1; continue
    if not (els & ANIONS and els & TM):
        removed["no anion or no transition metal"] += 1; continue
    if not (V_MIN <= v <= V_MAX):
        removed["voltage"] += 1; continue
    if not (CAP_MIN <= cap <= CAP_MAX):
        removed["capacity"] += 1; continue
    if dv > DVOL_MAX:
        removed["volume change"] += 1; continue
    if sc > EHULL_MAX or sd > EHULL_MAX:
        removed["stability"] += 1; continue
    kept.append(d)
    rows.append(dict(
        battery_formula=d["battery_formula"],
        framework=d["framework_formula"],
        chemsys="-".join(sorted(els | {"Na"})),   # use this to group your splits
        family=family(els),
        average_voltage=v, capacity_grav=cap, capacity_vol=d["capacity_vol"],
        energy_grav=d["energy_grav"], max_delta_volume=dv,
        stability_charge=sc, stability_discharge=sd,
        num_steps=d["num_steps"], id_charge=d["id_charge"], id_discharge=d["id_discharge"],
    ))

# drop exact duplicate battery entries (same battery_formula and voltage)
df = pd.DataFrame(rows)
before = len(df)
df = df.drop_duplicates(subset=["battery_formula", "average_voltage"]).reset_index(drop=True)
keep_keys = set(zip(df.battery_formula, df.average_voltage))
kept = [d for d in kept if (d["battery_formula"], d["average_voltage"]) in keep_keys]

json.dump(kept, open(f"{OUT}/na_electrodes_clean.json", "w"))
df.to_csv(f"{OUT}/na_electrodes_clean.csv", index=False)

report.append(f"Removed by rule: {removed}")
report.append(f"Exact duplicates removed: {before - len(df)}")
report.append(f"Electrodes kept: {len(df)}  | unique frameworks: {df.framework.nunique()} | unique chemical systems: {df.chemsys.nunique()}")
report.append("Family counts:\n" + df.family.value_counts().to_string())
report.append("Kept stats:\n" + df[["average_voltage","capacity_grav","max_delta_volume"]].describe().round(2).to_string())

# ---------------- materials (structures for pretraining) ----------------
with open(f"{RAW}/na_materials.json") as f:
    mats = json.load(f)

mkept, mrows = [], []
for d in mats:
    if d.get("structure") is None or d.get("energy_above_hull") is None:
        continue
    if d["energy_above_hull"] > EHULL_MAX:
        continue
    if d["formation_energy_per_atom"] is None:
        continue
    els = elements(d["formula_pretty"])
    if not (els & ANIONS):
        continue
    mkept.append(d)
    mrows.append(dict(material_id=d["material_id"], formula=d["formula_pretty"],
                      chemsys=d["chemsys"], family=family(els),
                      formation_energy_per_atom=d["formation_energy_per_atom"],
                      energy_above_hull=d["energy_above_hull"],
                      band_gap=d["band_gap"], volume=d["volume"], density=d["density"]))

mdf = pd.DataFrame(mrows)
json.dump(mkept, open(f"{OUT}/na_materials_clean.json", "w"))
mdf.to_csv(f"{OUT}/na_materials_clean.csv", index=False)

report.append(f"\nMaterials raw: {len(mats)} -> kept: {len(mdf)} (stable up to {EHULL_MAX} eV/atom, has an anion)")
report.append(f"Materials unique chemical systems: {mdf.chemsys.nunique()}")

report.append(f"\nThresholds used: voltage {V_MIN}-{V_MAX} V, capacity {CAP_MIN}-{CAP_MAX} mAh/g, "
              f"volume change <= {DVOL_MAX}, energy above hull <= {EHULL_MAX} eV/atom")
text = "\n".join(report)
open(f"{OUT}/cleaning_report.txt", "w").write(text)
print(text)
print(f"\nFiles written to ./{OUT}/")
