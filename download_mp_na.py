import os, json
from mp_api.client import MPRester
from monty.json import MontyEncoder

os.makedirs("mp_data_na", exist_ok=True)
TM = ["Ti","V","Cr","Mn","Fe","Co","Ni","Cu"]

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    print("Downloading Na-containing materials (all anions)...")
    na_mats = mpr.materials.summary.search(
        elements=["Na"],
        exclude_elements=["Li"],
        fields=["material_id", "formula_pretty", "chemsys", "structure",
                "formation_energy_per_atom", "energy_above_hull",
                "band_gap", "volume", "density", "symmetry",
                "composition", "nelements"],
    )
    na_mats = [m for m in na_mats
               if any(str(e) in TM for e in m.composition.elements)]
    with open("mp_data_na/na_materials.json", "w") as f:
        json.dump(na_mats, f, cls=MontyEncoder)
    print(f"Saved {len(na_mats)} Na-TM materials")

    print("Downloading Na insertion electrodes...")
    electrodes = mpr.insertion_electrodes.search(
        working_ion="Na",
        fields=["battery_id", "framework_formula", "average_voltage",
                "capacity_grav", "capacity_vol", "energy_grav",
                "max_delta_volume", "stability_charge",
                "stability_discharge", "num_steps"],
    )
    with open("mp_data_na/na_electrodes.json", "w") as f:
        json.dump(electrodes, f, cls=MontyEncoder)
    print(f"Saved {len(electrodes)} Na electrodes")
