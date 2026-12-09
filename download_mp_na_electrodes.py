import os, json
from mp_api.client import MPRester
from monty.json import MontyEncoder

os.makedirs("mp_data_na", exist_ok=True)

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    electrodes = mpr.materials.insertion_electrodes.search(
        working_ion="Na",
        fields=["battery_formula", "framework_formula", "working_ion",
                "material_ids", "id_charge", "id_discharge",
                "formula_charge", "formula_discharge",
                "average_voltage", "capacity_grav", "capacity_vol",
                "energy_grav", "energy_vol", "max_delta_volume",
                "max_voltage_step", "stability_charge",
                "stability_discharge", "num_steps", "host_structure"],
    )
    with open("mp_data_na/na_electrodes.json", "w") as f:
        json.dump(electrodes, f, cls=MontyEncoder)
    print(f"Saved {len(electrodes)} Na electrodes")
