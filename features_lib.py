"""Feature builders, each cached to cache/features/{key}.npz.

All features are computed from structure / composition / formula only:
no stability, energies, capacities, or voltage-derived quantities.
Charged structure = host_structure (framework, charge side).
Discharged structure = looked up by id_discharge in na_materials_clean.json
when available; otherwise built by Na insertion into the largest voids.
"""
import json, os, re
import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element, Structure
from pymatgen.core.periodic_table import Element as PTableElement

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "cache/features")
TMSET = {"Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Mo","Nb","W","Zr","Ru","Rh","Ir","Re"}
ANIONS = {"O","S","Se","F","Cl","Br","N","P"}
PROPS = ["X", "atomic_radius", "Z", "row", "group", "atomic_mass"]

def _cache_path(key):
    return os.path.join(CACHE, f"{key}.npz")

def cached(key, builder):
    os.makedirs(CACHE, exist_ok=True)
    p = _cache_path(key)
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        return z["X"], [str(s) for s in z["names"]]
    X, names = builder()
    np.savez_compressed(p, X=np.asarray(X), names=np.array(names, dtype=object))
    return X, names

# ------------------------------------------------------------- set A --------
def comp_features(df):
    """Composition features of the framework (same as baseline_clean.py)."""
    elems = sorted({el.symbol for f in df.framework for el in Composition(f).elements})
    def featurize(formula):
        fr = Composition(formula).fractional_composition
        frac = [fr[Element(e)] if Element(e) in fr else 0.0 for e in elems]
        stats = []
        for p in PROPS:
            vals = np.array([float(getattr(el, p) or 0) for el in fr.elements])
            w = np.array([fr[el] for el in fr.elements])
            stats += [float((w * vals).sum()), float(vals.max() - vals.min())]
        return frac + stats + [len(fr.elements)]
    X = np.array([featurize(f) for f in df.framework])
    names = [f"frac_{e}" for e in elems] + [f"{p}_{k}" for p in PROPS for k in ("mean", "range")] + ["n_elements"]
    return X, names

# ------------------------------------------------------------- set B --------
_oxi_cache = {}
def _oxi_guess(formula):
    if formula not in _oxi_cache:
        try:
            g = Composition(formula).oxi_state_guesses(max_sites=-1)
            _oxi_cache[formula] = dict(g[0]) if g else None
        except Exception:
            _oxi_cache[formula] = None
    return _oxi_cache[formula]

def oxi_features(docs):
    """Oxidation-state features of charge & discharge formulas."""
    def tm_stats(formula):
        g = _oxi_guess(formula)
        if g is None:
            return [np.nan] * 4
        comp = Composition(formula)
        tms = [el for el in comp.elements if el.symbol in TMSET and el.symbol in g]
        if not tms:
            return [np.nan] * 4
        w = np.array([comp[el] for el in tms], float)
        ox = np.array([g[el.symbol] for el in tms], float)
        d = np.array([float(el.group) - o for el, o in zip(tms, ox)])
        return [float((w * ox).sum() / w.sum()), ox.max(), ox.min(), float((w * d).sum() / w.sum())]
    rows = []
    for d in docs:
        c, s = tm_stats(d["formula_charge"]), tm_stats(d["formula_discharge"])
        rows.append(c + s + [s[0] - c[0], s[3] - c[3]])
    names = [f"{sd}_{n}" for sd in ("chg", "dis") for n in ("tm_ox_mean", "tm_ox_max", "tm_ox_min", "tm_d_mean")] \
            + ["d_tm_ox_mean", "d_tm_d_mean"]
    return np.array(rows, float), names

# ------------------------------------------------------------- set C --------
def _host(sdict):
    return Structure.from_dict(sdict)

def _tm_coord(s):
    cn, bl = [], []
    for site in s:
        if site.specie.symbol in TMSET:
            nb = [x for x in s.get_neighbors(site, 3.2) if x.specie.symbol in ANIONS]
            if nb:
                dmin = min(x.nn_distance for x in nb)
                shell = [x.nn_distance for x in nb if x.nn_distance <= dmin * 1.25]
                cn.append(len(shell)); bl.append(np.mean(shell))
    return cn, bl

def struct_features(docs):
    """Basic structure features from the charge-side host structure."""
    def feats(sd):
        try:
            s = _host(sd)
            n = len(s)
            pf = sum(4 / 3 * np.pi * float(site.specie.atomic_radius or 0) ** 3 for site in s) / s.volume
            cn, bl = _tm_coord(s)
            return [s.volume / n, s.density, n, pf,
                    np.mean(cn) if cn else np.nan, np.std(cn) if cn else np.nan,
                    np.mean(bl) if bl else np.nan, np.min(bl) if bl else np.nan]
        except Exception:
            return [np.nan] * 8
    names = ["vol_per_atom", "density", "n_sites", "packing_frac",
             "tm_cn_mean", "tm_cn_std", "tm_bond_mean", "tm_bond_min"]
    return np.array([feats(d["host_structure"]) for d in docs], float), names

# --------------------------------------------------- discharged structure ---
def load_discharge_structures(docs):
    """map index -> Structure (real if found in na_materials_clean, else Na-inserted)."""
    mats = json.load(open(os.path.join(ROOT, "clean_data/na_materials_clean.json")))
    by_id = {m["material_id"]: m for m in mats}
    out = {}
    for i, d in enumerate(docs):
        s = None
        m = by_id.get(d["id_discharge"])
        if m is not None and m.get("structure") is not None:
            s = Structure.from_dict(m["structure"])
        out[i] = (s, "real" if s is not None else None)
    return out

def na_insert(s_host, formula_discharge, n_insert=None):
    """Build an approximate discharged structure: insert Na into the largest
    voids of the host framework.  Returns Structure or None."""
    host = Composition(s_host.composition.reduced_formula)
    dis = Composition(formula_discharge)
    n_na = dis.get("Na", 0) - host.get("Na", 0)
    if n_na is None or n_na <= 0:
        return None
    if n_insert is None:
        n_insert = int(round(n_na * len(s_host)))
    try:
        from pymatgen.analysis.chemenv.utils.coordination_geometries_utils import get_subj_lattice
        from pymatgen.core.lattice import Lattice
        import scipy.spatial as sps
        from pymatgen.analysis.chemenv.chemenv_analysis import CoordinationEnvironments  # noqa
    except Exception:
        pass
    try:
        s2 = s_host.copy()
        # candidate interstitial sites: Voronoi-like via random + grid refinement
        rng = np.random.default_rng(0)
        pts = []
        for site in s2:
            for _ in range(3):
                pts.append(site.frac_coords + rng.normal(0, 0.15, 3))
        pts = np.array(pts) % 1.0
        cart = s2.lattice.get_cartesian_coords(pts)
        from scipy.spatial import cKDTree
        tree = cKDTree(s2.cart_coords)
        dists, _ = tree.query(cart, k=1)
        order = np.argsort(-dists)
        added = 0
        for j in order:
            if added >= n_insert:
                break
            d, _ = tree.query(cart[j])
            if d < 1.6:                      # too close to a host atom
                continue
            frac = pts[j]
            try:
                s2.append("Na", frac, coords_are_cartesian=False)
                added += 1
            except Exception:
                continue
        if added < n_insert:
            return None
        return s2
    except Exception:
        return None

# ------------------------------------------------------------- loaders ------
def get_features(key):
    df, docs = None, None
    if key == "A":
        df, _ = _load()
        return cached("A_comp", lambda: comp_features(df))
    if key == "B":
        _, docs = _load()
        return cached("B_oxi", lambda: oxi_features(docs))
    if key == "C":
        _, docs = _load()
        return cached("C_struct", lambda: struct_features(docs))
    raise KeyError(key)

_loaded = None
def _load():
    global _loaded
    if _loaded is None:
        df = pd.read_csv(os.path.join(ROOT, "clean_data/na_electrodes_clean.csv")).reset_index(drop=True)
        docs = json.load(open(os.path.join(ROOT, "clean_data/na_electrodes_clean.json")))
        _loaded = (df, docs)
    return _loaded