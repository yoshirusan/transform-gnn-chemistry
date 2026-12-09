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

# ------------------------------------------------------------- set R --------
# Rich structure features: BVS, Ewald electrostatics, Na-site environment,
# discharge-structure (real or Na-inserted) stats and charge/discharge diffs.
from pymatgen.analysis.bond_valence import BVAnalyzer, calculate_bv_sum
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

_ANION_CHARGE = {"O": -2, "F": -1, "S": -2, "Se": -2, "P": 5, "N": -3, "Cl": -1, "Br": -1}

def _formal_charges(comp):
    """Na +1, anions from table, TM from oxi-state guesses (fallback +3)."""
    g = _oxi_guess(comp.formula) or {}
    q = {}
    for el in comp.elements:
        s = el.symbol
        if s == "Na":
            q[s] = 1.0
        elif s in _ANION_CHARGE:
            q[s] = float(_ANION_CHARGE[s])
        elif s in TMSET:
            q[s] = float(g.get(s, 3.0))
        else:
            q[s] = float(g.get(s, 0.0))
    # neutralize
    tot = sum(q[el.symbol] * comp[el.symbol] for el in comp.elements)
    if abs(tot) > 1e-6:
        ntot = sum(abs(comp[el.symbol]) for el in comp.elements)
        for s in q:
            q[s] -= tot / max(ntot, 1)
    return q

def _ewald_per_atom(s, charges, alpha=0.35, gcut=4.5, rcut=10.0):
    """Ewald lattice energy per atom (eV/atom), tinfoil convention (G=0 dropped).

    Validated on rock-salt NaCl (a=5.64): -4.462 eV/atom, alpha-independent.
    Convention (mode A): erfc real space + e^{-G^2/4a^2} reciprocal
    + -(alpha/sqrt(pi)) * sum(q^2) self term.  charges: dict element -> charge (e).
    """
    from scipy.special import erfc
    from scipy.spatial import cKDTree
    N = len(s)
    q = np.array([charges.get(site.specie.symbol, 0.0) for site in s])
    pos = s.cart_coords
    lat = s.lattice
    M = lat.matrix
    rec = np.asarray(lat.reciprocal_lattice.matrix)
    # --- real space: origin atoms x all periodic images, with 1/2 ---
    ns = int(np.ceil(rcut / np.min(np.linalg.norm(M, axis=1)))) + 1
    shifts = np.array([a * M[0] + b * M[1] + c * M[2]
                       for a in range(-ns, ns + 1)
                       for b in range(-ns, ns + 1)
                       for c in range(-ns, ns + 1)])
    P = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    qP = np.tile(q, len(shifts))
    tree = cKDTree(P)
    E_real = 0.0
    for i in range(N):
        for j in tree.query_ball_point(pos[i], rcut):
            r = np.linalg.norm(pos[i] - P[j])
            if r < 1e-8:
                continue
            E_real += q[i] * qP[j] * erfc(alpha * r) / r
    E_real *= 0.5
    # --- reciprocal space (vectorized) ---
    n = int(np.ceil(gcut / np.min(np.linalg.norm(rec, axis=1)))) + 1
    h = np.arange(-n, n + 1)
    H, K, L = np.meshgrid(h, h, h, indexing="ij")
    H, K, L = H.ravel(), K.ravel(), L.ravel()
    keep = (H != 0) | (K != 0) | (L != 0)
    G = H[keep, None] * rec[0] + K[keep, None] * rec[1] + L[keep, None] * rec[2]
    G2 = np.einsum("ij,ij->i", G, G)
    m = G2 <= gcut * gcut
    G, G2 = G[m], G2[m]
    E_rec = 0.0
    if len(G2):
        S = np.abs(np.exp(1j * (G @ pos.T)) @ q) ** 2
        E_rec = (2 * np.pi / lat.volume) * np.sum(np.exp(-G2 / (4 * alpha ** 2)) * S / G2)
    # --- self term ---
    E_self = -(alpha / np.sqrt(np.pi)) * np.sum(q ** 2)
    return (E_real + E_rec + E_self) / N * 14.3996

def _bvs_stats(s, charges):
    """Bond-valence sums using oxidation states from `charges` (element->q)."""
    from pymatgen.core import Species
    out = {"tm": [], "an": [], "tm_mismatch": []}
    try:
        sd = s.copy()
        sd.add_oxidation_state_by_element(
            {el.symbol: charges[el.symbol] for el in s.composition.elements
             if el.symbol in charges})
    except Exception:
        return out
    for site in sd:
        try:
            nn = sd.get_neighbors(site, 8.0)
            bvs = calculate_bv_sum(site, nn)
        except Exception:
            continue
        sym = site.specie.symbol
        if sym in TMSET:
            out["tm"].append(bvs)
            try:
                formal = site.specie.oxi_state
            except Exception:
                formal = None
            if formal:
                out["tm_mismatch"].append(bvs / formal)
        elif sym in _ANION_CHARGE:
            out["an"].append(bvs)
    return out

def _na_env(s):
    na = [site for site in s if site.specie.symbol == "Na"]
    if len(na) == 0:
        return [np.nan] * 8
    from scipy.spatial.distance import pdist
    coords = np.array([x.coords for x in na])
    if len(na) >= 2:
        nn = pdist(coords)
    else:
        nn = np.array([])
    cns = []
    for site in na:
        nb = [x for x in s.get_neighbors(site, 3.6) if x.specie.symbol in _ANION_CHARGE]
        cns.append(len(nb))
    return [len(na), len(na) / len(s),
            float(nn.mean()) if len(nn) else np.nan, float(nn.min()) if len(nn) else np.nan,
            float(nn.std()) if len(nn) else np.nan,
            float(np.mean(cns)), float(np.max(cns)), float(np.std(cns))]

def _basic(s):
    n = len(s)
    pf = sum(4 / 3 * np.pi * float(site.specie.atomic_radius or 0) ** 3 for site in s) / s.volume
    cn, bl = _tm_coord(s)
    return [s.volume / n, s.density, n, pf,
            np.mean(cn) if cn else np.nan, np.std(cn) if cn else np.nan,
            np.mean(bl) if bl else np.nan, np.min(bl) if bl else np.nan]

_RNAMES = None
def rich_features(docs, df):
    dis = load_discharge_structures(docs)
    rows = []
    names = None
    for i, d in enumerate(docs):
        s_ch = _host(d["host_structure"])
        ch = _formal_charges(Composition(d["formula_charge"]))
        bvs = _bvs_stats(s_ch, ch)
        try:
            ew = _ewald_per_atom(s_ch, ch)
        except Exception:
            ew = np.nan
        try:
            sga = SpacegroupAnalyzer(s_ch)
            sg = sga.get_space_group_number()
            cs = sga.get_crystal_system()
        except Exception:
            sg, cs = np.nan, None
        cs_num = {"cubic": 1, "hexagonal": 2, "trigonal": 3, "tetragonal": 4,
                  "orthorhombic": 5, "monoclinic": 6, "triclinic": 7}.get(cs, 0)
        row = (_basic(s_ch)
               + [np.mean(bvs["tm"]) if bvs["tm"] else np.nan,
                  np.max(bvs["tm"]) if bvs["tm"] else np.nan,
                  np.min(bvs["tm"]) if bvs["tm"] else np.nan,
                  np.mean(bvs["an"]) if bvs["an"] else np.nan,
                  np.nanmean(bvs["tm_mismatch"]) if bvs["tm_mismatch"] else np.nan]
               + [ew, sg, cs_num])
        # discharge side (Na lives here, not in the charge-side framework)
        s_di, kind = dis[i]
        if s_di is None:
            s_di = na_insert(s_ch, d["formula_discharge"])
            kind = "inserted" if s_di is not None else None
        if s_di is not None:
            row += _basic(s_di) + _na_env(s_di) + [1.0 if kind == "real" else 0.0]
            row += [row[16 + j] - row[j] for j in range(8)]   # delta basic (dis - ch)
        else:
            row += [np.nan] * (8 + 8 + 1 + 8)
        rows.append(row)
    if names is None:
        b = ["vol_per_atom", "density", "n_sites", "packing_frac", "tm_cn_mean", "tm_cn_std",
             "tm_bond_mean", "tm_bond_min"]
        bv = ["bvs_tm_mean", "bvs_tm_max", "bvs_tm_min", "bvs_an_mean", "bvs_tm_mismatch"]
        na = [f"na_{k}" for k in ("n", "frac", "nn_mean", "nn_min", "nn_std", "cn_mean", "cn_max", "cn_std")]
        names = (b + bv + ["ewald_per_atom", "sg_num", "crystal_sys"]
                 + [f"di_{x}" for x in b] + [f"di_{x}" for x in na] + ["di_real"]
                 + [f"d_{x}" for x in b])
    return np.array(rows, float), names

# ------------------------------------------------------------- set G --------
# Pretrained CHGNet embeddings (charge-side framework).  Frozen weights; purely
# structure-derived, no voltage/energy label used as input.
def gnn_features(docs, side="charge"):
    import warnings
    warnings.filterwarnings("ignore")
    from chgnet.model import CHGNet
    dis = load_discharge_structures(docs) if side == "discharge" else None
    model = CHGNet.load()
    model.eval()
    graphs = []
    for i, d in enumerate(docs):
        if side == "discharge":
            s, kind = dis[i]
            if s is None:
                s = na_insert(_host(d["host_structure"]), d["formula_discharge"])
        else:
            s = _host(d["host_structure"])
        graphs.append(None if s is None else model.graph_converter(s))
    valid = [g for g in graphs if g is not None]
    outs = model.predict_graph(valid, task="efsm", return_atom_feas=True,
                               return_crystal_feas=True, batch_size=16) if valid else []
    it = iter(outs)
    rows = []
    for g in graphs:
        if g is None:
            rows.append([np.nan] * (64 * 4 + 10))
            continue
        o = next(it)
        cf = np.asarray(o["crystal_fea"], dtype=float).ravel()        # 64
        af = np.asarray(o["atom_fea"], dtype=float)                    # (n, 64)
        pooled = np.concatenate([af.mean(0), af.std(0), af.max(0)])    # 192
        n_at = af.shape[0]
        e = float(o["e"])
        site_e = np.asarray(o["site_energy"], dtype=float) if "site_energy" in o else np.array([e])
        m = np.asarray(o["m"], dtype=float).ravel() if "m" in o else np.array([0.0])
        scal = [e / n_at, e, site_e.mean(), site_e.std(), site_e.min(), site_e.max(),
                m.mean(), m.std(), np.abs(m).max() if len(m) else 0.0, n_at]
        rows.append(np.concatenate([cf, pooled, scal]))
    names = ([f"gnn_cf{j}" for j in range(64)]
             + [f"gnn_afmean{j}" for j in range(64)]
             + [f"gnn_afstd{j}" for j in range(64)]
             + [f"gnn_afmax{j}" for j in range(64)]
             + ["gnn_e_per_atom", "gnn_e_tot", "gnn_site_e_mean", "gnn_site_e_std",
                "gnn_site_e_min", "gnn_site_e_max", "gnn_mag_mean", "gnn_mag_std",
                "gnn_mag_absmax", "gnn_n_atoms"])
    return np.array(rows, float), names

# ------------------------------------------------------------- set V --------
# CHGNet charge->discharge energy physics.  Voltage is (minus) the free-energy
# change per transferred Na; a frozen pretrained GNN gives an independent
# estimate (NOT the DFT label).  Discharge structure real (MP) or Na-inserted.
def chgnet_energy_features(docs):
    import warnings
    warnings.filterwarnings("ignore")
    from chgnet.model import CHGNet
    dis = load_discharge_structures(docs)
    model = CHGNet.load()
    model.eval()
    rows = []
    for i, d in enumerate(docs):
        s_ch = _host(d["host_structure"])
        s_di, kind = dis[i]
        if s_di is None:
            s_di = na_insert(s_ch, d["formula_discharge"])
        if s_di is None:
            rows.append([np.nan] * 7)
            continue
        out = model.predict_graph([model.graph_converter(s_ch), model.graph_converter(s_di)],
                                  task="em", batch_size=2)
        e_ch, e_di = float(out[0]["e"]), float(out[1]["e"])
        n_ch, n_di = len(s_ch), len(s_di)
        na_ch = s_ch.composition.get("Na", 0.0)
        na_di = s_di.composition.get("Na", 0.0)
        n_na = na_di - na_ch
        dE = e_di - e_ch
        dE_per_na = dE / n_na if abs(n_na) > 1e-6 else np.nan
        m_ch = np.asarray(out[0]["m"], float).ravel() if "m" in out[0] else np.array([0.0])
        m_di = np.asarray(out[1]["m"], float).ravel() if "m" in out[1] else np.array([0.0])
        rows.append([e_ch / n_ch, e_di / n_di, dE, dE_per_na, n_na,
                     m_di.mean() - m_ch.mean(),
                     1.0 if kind == "real" else 0.0])
    names = ["chg_e_per_atom", "dis_e_per_atom", "dE_total", "dE_per_Na",
             "n_Na_transferred", "d_magmom", "dis_is_real"]
    return np.array(rows, float), names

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
    if key == "R":
        df, docs = _load()
        return cached("R_rich", lambda: rich_features(docs, df))
    if key == "G":
        _, docs = _load()
        return cached("GNN_charge", lambda: gnn_features(docs, "charge"))
    if key == "Gd":
        _, docs = _load()
        return cached("GNN_discharge", lambda: gnn_features(docs, "discharge"))
    if key == "V":
        _, docs = _load()
        return cached("V_phys", lambda: chgnet_energy_features(docs))
    raise KeyError(key)

_loaded = None
def _load():
    global _loaded
    if _loaded is None:
        df = pd.read_csv(os.path.join(ROOT, "clean_data/na_electrodes_clean.csv")).reset_index(drop=True)
        docs = json.load(open(os.path.join(ROOT, "clean_data/na_electrodes_clean.json")))
        _loaded = (df, docs)
    return _loaded