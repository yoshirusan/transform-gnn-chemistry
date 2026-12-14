"""Local geometry and within-system residual fitting for layered sodium oxides."""
import numpy as np

from experiments.profiles import METALS, compare, hull

LENGTH = ("bond_mean", "bond_spread")
DISTORTION = ("distortion",)
BASIS = ("x", "hinge25", "hinge50", "hinge75")
DESIGNS = {"linear": ("x",), "loading": BASIS, "length": BASIS + LENGTH,
           "distortion": BASIS + DISTORTION, "geometry": BASIS + LENGTH + DISTORTION}
PENALTIES = (1e-4, 1e-3, 1e-2, 1e-1, 1.)


def describe(cell):
    """Use the six nearest periodic oxygen images for each framework metal."""
    if not cell.is_ordered:
        raise ValueError("Enumerate disordered sites before scoring")
    symbols = np.array([site.specie.symbol for site in cell])
    centers = np.flatnonzero(~np.isin(symbols, ("O", "Na")))
    if not len(centers) or (symbols == "O").sum() != 2*len(centers):
        raise ValueError("Expected a TMO2 framework")
    source, target, _, distance = cell.get_neighbor_list(3.2)
    oxygen = symbols[target] == "O"
    lengths, deviations = [], []
    for center in centers:
        six = np.sort(distance[oxygen & (source == center)])[:6]
        if len(six) != 6 or six[0] <= 0:
            raise ValueError("Expected six oxygen neighbors within 3.2 angstroms")
        lengths.append(six.mean())
        deviations.append(np.abs(six/six.mean()-1).mean())
    return dict(bond_mean=np.mean(lengths), bond_spread=np.std(lengths),
                distortion=np.mean(deviations))


def design(frame, variant):
    x = frame["x"].to_numpy(float)
    derived = {k: np.maximum(0., x-knot) for k, knot in zip(BASIS[1:], (.25, .5, .75))}
    matrix = np.column_stack([derived[k] if k in derived else frame[k] for k in DESIGNS[variant]])
    if not np.isfinite(matrix).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("Invalid design")
    return matrix


def fit(frame, model, variant, penalty):
    """Weighted standardized ridge with system-specific intercepts removed."""
    if not set(frame.system).issubset(METALS) or penalty <= 0:
        raise ValueError("Use only single-metal calibrants and positive regularization")
    blocks = []
    for _, data in frame[frame.usable].groupby("system"):
        features = design(data, variant)
        residual = (data.dft-data[model]).to_numpy()
        block = np.column_stack([features, residual])
        blocks.append((block-block.mean(axis=0))/np.sqrt(len(block)))
    if len(blocks) != frame.system.nunique() or not blocks:
        raise ValueError("Missing usable calibrants")
    centered = np.vstack(blocks)/np.sqrt(len(blocks))
    a, b = centered[:, :-1], centered[:, -1]
    scale = np.linalg.norm(a, axis=0)
    scale[scale < 1e-10] = 1
    z = a/scale
    coefficients = np.linalg.solve(z.T@z+penalty*np.eye(z.shape[1]), z.T@b)/scale
    if not np.isfinite(coefficients).all():
        raise ValueError("Invalid fitted coefficients")
    return coefficients


def predict_energy(frame, model, variant, coefficients):
    # Energy is defined up to one additive constant per framework composition.
    return frame[model].to_numpy() + design(frame, variant) @ coefficients


def reference(frame):
    valid = frame[frame.usable]
    return hull(valid.x, valid.dft)


def tune(frame, model, variant):
    if set(frame.system) != set(METALS):
        raise ValueError("Calibration requires the five single-metal systems")
    folds = []
    for metal in METALS:
        train = frame[frame.system != metal]
        val = frame[frame.system == metal]
        truth = reference(val)
        for penalty in PENALTIES:
            coef = fit(train, model, variant, penalty)
            prediction = hull(val.x, predict_energy(val, model, variant, coef))
            folds.append(dict(model=model, variant=variant, metal=metal, penalty=penalty,
                              profile_mae=compare(prediction, truth)["profile_mae"]))
    scores = {a: np.mean([f["profile_mae"] for f in folds if f["penalty"] == a]) for a in PENALTIES}
    penalty = min(scores, key=scores.get)
    return dict(features=list(DESIGNS[variant]), penalty=penalty, cv_mae=scores[penalty],
                coefficients=fit(frame, model, variant, penalty).tolist()), folds
