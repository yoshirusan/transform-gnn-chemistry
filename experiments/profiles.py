"""One-dimensional ground-state envelopes and composition-integrated errors."""
from dataclasses import dataclass
import numpy as np

METALS = ("Co", "Fe", "Mn", "Ni", "Ti")
KNOTS = np.linspace(0, 1, 5)


@dataclass
class Profile:
    x: np.ndarray
    energy: np.ndarray  # relative to x=0 after subtracting x times Na reference

    def __post_init__(self):
        self.x = np.asarray(self.x, float)
        self.energy = np.asarray(self.energy, float)
        if (self.x.shape != self.energy.shape or self.x.ndim != 1 or len(self.x) < 2
                or not np.isfinite([self.x, self.energy]).all()
                or self.x[0] != 0 or self.x[-1] != 1 or np.any(np.diff(self.x) <= 0)):
            raise ValueError("Expected a finite, ordered profile covering x=0 to x=1")

    @property
    def voltage(self):
        return -np.diff(self.energy) / np.diff(self.x)

    def at(self, x):
        return np.interp(x, self.x, self.energy)

    def shift_voltage(self, offset):
        return Profile(self.x, self.energy - offset * self.x)

    def segments(self, grid):
        # grid contains all break points, including the measurement window edges
        mid = (grid[1:] + grid[:-1]) / 2
        return self.voltage[np.searchsorted(self.x, mid) - 1]


def hull(x, energy):
    """Choose the minimum at each x, then retain vertices of the lower convex hull."""
    x, energy = np.asarray(x, float), np.asarray(energy, float)
    if x.ndim != 1 or x.shape != energy.shape or not np.isfinite([x, energy]).all():
        raise ValueError("Invalid candidate energies")
    ordered = np.lexsort((energy, x))
    vertices = []
    for i in ordered:
        if vertices and x[i] == x[vertices[-1]]:
            continue
        while len(vertices) >= 2:
            a, b = vertices[-2:]
            left = (energy[b]-energy[a]) * (x[i]-x[b])
            right = (energy[i]-energy[b]) * (x[b]-x[a])
            if left < right - 1e-12:
                break
            vertices.pop()
        vertices.append(i)
    if not vertices:
        raise ValueError("No candidates")
    return Profile(x[vertices], energy[vertices] - energy[vertices[0]])


def calibrate(model_profiles, dft_singles):
    """Return the mean relative-energy error at fixed knots, using only single metals."""
    if set(dft_singles) != set(METALS) or set(model_profiles) != set(METALS):
        raise ValueError("Supply exactly the five single-metal profiles")
    return np.mean([dft_singles[m].at(KNOTS) - model_profiles[m].at(KNOTS) for m in METALS], axis=0)


def corrected_hull(x, energies, correction):
    return hull(x, np.asarray(energies, float) + np.interp(x, KNOTS, correction))


def paired_delta(delta, seed):
    """Resample paired per-system differences, retaining all steps within a system."""
    delta = np.asarray(delta, float)
    if delta.ndim != 1 or not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Expected one finite difference per matched system")
    rng = np.random.default_rng(seed)
    samples = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
    return dict(profile_delta=delta.mean(), improved=int((delta < -1e-10).sum()),
                paired_interval=np.quantile(samples, [.025, .975]).tolist())


def average_profiles(a, b):
    grid = np.union1d(a.x, b.x)
    return Profile(grid, (a.at(grid)+b.at(grid))/2)


def compare(pred, target, lo=0., hi=1.):
    """Exact absolute-error integral between step functions, independent of sampling density."""
    if not 0 <= lo < hi <= 1:
        raise ValueError("Invalid sodium window")
    grid = np.union1d(pred.x, target.x)
    grid = np.r_[lo, grid[(grid > lo) & (grid < hi)], hi]
    diff = pred.segments(grid) - target.segments(grid)
    weights = np.diff(grid)/(hi-lo)
    mean = np.dot(weights, diff)
    return dict(profile_mae=np.dot(weights, abs(diff)), mean_error=mean, mean_voltage_ae=abs(mean))


def compare_measurement(pred, x, volts):
    """Integrate the absolute difference from a linear interpolant on common support."""
    x, volts = np.asarray(x), np.asarray(volts)
    if (len(x) < 2 or x.shape != volts.shape or not np.isfinite([x, volts]).all()
            or not np.all(np.diff(x) > 0)):
        raise ValueError("Supply finite, ordered and unique experimental x values")
    lo, hi = max(0., x[0]), min(1., x[-1])
    if hi <= lo:
        raise ValueError("No measured interval")
    grid = np.union1d(pred.x, x)
    grid = grid[(grid >= lo) & (grid <= hi)]
    values = np.interp(grid, x, volts)
    dx = np.diff(grid)
    p = pred.segments(grid)
    a, b = p - values[:-1], p - values[1:]
    area = (np.abs(a) + np.abs(b)) / 2
    # A line crossing zero forms two triangles, not one trapezoid.
    cross = a*b < 0
    area[cross] = (a[cross]**2 + b[cross]**2) / (2*np.abs(b[cross]-a[cross]))
    mean = np.dot(dx, p)/(hi-lo)
    measured = np.dot(dx, (values[1:]+values[:-1])/2)/(hi-lo)
    return dict(x_min=lo, x_max=hi, predicted_mean=mean, observed_mean=measured,
                profile_mae=np.dot(dx, area)/(hi-lo), mean_error=mean-measured,
                mean_voltage_ae=abs(mean-measured))
