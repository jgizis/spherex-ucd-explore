"""Shared helpers for the SPIFF / SPHEREx ultracool dwarf notebooks.

Spectral-type parsing and the preprocessing used to build the PCA
in spiff_known_pca.ipynb, so other notebooks can reproduce it exactly.
"""
import re

import numpy as np
import pandas as pd

# Numeric spectral-type scale: M0 = 0, L0 = 10, T0 = 20, Y0 = 30
SPT_OFFSET = {'M': 0.0, 'L': 10.0, 'T': 20.0, 'Y': 30.0}

_SPT_RE = re.compile(r'^(?P<prefix>esd|dsd|usd|sd|d/sd|d-sd)?_?'
                     r'(?P<cls>[MLTY])(?P<sub>\d+(?:\.\d+)?)?'
                     r'(?P<rest>.*)$')
_RANGE_RE = re.compile(r'^([MLTY]\d*(?:\.\d+)?)-([MLTY]\d*(?:\.\d+)?)$')


def spt_string(colname):
    """Return the raw spectral-type label from a SPIFF filename/column name."""
    m = re.search(r'_spt_(.*?)_spherex', colname)
    return m.group(1) if m else ''


def parse_spt(label):
    """Parse a SPIFF spectral-type label.

    Returns a dict with
      num      : numeric type (M0=0, L0=10, T0=20, Y0=30), NaN if unknown
      cls      : 'M', 'L', 'T', 'Y' or '' if unknown
      peculiar : True if the label carries pec/red/blue/sd/gravity flags
      is_range : True for range labels such as 'L3-L6' (num = midpoint)
      flag     : 'normal', 'young', 'subdwarf', 'composite', 'red',
                 'blue', 'pec' ('' if unknown)
    A broad range spanning more than one class (e.g. the photometric
    placeholder 'L0-Y2') is treated as unknown.
    """
    out = dict(num=np.nan, cls='', peculiar=False, is_range=False, flag='')
    label = label.strip('_')
    if not label or label.startswith('unknown'):
        return out

    rng = _RANGE_RE.match(label)
    if rng:
        a, b = parse_spt(rng.group(1)), parse_spt(rng.group(2))
        out['is_range'] = True
        if a['cls'] == b['cls'] and np.isfinite(a['num']) and np.isfinite(b['num']):
            out['num'] = 0.5 * (a['num'] + b['num'])
            out['cls'] = a['cls']
        return out

    m = _SPT_RE.match(label)
    if not m:
        return out
    cls = m.group('cls')
    sub = float(m.group('sub')) if m.group('sub') else np.nan
    out['cls'] = cls
    out['num'] = SPT_OFFSET[cls] + sub
    rest = m.group('rest').strip('_')
    out['peculiar'] = bool(m.group('prefix')) or rest not in NORMAL_SUFFIXES
    out['flag'] = _flag(m.group('prefix'), rest)
    return out


# Suffixes that do not make a type peculiar: dwarf class, emission,
# field gravity, and a stray 's'
NORMAL_SUFFIXES = {'', 'V', 'e', 'Ve', 'FLD-G', 's'}


def _flag(prefix, rest):
    """Single category for colouring: normal, young, subdwarf, composite,
    red, blue or pec (in that order of precedence)."""
    if prefix:
        return 'subdwarf'
    r = rest.lower()
    if 'vl-g' in r or 'int-g' in r or 'low-gravity' in r:
        return 'young'
    if 'sd' in r:
        return 'subdwarf'
    if re.match(r'^[mlty]\d', r) or 'composite' in r:   # e.g. L4T4
        return 'composite'
    if 'red' in r:
        return 'red'
    if 'blue' in r:
        return 'blue'
    if rest in NORMAL_SUFFIXES:
        return 'normal'
    return 'pec'


def spt_table(columns):
    """Build a per-spectrum table (index = column name) of parsed metadata."""
    rows = []
    for c in columns:
        lab = spt_string(c)
        p = parse_spt(lab)
        oid = re.search(r'moca_oid_(\d+)', c)
        rows.append(dict(
            column=c,
            name=c.split('/')[-1].split('_moca_oid')[0],
            oid=oid.group(1) if oid else '',
            spt_label=lab,
            sample='spectroscopic' if '/known_bds/' in c else 'photometric',
            **p,
        ))
    return pd.DataFrame(rows).set_index('column')


def preprocess_for_pca(df, threshold=3.0):
    """Reproduce the cleaning in spiff_known_pca.ipynb.

    df: wavelength x spectrum DataFrame (as in spiff_all.pkl).
    Returns the (n_spectra, n_wavelengths) DataFrame fed to the PCA:
    points > threshold*sigma from each spectrum's mean masked and
    interpolated, each spectrum divided by its mean, remaining NaNs
    interpolated along wavelength and then set to 0.
    """
    means = df.mean(axis=0)
    stds = df.std(axis=0)
    cleaned = df.mask((df - means).abs() > threshold * stds)
    cleaned = cleaned.interpolate(axis=0).ffill().bfill()
    normalized = cleaned / cleaned.mean(axis=0)
    X = normalized.T.copy()
    return X.interpolate(axis=1).fillna(0)


# ---------------------------------------------------------------------------
# Model grids
# ---------------------------------------------------------------------------

_DB_RE = re.compile(r't(\d+)g(\d+)(f\d+|nc)_m([+-]?\d+(?:\.\d+)?)_co(\d+(?:\.\d+)?)')
_ATMO_RE = re.compile(r'_T(\d+)_lg(\d+(?:\.\d+)?)_(CEQ|NEQ_strong|NEQ_weak)')


def model_table(columns):
    """Parse Sonora Diamondback or ATMO2020 filenames into a parameter table.

    Columns: grid, teff, logg (cgs), cloud ('f1'..'f8', 'nc' or '' for ATMO),
    fsed (NaN for clear/ATMO), met ([M/H], NaN for ATMO), chem (ATMO only).
    Diamondback g is in m/s^2, so logg = log10(g) + 2.
    """
    rows = []
    for c in columns:
        base = c.split('/')[-1]
        m = _DB_RE.search(base)
        if m:
            t, g, cl, met, _ = m.groups()
            rows.append(dict(column=c, grid='Diamondback', teff=float(t),
                             logg=round(np.log10(float(g)) + 2, 1), cloud=cl,
                             fsed=float(cl[1:]) if cl != 'nc' else np.nan,
                             met=float(met), chem=''))
            continue
        m = _ATMO_RE.search(base)
        if m:
            t, lg, chem = m.groups()
            rows.append(dict(column=c, grid='ATMO2020', teff=float(t), logg=float(lg),
                             cloud='', fsed=np.nan, met=0.0, chem=chem))
            continue
        raise ValueError(f'cannot parse model name {base}')
    return pd.DataFrame(rows).set_index('column')


# ---------------------------------------------------------------------------
# Spectral type <-> Teff (Filippazzo et al. 2015, ApJ 810, 158, Table 10,
# field-age polynomial; valid M6-T9, i.e. numeric 6-29, rms 113 K)
# ---------------------------------------------------------------------------

_F15_COEFFS = [4.747e3, -7.005e2, 1.155e2, -1.191e1, 6.318e-1, -1.606e-2, 1.546e-4]
F15_SPT_RANGE = (6.0, 29.0)


def teff_from_spt(spt):
    """Teff (K) from numeric spectral type (M0=0, L0=10, T0=20); NaN outside M6-T9."""
    spt = np.asarray(spt, dtype=float)
    t = np.polyval(_F15_COEFFS[::-1], spt)
    return np.where((spt >= F15_SPT_RANGE[0]) & (spt <= F15_SPT_RANGE[1]), t, np.nan)


def spt_from_teff(teff):
    """Inverse of teff_from_spt (the polynomial is monotonic over M6-T9).
    NaN for Teff outside ~506-2831 K."""
    grid = np.linspace(*F15_SPT_RANGE, 2301)
    tg = np.polyval(_F15_COEFFS[::-1], grid)          # decreasing
    teff = np.asarray(teff, dtype=float)
    out = np.interp(teff, tg[::-1], grid[::-1], left=np.nan, right=np.nan)
    return out


# ---------------------------------------------------------------------------
# Flux uncertainties (read_spiff kept only the flux column)
# ---------------------------------------------------------------------------

def load_spiff_errors(flux_df, cache='spiff_all_err.pkl'):
    """Return a DataFrame of flux_error aligned with flux_df (wavelength x file).

    Read from the original CSVs (the column names of flux_df are their paths)
    the first time, then cached to `cache`.
    """
    import os
    if os.path.exists(cache):
        err = pd.read_pickle(cache)
        if list(err.columns) == list(flux_df.columns):
            return err.reindex(flux_df.index)
    cols = []
    for f in flux_df.columns:
        e = pd.read_csv(f, usecols=['wavelength_um', 'flux_error']).set_index('wavelength_um')
        e.columns = [f]
        cols.append(e[~e.index.duplicated()])
    err = pd.concat(cols, axis=1).reindex(flux_df.index)
    err.to_pickle(cache)
    return err


# ---------------------------------------------------------------------------
# Spike cleaning that preserves real narrow peaks, and two-block split
# ---------------------------------------------------------------------------

def _shift(A, k):
    """Shift rows of A by k (positive = down), padding with NaN."""
    out = np.full_like(A, np.nan, dtype=float)
    if k > 0:
        out[k:] = A[:-k]
    elif k < 0:
        out[:k] = A[-k:]
    else:
        out[:] = A
    return out


def despike(flux_df, err_df, nsig=5.0, frac=0.25, errfac=4.0, absurd=100.0, ratio=5.0):
    """Mask bad points while leaving real narrow peaks (e.g. the T-dwarf J band) alone.

    A point is masked if any of these hold (applied in this order):
      1. |flux| > absurd x the spectrum's median |flux|  (catastrophic values,
         e.g. 1e-8 among 1e-16, which also carry huge errors)
      2. its error > errfac x the median error of its (up to 4) neighbours
      3. it departs from the median of itself and its two neighbours by more
         than nsig * flux_error AND by more than frac of that local median
      4. it is > ratio x the median of its 4 nearest other points and > nsig sigma
         above it
    Edges use only the neighbours that exist. Not caught: runs of 3-4 adjacent
    channels raised together (with raised errors), which look like contamination
    and cannot be told from real narrow peaks point by point.
    Returns (cleaned flux DataFrame with masked points set to NaN, boolean mask DataFrame).
    """
    import warnings
    with warnings.catch_warnings():          # all-NaN windows at missing edges are expected
        warnings.simplefilter('ignore', RuntimeWarning)
        return _despike(flux_df, err_df, nsig, frac, errfac, absurd, ratio)


def _despike(flux_df, err_df, nsig, frac, errfac, absurd, ratio):
    F = flux_df.values.astype(float)
    E = err_df.values.astype(float)
    mask = np.abs(F) > absurd * np.nanmedian(np.abs(F), axis=0)

    Fm = np.where(mask, np.nan, F)
    nb_err = np.nanmedian(np.stack([_shift(E, k) for k in (-2, -1, 1, 2)]), axis=0)
    mask |= E > errfac * nb_err

    Fm = np.where(mask, np.nan, F)
    Fi = pd.DataFrame(Fm).interpolate(axis=0, limit_area='inside').values
    med3 = np.nanmedian(np.stack([_shift(Fi, 1), Fi, _shift(Fi, -1)]), axis=0)
    dev = np.abs(F - med3)
    mask |= (dev > nsig * E) & (dev > frac * np.abs(med3))

    # 4. > ratio x the median of the 4 nearest other points
    Fm = np.where(mask, np.nan, F)
    Fi = pd.DataFrame(Fm).interpolate(axis=0, limit_area='inside').values
    nb = np.nanmedian(np.stack([_shift(Fi, k) for k in (-2, -1, 1, 2)]), axis=0)
    mask |= (F > ratio * nb) & (F - nb > nsig * E)
    mask &= np.isfinite(F)
    return flux_df.mask(mask), pd.DataFrame(mask, index=flux_df.index, columns=flux_df.columns)


def split_blocks(flux_df, err_df, break_um=2.40):
    """Split spectra at break_um and normalise each half by its own mean flux.

    flux_df, err_df: wavelength x spectrum (NaNs allowed; interpolated here).
    Returns dict with
      short, long         : (n_spectra, n_wave) normalised flux DataFrames
      short_err, long_err : matching normalised errors
      mean_short, mean_long, snr_short, snr_long : per-spectrum Series
      colour              : log10(mean_long / mean_short)
    Normalising each block separately matters: a single normalisation over the
    whole spectrum makes the two halves sum to a constant, which forces a
    trivial canonical correlation of 1.
    """
    filled = flux_df.interpolate(axis=0, limit_area='inside').ffill().bfill()
    x = flux_df.index.to_numpy()
    out = {}
    for name, sel in (('short', x < break_um), ('long', x >= break_um)):
        f = filled[sel]
        e = err_df[sel].interpolate(axis=0, limit_area='inside').ffill().bfill()
        m = f.mean(axis=0)
        out[name] = (f / m).T
        out[name + '_err'] = (e / m.abs()).T
        out['mean_' + name] = m
        out['snr_' + name] = (flux_df[sel] / err_df[sel]).median(axis=0)
    out['colour'] = np.log10(out['mean_long'] / out['mean_short'])
    return out


# ---------------------------------------------------------------------------
# Regularised canonical correlation analysis
# ---------------------------------------------------------------------------

def _inv_sqrt(C, tol=1e-10):
    w, V = np.linalg.eigh(C)
    keep = w > tol * w.max()
    return (V[:, keep] / np.sqrt(w[keep])) @ V[:, keep].T


def cca_fit(X, Y, reg=0.0):
    """Closed-form CCA with ridge regularisation.

    X (n, p), Y (n, q). Each column is standardised; reg is added to the
    diagonal of the within-block correlation matrices (reg = 0 is plain CCA;
    rank deficiency is handled by a pseudo-inverse).
    Returns dict: mx, sx, my, sy, A (p, k), B (q, k), rho (k,), with the
    canonical variates u = Xs @ A, v = Ys @ B having unit variance.
    """
    X = np.asarray(X, float); Y = np.asarray(Y, float)
    mx, sx = X.mean(0), X.std(0); my, sy = Y.mean(0), Y.std(0)
    sx[sx == 0] = 1; sy[sy == 0] = 1
    Xs, Ys = (X - mx) / sx, (Y - my) / sy
    n = len(X)
    Cxx = Xs.T @ Xs / n + reg * np.eye(X.shape[1])
    Cyy = Ys.T @ Ys / n + reg * np.eye(Y.shape[1])
    Cxy = Xs.T @ Ys / n
    Wx, Wy = _inv_sqrt(Cxx), _inv_sqrt(Cyy)
    U, s, Vt = np.linalg.svd(Wx @ Cxy @ Wy)
    k = min(len(s), X.shape[1], Y.shape[1])
    A, B = Wx @ U[:, :k], Wy @ Vt.T[:, :k]
    # unit variance on the training data
    A /= (Xs @ A).std(0); B /= (Ys @ B).std(0)
    return dict(mx=mx, sx=sx, my=my, sy=sy, A=A, B=B, rho=s[:k])


def cca_transform(model, X, Y):
    """Canonical variates (u, v) for new data."""
    u = ((np.asarray(X, float) - model['mx']) / model['sx']) @ model['A']
    v = ((np.asarray(Y, float) - model['my']) / model['sy']) @ model['B']
    return u, v


def paired_corr(u, v):
    """Column-by-column Pearson correlation of two (n, k) arrays."""
    u = (u - u.mean(0)) / u.std(0); v = (v - v.mean(0)) / v.std(0)
    return (u * v).mean(0)
