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
