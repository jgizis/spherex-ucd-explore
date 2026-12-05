"""Model spectra at SPHEREx resolution, and chi^2 fitting of SPIFF spectra.

Resolution model
----------------
SPIFF binned spectra average many individual SPHEREx measurements (each taken
through the linear variable filter, LVF, at a slightly different wavelength)
into 102 bins, 17 per SPHEREx band, each about one resolution element wide.
The effective response of a bin is therefore roughly
    top-hat(bin)  convolved with  Gaussian(FWHM = s * lambda / R_band)
with s = 1 for the nominal LVF resolution. The old rebinning (spectres only)
is s = 0. s is kept as a free parameter so it can be checked against the data.

SPHEREx bands (Crill et al. 2020): R = 39, 41, 41, 35, 112, 128.
"""
import glob
import re

import numpy as np
import pandas as pd
import spectres
from scipy.ndimage import gaussian_filter1d

SPHEREX_R = np.array([39.0, 41.0, 41.0, 35.0, 112.0, 128.0])
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def band_index(x):
    """SPHEREx band (0-5) of each SPIFF channel: the grid is 6 bands x 17 channels."""
    x = np.asarray(x)
    if len(x) != 102:
        raise ValueError('expected the 102-channel SPIFF grid')
    return np.arange(102) // 17


def smooth_native(wave, flux, x, s=1.0, step=2e-4):
    """Model on its native grid -> SPIFF channels at SPHEREx resolution (exact).

    For each band, the spectrum is put on a uniform ln(lambda) grid (step),
    convolved with a Gaussian of FWHM s / R_band in ln(lambda), and binned onto
    the SPIFF channels with spectres (same bin edges as the original rebin).
    s = 0 reproduces the original spectres-only rebinning.
    """
    return smooth_native_multi(wave, flux, x, [s], step)[s]


def smooth_native_multi(wave, flux, x, s_list, step=2e-4):
    """smooth_native for several s values from one read of the native spectrum.
    Returns {s: (n_channels,) array}."""
    wave = np.asarray(wave, float); flux = np.asarray(flux, float)
    o = np.argsort(wave); wave, flux = wave[o], flux[o]
    keep = (wave > x[0] * 0.85) & (wave < x[-1] * 1.15)
    wave, flux = wave[keep], flux[keep]
    out = {}
    if 0 in s_list:
        out[0] = spectres.spectres(x, wave, flux, verbose=False)
    s_pos = [s for s in s_list if s != 0]
    if not s_pos:
        return out
    lo, hi = np.log(x[0] * 0.95), np.log(x[-1] * 1.05)
    lnw = np.arange(lo, hi, step)
    sel = (wave > x[0] * 0.9) & (wave < x[-1] * 1.1)
    native_step = np.median(np.diff(np.log(wave[sel])))
    if native_step < step:
        # native grid finer than the working grid (e.g. Diamondback, R ~ 2e5):
        # flux-conserving binning, not point interpolation
        f = spectres.spectres(np.exp(lnw), wave, flux, verbose=False)
        f = np.where(np.isfinite(f), f, np.interp(lnw, np.log(wave), flux))
    else:
        f = np.interp(lnw, np.log(wave), flux)
    bands = band_index(x)
    for s in s_pos:
        res = np.empty(len(x))
        for b in range(6):
            sig = s * FWHM_TO_SIGMA / SPHEREX_R[b] / step
            fc = gaussian_filter1d(f, sig, mode='nearest')
            binned = spectres.spectres(x, np.exp(lnw), fc, verbose=False)
            res[bands == b] = binned[bands == b]
        out[s] = res
    return out


DIAMONDBACK_GLOB = '/Volumes/BARNARD/model_atmospheres/Diamondback/spectra/*.spec'


def read_diamondback_spec(path):
    """Native Sonora Diamondback spectrum: wavelength (um), F_lambda (W/m2/m)."""
    d = pd.read_csv(path, sep=r'\s+', skiprows=3, header=None, usecols=[0, 1]).values
    return d[:, 0], d[:, 1]


def build_diamondback(x, s_list, pattern=DIAMONDBACK_GLOB, progress=None):
    """Exactly smoothed Diamondback grids from the native spectra, one read per file.
    Returns {s: DataFrame (wavelength x model)}; columns are the .spec file paths."""
    paths = sorted(glob.glob(pattern))
    res = {s: {} for s in s_list}
    for k, p in enumerate(paths):
        w, f = read_diamondback_spec(p)
        for s, v in smooth_native_multi(w, f, x, s_list).items():
            res[s][p] = v
        if progress and (k + 1) % progress == 0:
            print(f'{k + 1}/{len(paths)}', flush=True)
    idx = pd.Index(x, name='wavelength_um')
    return {s: pd.DataFrame(cols, index=idx) for s, cols in res.items()}


def smooth_binned(flux, x, s=1.0):
    """Approximate the same smoothing for a spectrum already binned onto SPIFF
    channels (used for Diamondback, whose native spectra are not on disk).
    Each band is smoothed in pixel space with sigma = s / R_band in ln(lambda)
    divided by that band's mean ln(lambda) step. Works on (102,) or (102, n).
    """
    flux = np.asarray(flux, float)
    if s == 0:
        return flux.copy()
    out = np.empty_like(flux)
    lnx = np.log(x)
    bands = band_index(x)
    for b in range(6):
        sel = bands == b
        dpix = np.mean(np.diff(lnx[sel]))
        sig = s * FWHM_TO_SIGMA / SPHEREX_R[b] / dpix
        out[sel] = gaussian_filter1d(flux[sel], sig, axis=0, mode='nearest')
    return out


ATMO_GLOB = '/Users/gizis/model_atmospheres/ATMO_2020/atmosphere_models/*_spectra/spec_*.txt'


def build_atmo(x, s=1.0, pattern=ATMO_GLOB):
    """Smoothed ATMO2020 grid on the SPIFF channels: DataFrame (wavelength x model),
    columns named like the existing spiff_ATMO2020.pkl (.../spherex_T..._lg..._CHEM.csv)."""
    cols = {}
    for p in sorted(glob.glob(pattern)):
        w, f = np.loadtxt(p, unpack=True, comments='#')
        name = p.replace('spectra/spec_', 'spectra/spherex_').replace('.txt', '.csv')
        cols[name] = smooth_native(w, f, x, s)
    return pd.DataFrame(cols, index=pd.Index(x, name='wavelength_um'))


def build_from_binned(binned_df, s=1.0):
    """Smooth an already-binned grid (wavelength x model) in pixel space."""
    x = binned_df.index.to_numpy()
    return pd.DataFrame(smooth_binned(binned_df.values, x, s),
                        index=binned_df.index, columns=binned_df.columns)


# ---------------------------------------------------------------------------
# chi^2 fitting with a free flux scale
# ---------------------------------------------------------------------------

def chi2_grid(F, E, M, floor=0.05, min_points=60):
    """chi^2 of every spectrum against every model, each with its best scale.

    F, E : (n_obj, n_wave) observed flux and error; NaN = not used.
    M    : (n_mod, n_wave) model fluxes (no NaN).
    floor: fractional systematic error added in quadrature (floor * |F|),
           so that very high S/N spectra are not fit to a few points.
    For each pair the scale a minimising sum((F - a M)^2 / s^2) is analytic.
    Returns chi2 (n_obj, n_mod), scale (n_obj, n_mod), npts (n_obj,).
    Objects with fewer than min_points usable channels get NaN.
    """
    F = np.asarray(F, float); E = np.asarray(E, float); M = np.asarray(M, float)
    ok = np.isfinite(F) & np.isfinite(E) & (E > 0)
    var = np.where(ok, E ** 2 + (floor * F) ** 2, np.inf)
    w = np.where(ok, 1.0 / var, 0.0)
    Fz = np.where(ok, F, 0.0)
    sfm = (Fz * w) @ M.T                  # sum F M w
    smm = w @ (M ** 2).T                  # sum M^2 w
    sff = (Fz ** 2 * w).sum(1)[:, None]   # sum F^2 w
    scale = sfm / smm
    chi2 = sff - sfm ** 2 / smm
    npts = ok.sum(1)
    chi2[npts < min_points] = np.nan
    return chi2, scale, npts


def summarise_fits(chi2, npts, params, prefix):
    """Best model and chi^2-weighted parameter means for each object.

    params: DataFrame (n_mod rows, same order as the chi2 columns) of model
    parameters. Weights exp(-(chi2 - chi2_min) / (2 chi2_red_min)) rescale the
    likelihood by the best fit's reduced chi^2, a common way to get usable
    spreads when models are imperfect.
    """
    dof = (npts - 1).astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        return _summarise(chi2, dof, params, prefix)


def _summarise(chi2, dof, params, prefix):
    best = np.nanargmin(np.where(np.isfinite(chi2), chi2, np.inf), axis=1)
    cmin = chi2[np.arange(len(chi2)), best]
    red = cmin / dof
    out = pd.DataFrame({f'{prefix}_chi2red': red})
    bp = params.iloc[best].reset_index(drop=True)
    for c in bp.columns:
        out[f'{prefix}_{c}'] = bp[c].values
    wts = np.exp(-(chi2 - cmin[:, None]) / (2 * np.clip(red, 1, None)[:, None]))
    wts = np.where(np.isfinite(wts), wts, 0)
    wts /= wts.sum(1, keepdims=True)
    for c in ('teff', 'logg'):
        if c in params:
            v = params[c].values
            m = wts @ v
            out[f'{prefix}_{c}_mean'] = m
            out[f'{prefix}_{c}_std'] = np.sqrt(np.clip(wts @ v ** 2 - m ** 2, 0, None))
    out['best_index'] = best
    out.loc[~np.isfinite(red), :] = np.nan
    return out.rename(columns={'best_index': f'{prefix}_best_index'})


# ---------------------------------------------------------------------------
# SPIFF spectral-type templates (Zenodo 19051216)
# ---------------------------------------------------------------------------

TEMPLATE_ZIPS = {'hybrid': '/Users/gizis/data/SPIFF/spiff_templates_hybrid_csv.zip',
                 'raw': '/Users/gizis/data/SPIFF/spiff_templates_raw_csv.zip'}


def template_label(member):
    """'.../L5 β_γ_raw_spherex_standard.csv' -> 'L5 β/γ'; 'd_sdL8_...' -> 'd/sdL8'."""
    name = member.split('/')[-1]
    name = re.sub(r'(_raw)?_spherex_standard\.csv$', '', name)
    return name.replace('_', '/')


def template_table(labels):
    """Parse template labels: num (M0 = 0, L0 = 10, T0 = 20, Y0 = 30), gravity class, metallicity class."""
    rows = []
    for lab in labels:
        m = re.match(r'^(esd|d/sd|sd)?([MLTY])(\d+(?:\.\d)?)\s*(.*)$', lab)
        rows.append(dict(template=lab, num=10 * 'MLTY'.index(m.group(2)) + float(m.group(3)),
                         cls=m.group(2), metal=m.group(1) or 'dwarf',
                         gravity=m.group(4).replace('/', '-') or 'field'))
    return pd.DataFrame(rows)


def read_templates(x, kind='hybrid', path=None):
    """Templates on the SPIFF channels. Returns (flux, err): DataFrames (wavelength x template).
    The templates cover only channels >= 1.0 um; bluer channels are NaN."""
    import zipfile
    path = path or TEMPLATE_ZIPS[kind]
    flux, err = {}, {}
    with zipfile.ZipFile(path) as z:
        for member in sorted(z.namelist()):
            if not member.endswith('.csv'):
                continue
            with z.open(member) as fh:
                d = pd.read_csv(fh, skipinitialspace=True).values.astype(float)
            idx = np.searchsorted(x, d[:, 0] * (1 - 1e-6))
            if not np.allclose(x[idx], d[:, 0], rtol=1e-5):
                raise ValueError(f'{member}: wavelengths are not SPIFF channels')
            f = np.full(len(x), np.nan); e = np.full(len(x), np.nan)
            f[idx], e[idx] = d[:, 1], d[:, 2]
            lab = template_label(member)
            flux[lab], err[lab] = f, e
    ix = pd.Index(x, name='wavelength_um')
    return pd.DataFrame(flux, index=ix), pd.DataFrame(err, index=ix)


def chi2_templates(F, E, T, Et, floor=0.05, min_points=55, niter=3, chunk=500):
    """chi^2 of every spectrum against every template, best scale each, with the
    template's own errors included: var = E^2 + (floor F)^2 + (a Et)^2.

    The scale a enters the variance, so it is found by iterating the weighted
    least-squares solution (niter times, starting from data errors only).
    Channels where either spectrum is NaN are skipped.
    Returns chi2 (n_obj, n_tpl), scale, npts (n_obj, n_tpl).
    """
    F = np.asarray(F, float); E = np.asarray(E, float)
    parts = [_chi2_templates(F[i:i + chunk], E[i:i + chunk], T, Et, floor, min_points, niter)
             for i in range(0, len(F), chunk)]
    return tuple(np.concatenate(p) for p in zip(*parts))


def _chi2_templates(F, E, T, Et, floor, min_points, niter):
    F = np.asarray(F, float)[:, None, :]; E = np.asarray(E, float)[:, None, :]
    T = np.asarray(T, float)[None]; Et = np.asarray(Et, float)[None]
    ok = np.isfinite(F) & np.isfinite(E) & (E > 0) & np.isfinite(T) & np.isfinite(Et)
    Fz, Tz = np.where(ok, F, 0.0), np.where(ok, T, 0.0)
    base = np.where(ok, E ** 2 + (floor * Fz) ** 2, np.inf)
    Etz = np.where(ok, Et, 0.0)
    a = np.zeros(ok.shape[:2])
    for _ in range(niter + 1):
        w = 1.0 / (base + (a[..., None] * Etz) ** 2)
        a = (Fz * Tz * w).sum(-1) / (Tz ** 2 * w).sum(-1)
    w = 1.0 / (base + (a[..., None] * Etz) ** 2)
    chi2 = ((Fz - a[..., None] * Tz) ** 2 * w).sum(-1)
    npts = ok.sum(-1)
    chi2 = np.where(npts >= min_points, chi2, np.nan)
    return chi2, a, npts


# ---------------------------------------------------------------------------
# photosphere + blackbody (auroral / hot- or cool-spot component)
# ---------------------------------------------------------------------------

H_PLANCK, C_LIGHT, K_BOLTZ = 6.62607015e-34, 2.99792458e8, 1.380649e-23


def blackbody_flux(x_um, T):
    """Surface flux pi*B_lambda(T) in W/m^2/m (same units as Diamondback), at x_um."""
    lam = np.asarray(x_um, float) * 1e-6
    T = np.atleast_1d(np.asarray(T, float))[:, None]
    with np.errstate(over='ignore'):
        return np.pi * 2 * H_PLANCK * C_LIGHT ** 2 / lam ** 5 / np.expm1(H_PLANCK * C_LIGHT / (lam * K_BOLTZ * T))


def fit_model_plus_bb(F, E, M, B, floor=0.05, min_points=40, chunk=150):
    """chi^2 fits of F ~ a M_m + b B_k for every model m and blackbody k (a > 0).

    The 2x2 weighted least-squares problem is solved analytically for every
    (object, model, blackbody) triple. With M and B both surface fluxes, f = b / a
    is the blackbody's covering fraction of the visible disk.

    Returns a dict of per-object arrays:
      chi2_0, m_0, a_0          best photosphere-only fit
      chi2_pos, m_pos, k_pos, a_pos, b_pos   best fit with b > 0 (falls back to b = 0)
      chi2_neg, m_neg, k_neg, a_neg, b_neg   best fit with b < 0 (a 'negative
                                 blackbody': same freedom, no physical meaning;
                                 used as a null for how much a smooth extra term
                                 improves an imperfect model by chance)
      prof_pos (n_obj, n_bb)     best chi2 over models at each blackbody, b >= 0
      npts
    """
    F = np.asarray(F, float); E = np.asarray(E, float)
    M = np.asarray(M, float); B = np.asarray(B, float)
    nm, nb = len(M), len(B)
    MB = (M.T[:, :, None] * B.T[:, None, :]).reshape(M.shape[1], nm * nb)
    M2, B2 = (M ** 2).T, (B ** 2).T
    keys = ['chi2_0', 'm_0', 'a_0', 'chi2_pos', 'm_pos', 'k_pos', 'a_pos', 'b_pos',
            'chi2_neg', 'm_neg', 'k_neg', 'a_neg', 'b_neg', 'prof_pos', 'npts']
    out = {k: [] for k in keys}
    for i in range(0, len(F), chunk):
        f, e = F[i:i + chunk], E[i:i + chunk]
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0)
        w = np.where(ok, 1.0 / np.where(ok, e ** 2 + (floor * f) ** 2, 1.0), 0.0)
        fz = np.where(ok, f, 0.0); fw = fz * w
        sff = (fz * fw).sum(1)
        smm, sfm = w @ M2, fw @ M.T                 # (c, nm)
        sbb, sfb = w @ B2, fw @ B.T                 # (c, nb)
        smb = (w @ MB).reshape(len(f), nm, nb)
        with np.errstate(divide='ignore', invalid='ignore'):
            c0 = sff[:, None] - sfm ** 2 / smm
            det = smm[:, :, None] * sbb[:, None, :] - smb ** 2
            a = (sfm[:, :, None] * sbb[:, None, :] - sfb[:, None, :] * smb) / det
            b = (smm[:, :, None] * sfb[:, None, :] - smb * sfm[:, :, None]) / det
            c2 = sff[:, None, None] - a * sfm[:, :, None] - b * sfb[:, None, :]
        good = np.isfinite(c2) & (a > 0)
        c0b = np.broadcast_to(c0[:, :, None], c2.shape)
        cpos = np.where(good & (b > 0), c2, c0b)
        cneg = np.where(good & (b < 0), c2, c0b)
        rows = np.arange(len(f))
        m0 = np.nanargmin(np.where(np.isfinite(c0), c0, np.inf), 1)
        out['chi2_0'].append(c0[rows, m0]); out['m_0'].append(m0)
        out['a_0'].append((sfm / smm)[rows, m0])
        for tag, cc in (('pos', cpos), ('neg', cneg)):
            flat = np.where(np.isfinite(cc), cc, np.inf).reshape(len(f), -1)
            j = flat.argmin(1); mm, kk = np.unravel_index(j, (nm, nb))
            bsel = b[rows, mm, kk]
            use_bb = good[rows, mm, kk] & ((bsel > 0) if tag == 'pos' else (bsel < 0)) & (cc[rows, mm, kk] < c0b[rows, mm, kk])
            out[f'chi2_{tag}'].append(flat[rows, j]); out[f'm_{tag}'].append(mm); out[f'k_{tag}'].append(np.where(use_bb, kk, -1))
            out[f'a_{tag}'].append(np.where(use_bb, a[rows, mm, kk], (sfm / smm)[rows, mm]))
            out[f'b_{tag}'].append(np.where(use_bb, b[rows, mm, kk], 0.0))
        out['prof_pos'].append(np.nanmin(np.where(np.isfinite(cpos), cpos, np.inf), axis=1))
        out['npts'].append(ok.sum(1))
    res = {k: np.concatenate(v) for k, v in out.items()}
    bad = res['npts'] < min_points
    for k in ('chi2_0', 'chi2_pos', 'chi2_neg'):
        res[k] = np.where(bad, np.nan, res[k])
    return res


# ---------------------------------------------------------------------------
# empirical correction for the positive low-S/N bias of SPIFF channels
# ---------------------------------------------------------------------------

BIAS_SN_EDGES = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def calibrate_bias(F, E, pred, groups, channel_mask=None, edges=BIAS_SN_EDGES):
    """Median (data - prediction) / error as a function of the predicted S/N.

    pred should come from fits that did not use the faint channels (e.g. S/N >= 6
    channels only), so the faint channels are an independent test of it.
    groups: per-object labels (e.g. spectral class); one curve per label.
    Returns {label: (snr_centres, g)}, with g in units of the quoted error,
    forced to be non-increasing, >= 0, and 0 from the last bin on.
    """
    z = (F - pred) / E
    snr = pred / E
    if channel_mask is not None:
        z = np.where(channel_mask[None], z, np.nan)
    centres = np.sqrt(edges[:-1] * edges[1:])
    out = {}
    for lab in pd.unique(groups):
        rows = (np.asarray(groups) == lab)[:, None]
        g = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = rows & (snr > lo) & (snr <= hi) & np.isfinite(z)
            g.append(np.median(z[m]) if m.sum() >= 20 else np.nan)
        g = pd.Series(g).bfill().ffill().fillna(0).to_numpy()
        g = np.minimum.accumulate(np.clip(g, 0, None))      # non-increasing, >= 0
        out[lab] = (np.append(centres, edges[-1]), np.append(g, 0.0))
    return out


def apply_bias(F, E, pred, groups, curves):
    """Subtract the calibrated bias E * g(pred / E) from F (per object's group).
    Below the first S/N bin the first value is used (flat extrapolation)."""
    Fc = np.array(F, float, copy=True)
    snr = pred / E
    for lab, (c, g) in curves.items():
        rows = np.asarray(groups) == lab
        corr = np.interp(np.log(np.clip(snr[rows], 1e-3, None)), np.log(c), g, left=g[0], right=0.0)
        Fc[rows] -= np.where(np.isfinite(corr), corr, 0.0) * E[rows]
    return Fc


def fit_templates_plus_component(F, E, T, Terr, C, floor=0.05, min_points=40, niter=2):
    """Templates + one extra additive component, with the templates' own errors.

    F ~ a T_m + b C_k for every template m and component k (a > 0, b either sign
    reported separately). The template noise enters the variance as (a0 Terr)^2,
    with a0 the template-only scale (iterated niter times), so a noisy template
    is not penalised as a misfit.
    Returns dict with chi2_0, m_0 (template only), chi2_pos, m_pos, k_pos, a_pos,
    b_pos (b > 0), chi2_neg, k_neg, b_neg (b < 0), npts; arrays over objects.
    """
    F = np.asarray(F, float)[:, None, :]; E = np.asarray(E, float)[:, None, :]
    T = np.asarray(T, float)[None]; Terr = np.nan_to_num(np.asarray(Terr, float))[None]
    C = np.asarray(C, float)
    ok = np.isfinite(F) & np.isfinite(E) & (E > 0) & np.isfinite(T)
    Fz, Tz = np.where(ok, F, 0.0), np.where(ok, T, 0.0)
    base = np.where(ok, E ** 2 + (floor * Fz) ** 2, np.inf)
    a = np.zeros(ok.shape[:2])
    for _ in range(niter + 1):
        w = np.where(ok, 1.0 / (base + (a[..., None] * Terr) ** 2), 0.0)
        a = (Fz * Tz * w).sum(-1) / (Tz ** 2 * w).sum(-1)
    w = np.where(ok, 1.0 / (base + (a[..., None] * Terr) ** 2), 0.0)       # (o, m, l)
    sff = (Fz ** 2 * w).sum(-1); stt = (Tz ** 2 * w).sum(-1); sft = (Fz * Tz * w).sum(-1)
    c0 = sff - sft ** 2 / stt                                              # (o, m)
    scc = np.einsum('oml,kl->omk', w, C ** 2)
    sfc = np.einsum('oml,kl->omk', Fz * w, C)
    stc = np.einsum('oml,kl->omk', Tz * w, C)
    with np.errstate(divide='ignore', invalid='ignore'):
        det = stt[..., None] * scc - stc ** 2
        A = (sft[..., None] * scc - sfc * stc) / det
        Bc = (stt[..., None] * sfc - stc * sft[..., None]) / det
        c2 = sff[..., None] - A * sft[..., None] - Bc * sfc
    # near-degenerate pairs (component ~ proportional to the template) give no information
    good = np.isfinite(c2) & (A > 0) & (det > 1e-6 * stt[..., None] * scc) & (c2 >= 0)
    c0b = np.broadcast_to(c0[..., None], c2.shape)
    rows = np.arange(len(c2)); nm, nk = c2.shape[1:]
    out = {'npts': ok.sum(-1).max(1)}
    m0 = np.argmin(np.where(np.isfinite(c0), c0, np.inf), 1)
    out['chi2_0'], out['m_0'] = c0[rows, m0], m0
    for tag, sel in (('pos', good & (Bc > 0)), ('neg', good & (Bc < 0))):
        cc = np.where(sel & (c2 < c0b), c2, c0b)
        flat = np.where(np.isfinite(cc), cc, np.inf).reshape(len(cc), -1)
        j = flat.argmin(1); mm, kk = np.unravel_index(j, (nm, nk))
        used = sel[rows, mm, kk] & (c2[rows, mm, kk] < c0b[rows, mm, kk])
        out[f'chi2_{tag}'] = flat[rows, j]; out[f'm_{tag}'] = mm
        out[f'k_{tag}'] = np.where(used, kk, -1)
        out[f'a_{tag}'] = np.where(used, A[rows, mm, kk], (sft / stt)[rows, mm])
        out[f'b_{tag}'] = np.where(used, Bc[rows, mm, kk], 0.0)
    bad = out['npts'] < min_points
    for k in ('chi2_0', 'chi2_pos', 'chi2_neg'):
        out[k] = np.where(bad, np.nan, out[k])
    return out
