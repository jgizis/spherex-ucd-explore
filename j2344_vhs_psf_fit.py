"""One- vs two-PSF fits to CWISE J2344-4755 in the six VHS (VSA, VHSDR6) tile-stack cutouts.

Inputs in ~/data/VHS_J2344/ (downloaded 2026-12-06 from the VSA GetImage service, 1' cutouts):
  vhs_{1..6}_{J,H,Ks}.fits   cutouts centred on the dwarf (2011-06-27 and 2011-09-30)
  psf{1..3}_{mfid}_{band}.fits.gz   cutouts on three nearby VHS point sources (empirical PSF)
  links.txt                  VSA links, gives the multiframe ID of each target cutout
Prints the separation, PA and magnitude difference of the secondary in each frame.
"""
import numpy as np, glob, warnings, re, os
warnings.filterwarnings('ignore')
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import shift as ndshift
from scipy.optimize import least_squares

D = os.path.expanduser('~/data/VHS_J2344/')
TGT = (356.111714, -47.917719)
STARS = [(356.089545, -47.901697), (356.154575, -47.938838), (356.053171, -47.925585)]
H = 12  # half-size of stamp (pix) -> 25x25 = 8.5"


def load(f):
    for hdu in fits.open(f):
        if hdu.data is not None:
            return hdu.data.astype(float), WCS(hdu.header), hdu.header


def stamp(im, w, ra, dec, h=H):
    x, y = w.all_world2pix(ra, dec, 0)
    xi, yi = int(round(float(x))), int(round(float(y)))
    s = im[yi - h - 6:yi + h + 7, xi - h - 6:xi + h + 7].copy()
    # background from outer ring of the bigger box
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]]
    r = np.hypot(xx - h - 6, yy - h - 6)
    ring = s[(r > h + 1)]
    bg = np.median(ring)
    rms = 1.4826 * np.median(np.abs(ring - bg))
    s = s[6:-6, 6:-6] - bg
    return s, rms, (xi, yi)


def centroid(s):
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]]
    m = np.hypot(xx - H, yy - H) < 4
    t = np.clip(s, 0, None) * m
    return (t * xx).sum() / t.sum() - H, (t * yy).sum() / t.sum() - H


def build_psf(stamps):
    out = []
    for s in stamps:
        for _ in range(3):
            dx, dy = centroid(s)
            s = ndshift(s, (-dy, -dx), order=3, mode='constant')
        out.append(s / s[H - 4:H + 5, H - 4:H + 5].sum())
    return np.mean(out, axis=0)


def model(p, psf, n):
    m = np.zeros_like(psf)
    for i in range(n):
        a, dx, dy = p[3 * i:3 * i + 3]
        m += a * ndshift(psf, (dy, dx), order=3, mode='constant')
    return m


def fit(s, rms, psf, n, p0):
    yy, xx = np.mgrid[:s.shape[0], :s.shape[1]]
    msk = np.hypot(xx - H, yy - H) < 9
    def res(p):
        return ((s - model(p, psf, n)) / rms)[msk]
    r = least_squares(res, p0)
    return r.x, (r.fun ** 2).sum(), msk.sum()


MFIDS = re.findall(r'mfid=(\d+)', open(D + 'links.txt').read())
rows = []
for f in sorted(glob.glob(D + 'vhs_*_*.fits')):
    im, w, hdr = load(f)
    mfid = MFIDS[int(re.search(r'vhs_(\d)_', f).group(1)) - 1]
    band = f.split('_')[-1][:-5]
    pst = []
    for pf in glob.glob(D + f'psf*_{mfid}_*.fits.gz'):
        pim, pw, _ = load(pf)
        i = int(re.search(r'psf(\d)_', pf).group(1)) - 1
        try:
            s, _, _ = stamp(pim, pw, *STARS[i])
            if s.shape == (2 * H + 1, 2 * H + 1):
                pst.append(s)
        except Exception:
            pass
    psf = build_psf(pst)
    s, rms, (xi, yi) = stamp(im, w, *TGT)
    tot = s[H - 4:H + 5, H - 4:H + 5].sum()
    dx, dy = centroid(s)
    p1, c1, npx = fit(s, rms, psf, 1, [tot, dx, dy])
    # 2-source: grid of starting offsets for the secondary
    best = None
    for ox in range(-8, 9, 2):
        for oy in range(-8, 9, 2):
            if ox * ox + oy * oy < 4:
                continue
            p, c, _ = fit(s, rms, psf, 2, [0.85 * tot, dx, dy, 0.15 * tot, dx + ox, dy + oy])
            if best is None or c < best[1]:
                best = (p, c)
    p2, c2 = best
    if p2[3] > p2[0]:
        p2 = np.r_[p2[3:], p2[:3]]
    # leave-one-out check: chi2 of a single-PSF fit to each PSF star
    star_c = []
    for k in range(len(pst)):
        others = [pst[j] for j in range(len(pst)) if j != k]
        if not others:
            continue
        ps = build_psf(others)
        sk = pst[k]
        srms = rms
        pk, ck, _ = fit(sk, srms, ps, 1, [sk[H - 4:H + 5, H - 4:H + 5].sum(), 0, 0])
        star_c.append(ck)
    # sky offsets of secondary relative to primary
    x1, y1 = xi + p2[1], yi + p2[2]
    x2, y2 = xi + p2[4], yi + p2[5]
    c1w = w.all_pix2world(x1, y1, 0); c2w = w.all_pix2world(x2, y2, 0)
    dra = (c2w[0] - c1w[0]) * np.cos(np.radians(TGT[1])) * 3600
    dde = (c2w[1] - c1w[1]) * 3600
    sep = np.hypot(dra, dde); pa = np.degrees(np.arctan2(dra, dde)) % 360
    dm = -2.5 * np.log10(p2[3] / p2[0])
    rows.append((band, hdr.get('DATE-OBS', '')[:10] or str(hdr.get('MJD-OBS')), len(pst), npx, c1, c2,
                 np.round(star_c, 0).tolist(), sep, pa, dm, dra, dde))
    np.save(D + f'fit_{band}_{mfid}.npy', np.array([s, model(p1, psf, 1), model(p2, psf, 2)]))

print(f"{'band':4} {'date':10} nPSF npix  chi2_1   chi2_2   PSF-star chi2(1-src)     sep\"   PA   dmag   dRA\"  dDec\"")
for r in rows:
    print(f"{r[0]:4} {r[1]:10} {r[2]:4} {r[3]:4} {r[4]:8.0f} {r[5]:8.0f}   {str(r[6]):24} {r[7]:5.2f} {r[8]:5.0f} {r[9]:5.2f} {r[10]:5.2f} {r[11]:5.2f}")

# constrained refit: start secondary at the common solution (2.3", PA 12) in every frame
print('\nconstrained start (sep 2.3", PA 12):')
for f in sorted(glob.glob(D + 'vhs_*_*.fits')):
    im, w, hdr = load(f)
    band = f.split('_')[-1][:-5]
    mfid = MFIDS[int(re.search(r'vhs_(\d)_', f).group(1)) - 1]
    pst = []
    for pf in glob.glob(D + f'psf*_{mfid}_*.fits.gz'):
        pim, pw, _ = load(pf); i = int(re.search(r'psf(\d)_', pf).group(1)) - 1
        s_, _, _ = stamp(pim, pw, *STARS[i]); pst.append(s_)
    psf = build_psf(pst)
    s, rms, (xi, yi) = stamp(im, w, *TGT)
    tot = s[H - 4:H + 5, H - 4:H + 5].sum(); dx, dy = centroid(s)
    # offset in pixels of 2.3" at PA 12
    ra2 = TGT[0] + 2.3 * np.sin(np.radians(12)) / 3600 / np.cos(np.radians(TGT[1])); de2 = TGT[1] + 2.3 * np.cos(np.radians(12)) / 3600
    x2, y2 = w.all_world2pix(ra2, de2, 0)
    p1, c1, _ = fit(s, rms, psf, 1, [tot, dx, dy])
    p2, c2, _ = fit(s, rms, psf, 2, [0.9 * tot, dx, dy, 0.1 * tot, float(x2) - xi, float(y2) - yi])
    a = w.all_pix2world(xi + p2[1], yi + p2[2], 0); b = w.all_pix2world(xi + p2[4], yi + p2[5], 0)
    dra = (b[0] - a[0]) * np.cos(np.radians(TGT[1])) * 3600; dde = (b[1] - a[1]) * 3600
    # primary total mag from frame photometric zero point is not in cutout; report flux ratio
    print(f"{band:3} {hdr.get('DATE-OBS','')[:10]}  chi2 {c1:6.0f} -> {c2:6.0f}  sep {np.hypot(dra,dde):.2f}\" PA {np.degrees(np.arctan2(dra,dde))%360:4.0f}  dmag {-2.5*np.log10(p2[3]/p2[0]):.2f}  (S/N sec ~ {p2[3]/(rms*np.sqrt(4*np.pi*(1.0/0.341/2.355)**2)):.0f})")
