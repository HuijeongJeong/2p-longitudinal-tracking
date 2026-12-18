"""
FOV alignment check for 2p imaging (Bruker / Prairie View): x, y and z.

Compares today's recording to a reference and reports how far the FOV has
moved, so you can move back to the same FOV.

Reference
  - a single image (e.g. ...-Ch2-16bit-Reference.tif), or
  - a multi-plane tif, e.g. the *_meanproj.tif this script saved on day 0 from
    the 3-plane T-series (one page per plane).

Today
  - a short T-series (any number of planes): mean/max projection per plane, or
  - a Z-stack (Bruker ZSeries folder): every slice is compared, so you also get
    the depth that matches each reference plane best.

For every reference plane x every today plane/slice it finds the x/y shift by
phase cross-correlation (whole image, sub-pixel) and scores the match (Pearson
r after shifting back). It prints the best match per reference plane, saves
the projection as tif, an overlay png (reference = magenta, today = green), and
for a Z-stack a plot of match vs depth.

Z focus without depending on where Z was zeroed
  Day 0 (once): --calibrate with the Day-0 z-stack saves, next to the reference,
  how deep each plane sits relative to the Z focus of the reference T-series
  (a difference inside one session). Every later day, today's z-stack gives
  where each plane is now in today's readout; minus that difference = the Z
  focus to set today. Only same-session differences are used.

Usage (2pimaging conda env)
  python fov_align.py REFERENCE_TIF TODAY_FOLDER_OR_TIF [--proj mean|max] [--ch Ch2] [--out DIR]
                      [--calibrate] [--ref-zfocus Z] [--current-z Z]

Workflow
  Day 0
    python fov_align.py REF0.tif DAY0_TSERIES          -> saves Day0/FOV_alignment/..._Ch2_meanproj.tif (3 planes, Day-0 Z focus stored inside)
    python fov_align.py MEANPROJ.tif DAY0_ZSTACK --calibrate   -> saves ..._meanproj_zcalib.json
  Every session
    python fov_align.py MEANPROJ.tif TODAY_ZSTACK [--current-z Z]  -> Z focus to set + XY shift
    (optional) python fov_align.py MEANPROJ.tif TODAY_TSERIES       -> confirm XY per plane
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import tifffile
from scipy import ndimage
from skimage.registration import phase_cross_correlation
from skimage.transform import resize


# ---------------------------------------------------------------- Bruker xml
def find_bruker_xml(path):
    """Bruker xml for a recording folder, or for a file inside one (References/ included)."""
    d = path if os.path.isdir(path) else os.path.dirname(path)
    for cand in (d, os.path.dirname(d)):
        xmls = [x for x in glob.glob(os.path.join(cand, '*.xml'))
                if 'voltagerecording' not in x.lower()]
        if xmls:
            return xmls[0]
    return None


def read_xml_info(xml_path):
    """um/px, sequence type, and z (um) of each plane in the first cycle. Regex only (no xml parser)."""
    info = {'um': None, 'type': None, 'z': None, 'zfocus': None}
    if xml_path is None:
        return info
    with open(xml_path, 'r', errors='ignore') as f:
        txt = f.read()
    m = re.search(r'key="micronsPerPixel">\s*<IndexedValue index="XAxis" value="([0-9.eE+-]+)"', txt)
    if m:
        info['um'] = float(m.group(1))
    seq = re.search(r'<Sequence ([^>]*)cycle="1"[^>]*>(.*?)</Sequence>', txt, re.S)
    if seq:
        t = re.search(r'type="([^"]*)"', seq.group(0))
        info['type'] = t.group(1) if t else None
        def zblock(text):  # (Z focus motor, Z focus + ETL offset) of the last ZAxis block in text
            blks = re.findall(r'index="ZAxis">(.*?)</SubindexedValues>', text, re.S)
            if not blks:
                return None
            vals = [float(v) for v in re.findall(r'value="([-0-9.eE+]+)"', blks[-1])]
            return (vals[0], sum(vals)) if vals else None
        # Prairie View only writes values that changed: a frame without a ZAxis block keeps the
        # previous one, and the first frame falls back to the global state written before <Sequence>
        last = zblock(txt[:seq.start()])
        zs = []
        for fr in re.findall(r'<Frame .*?</Frame>', seq.group(2), re.S):
            last = zblock(fr) or last
            zs.append(np.nan if last is None else last[1])
            if info['zfocus'] is None and last is not None:
                info['zfocus'] = last[0]  # Z focus (motor) of the first frame, without ETL offset
        if zs and not np.isnan(zs[0]):
            info['z'] = np.array(zs)
    return info


# ---------------------------------------------------------------- loading
def info_from_tif(path):
    """Z info that FOV_align.ijm / this script store in a meanproj.tif ('Info' text), or None."""
    try:
        with tifffile.TiffFile(path) as t:
            txt = (t.imagej_metadata or {}).get('Info', '')
    except Exception:
        return None
    kv = dict(l.strip().split('=', 1) for l in txt.splitlines() if l.startswith('FOVALIGN_') and '=' in l)
    if 'FOVALIGN_um' not in kv:
        return None
    f = lambda v: float(v) if v not in ('', 'NaN') else None
    z = kv.get('FOVALIGN_z', '')
    return {'um': f(kv['FOVALIGN_um']), 'type': None, 'zfocus': f(kv.get('FOVALIGN_zfocus', '')),
            'z': np.array([float(v) for v in z.split(',')]) if z else None}


def info_text(source, info):
    z = ','.join(f'{v:.4f}' for v in info['z']) if info['z'] is not None else ''
    return (f"FOVALIGN_source={source}\nFOVALIGN_um={info['um'] if info['um'] else 'NaN'}\n"
            f"FOVALIGN_zfocus={info['zfocus'] if info['zfocus'] is not None else 'NaN'}\nFOVALIGN_z={z}\n")


def load_reference(path):
    """Return (P, H, W): one page per reference plane."""
    img = tifffile.imread(path, is_ome=False).astype(np.float32)
    return img[None] if img.ndim == 2 else img


def project_today(path, ch, proj):
    """Return (P, H, W) projection over time for each plane, and the number of frames.
    Runs file by file, so 1000s of frames do not need to fit in memory."""
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, f'*_{ch}_*.ome.tif'))) or \
            sorted(glob.glob(os.path.join(path, f'*{ch}*.tif')))
        files = [x for x in files if 'proj' not in os.path.basename(x)]  # skip our own *_meanproj.tif
        if not files:
            sys.exit(f'No tif files with "{ch}" found in {path}')
    else:
        files = [path]
    print(f'Loading {len(files)} file(s) from {path} ...')
    acc, n = None, 0
    for f in files:
        a = tifffile.imread(f, is_ome=False).astype(np.float32)
        a = a[None] if a.ndim == 2 else a           # (planes, H, W) for one cycle / file
        if acc is None:
            acc = a.copy()
        elif proj == 'mean':
            acc += a
        else:
            np.maximum(acc, a, out=acc)
        n += 1
    if proj == 'mean':
        acc /= n
    return acc, n


# ---------------------------------------------------------------- matching
def norm(img):
    """Remove slow background and normalize, so brightness differences do not matter."""
    img = img - ndimage.gaussian_filter(img, 20)
    return (img - img.mean()) / (img.std() + 1e-6)


def match(ref_n, mov_n, margin=40):
    """shift (dy, dx) that moves mov onto ref, and Pearson r after shifting."""
    shift, _, _ = phase_cross_correlation(ref_n, mov_n, upsample_factor=10, normalization=None)
    aligned = ndimage.shift(mov_n, shift, order=1)
    m = margin + int(np.ceil(np.abs(shift).max()))
    if 2 * m >= min(ref_n.shape) - 20:
        return shift, 0.0
    r = np.corrcoef(ref_n[m:-m, m:-m].ravel(), aligned[m:-m, m:-m].ravel())[0, 1]
    return shift, r


def peak_subsample(z, r, i):
    """Parabolic refinement of the best z from the r values around index i."""
    if 0 < i < len(r) - 1:
        den = r[i - 1] - 2 * r[i] + r[i + 1]
        if den < 0:
            off = 0.5 * (r[i - 1] - r[i + 1]) / den
            return z[i] + off * (z[i + 1] - z[i - 1]) / 2
    return z[i]


def to_uint16(img):
    lo, hi = img.min(), img.max()
    return np.clip((img - lo) / (hi - lo + 1e-6) * 65535, 0, 65535).astype(np.uint16)


def to_unit(img):
    lo, hi = np.percentile(img, [1, 99.7])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('reference')
    ap.add_argument('today', help='Bruker T-series / Z-series folder, or a tif stack')
    ap.add_argument('--proj', choices=['mean', 'max'], default='mean')
    ap.add_argument('--ch', default='Ch2')
    ap.add_argument('--out', default=None, help='output folder (default: today folder)')
    ap.add_argument('--calibrate', action='store_true',
                    help='Day 0 only: TODAY is the z-stack taken in the same session as the reference '
                         'T-series. Saves where each plane sits relative to the Z focus (<ref>_zcalib.json).')
    ap.add_argument('--ref-zfocus', type=float, default=None,
                    help='Z focus of the reference T-series, if its Bruker xml is not next to the reference')
    ap.add_argument('--current-z', type=float, default=None,
                    help='Z focus shown on the microscope now, to also print how far to move')
    args = ap.parse_args()

    ref = load_reference(args.reference)
    ref_info = info_from_tif(args.reference) or read_xml_info(find_bruker_xml(args.reference))
    today_info = read_xml_info(find_bruker_xml(args.today))
    is_zstack = bool(today_info['type']) and today_info['type'].startswith('ZSeries')

    today, n_frames = project_today(args.today, args.ch, args.proj)
    n_ref, n_today = ref.shape[0], today.shape[0]
    H, W = ref.shape[1:]
    kind = 'z-stack' if is_zstack else 'T-series'
    print(f'Reference: {n_ref} plane(s), {W}x{H} px')
    print(f'Today ({kind}): {n_today} plane(s)/slice(s), {n_frames} file(s), {today.shape[2]}x{today.shape[1]} px')

    um_ref, um_today = ref_info['um'], today_info['um']
    if um_ref and um_today and abs(um_ref - um_today) / um_ref > 0.01:
        print(f'WARNING: pixel size differs (ref {um_ref:.3f}, today {um_today:.3f} um/px). '
              'Check zoom; shifts assume the same zoom.')
    um = um_ref or um_today

    if today.shape[1:] != ref.shape[1:]:
        today = np.stack([resize(p, (H, W), order=1, preserve_range=True, anti_aliasing=True) for p in today])

    # z labels (um) for reference planes and today's planes/slices, when the xml has them
    z_ref = ref_info['z'] if ref_info['z'] is not None and len(ref_info['z']) == n_ref else None
    z_today = today_info['z'] if today_info['z'] is not None and len(today_info['z']) == n_today else None

    # outputs go to <folder above today's recording>/FOV_alignment/, e.g. Day0/FOV_alignment/
    rec_dir = os.path.normpath(args.today if os.path.isdir(args.today) else os.path.dirname(args.today))
    out_dir = args.out or os.path.join(os.path.dirname(rec_dir), 'FOV_alignment')
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(os.path.normpath(args.today)).replace('.ome.tif', '').replace('.tif', '')
    if not is_zstack:  # z-stack slices are already saved by Prairie View
        out_tif = os.path.join(out_dir, f'{base}_{args.ch}_{args.proj}proj.tif')
        tifffile.imwrite(out_tif, to_uint16(today) if n_today > 1 else to_uint16(today[0]), imagej=True,
                         metadata={'Info': info_text(rec_dir, today_info)})
        print(f'Saved {args.proj} projection: {out_tif}')

    # all reference planes x all today planes
    ref_n = [norm(p) for p in ref]
    today_n = [norm(p) for p in today]
    R = np.zeros((n_ref, n_today))
    SH = np.zeros((n_ref, n_today, 2))
    for i in range(n_ref):
        for j in range(n_today):
            SH[i, j], R[i, j] = match(ref_n[i], today_n[j])

    def zlab(z, k):
        return f'{z[k]:.1f} um' if z is not None else f'#{k + 1}'

    zfocus_ref = args.ref_zfocus if args.ref_zfocus is not None else ref_info['zfocus']
    etl_ref = (z_ref - ref_info['zfocus']) if (z_ref is not None and ref_info['zfocus'] is not None) else None

    def rlab(i):  # reference plane label; no absolute depth (that depends on where Z was zeroed)
        return f'plane {i + 1}' + (f' (ETL {etl_ref[i]:+.0f})' if etl_ref is not None else '')

    # z-stack: smooth match-vs-depth over 3 slices so a single odd slice cannot win
    Rs = ndimage.uniform_filter1d(R, 3, axis=1, mode='nearest') if is_zstack else R
    print()
    best_j, zbest = [], np.full(n_ref, np.nan)
    for i in range(n_ref):
        j = int(np.argmax(Rs[i]))
        best_j.append(j)
        dy, dx = -SH[i, j]  # where reference features sit in today's image
        if is_zstack:
            line = f'Ref {rlab(i)}: best match in today\'s z-stack at slice {j + 1}'
            if z_today is not None:
                zbest[i] = peak_subsample(z_today, Rs[i], j)
                line += f', Z = {zbest[i]:.1f} um (today\'s readout)'
        else:
            line = f'Ref {rlab(i)}: best match today plane {j + 1}'
        line += f'\n    r = {R[i, j]:.3f},  dx = {dx:+.1f} px, dy = {dy:+.1f} px'
        if um:
            line += f'  (= {dx * um:+.1f} um, {dy * um:+.1f} um)'
        if R[i, j] < 0.3:
            line += '\n    WARNING: weak match (r < 0.3): FOV too far off, other depth, or other spot.'
        print(line)
    print('\nSign: a cell at (x, y) in the reference is at (x+dx, y+dy) today (+x right, +y down).')

    # ---- Z focus: only differences within one session are used, so Z zeroing does not matter
    calib_path = os.path.splitext(args.reference)[0] + '_zcalib.json'
    if is_zstack and z_today is not None:
        import json
        good = R[np.arange(n_ref), best_j] >= 0.3
        if args.calibrate:
            if zfocus_ref is None:
                sys.exit('Need the Z focus of the reference T-series: put its Bruker xml next to the '
                         'reference or pass --ref-zfocus.')
            rel = zbest - zfocus_ref
            with open(calib_path, 'w') as f:
                json.dump({'plane_depth_rel_to_zfocus_um': [round(float(v), 2) for v in rel],
                           'match_r': [round(float(R[i, best_j[i]]), 3) for i in range(n_ref)],
                           'day0_zfocus': zfocus_ref, 'day0_zstack': os.path.abspath(args.today)}, f, indent=1)
            print('\nCALIBRATION (Day 0): depth of each plane relative to the Z focus')
            for i in range(n_ref):
                print(f'  {rlab(i)}: {rel[i]:+.1f} um' + ('' if good[i] else '   (weak match)'))
            print(f'Saved: {calib_path}')
        elif os.path.exists(calib_path):
            with open(calib_path) as f:
                rel = np.array(json.load(f)['plane_depth_rel_to_zfocus_um'])
            implied = zbest - rel  # Z focus that puts each plane back where it was on day 0
            use = good if good.any() else np.ones(n_ref, bool)
            target = float(np.median(implied[use]))
            print('\nZ FOCUS that puts each Day-0 plane back (today\'s readout):')
            for i in range(n_ref):
                print(f'  {rlab(i)}: {implied[i]:.1f} um' + ('' if good[i] else '   (weak match, not used)'))
            spread = np.ptp(implied[use]) if use.sum() > 1 else 0.0
            print(f'==> Set Z focus to {target:.1f} um (median; planes agree within {spread:.1f} um).')
            if args.current_z is not None:
                print(f'    From {args.current_z:.1f} um that is a move of {target - args.current_z:+.1f} um.')
            if spread > 10:
                print('    NOTE: planes disagree by >10 um (tilt, ETL change, or a bad match). Check the plot.')
            dxy = np.array([-SH[i, best_j[i]] for i in range(n_ref) if use[i]])
            dy, dx = np.median(dxy, axis=0)
            print(f'==> XY: today is offset by dx = {dx:+.1f} px, dy = {dy:+.1f} px'
                  + (f'  (= {dx * um:+.1f} um, {dy * um:+.1f} um)' if um else '') + ' from Day 0.')
        else:
            print(f'\nNo Z calibration found ({calib_path}).\nRun once with the Day-0 z-stack: '
                  'python fov_align.py REF DAY0_ZSTACK --calibrate')
    if not is_zstack and n_today > 1 and n_ref == 1:
        print('(Reference has 1 plane; the table above picks which of today\'s planes looks most like it.)')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        ncol = 3 if is_zstack else 2
        fig, axs = plt.subplots(n_ref, ncol, figsize=(5 * ncol, 5 * n_ref), squeeze=False)
        for i in range(n_ref):
            j = best_j[i]
            a = to_unit(ref[i])
            before = np.dstack([a, to_unit(today[j]), a])
            after = np.dstack([a, to_unit(ndimage.shift(today[j], SH[i, j], order=1)), a])
            dy, dx = -SH[i, j]
            axs[i, 0].imshow(before)
            axs[i, 0].set_title(f'ref {rlab(i)} vs today {zlab(z_today, j)}\n'
                                f'before (ref=magenta, today=green) dx={dx:+.1f} dy={dy:+.1f}px')
            axs[i, 1].imshow(after)
            axs[i, 1].set_title(f'after shifting today back (r={R[i, j]:.2f})')
            axs[i, 0].axis('off'); axs[i, 1].axis('off')
            if is_zstack:
                x = z_today if z_today is not None else np.arange(n_today) + 1
                axs[i, 2].plot(x, R[i], '.-', alpha=0.4); axs[i, 2].plot(x, Rs[i], '-')
                axs[i, 2].axvline(zbest[i] if z_today is not None else x[j], color='r', lw=0.8)
                axs[i, 2].set_xlabel('today z (um)' if z_today is not None else 'slice')
                axs[i, 2].set_ylabel('match r')
                axs[i, 2].set_title(f'match vs depth, ref {rlab(i)}')
        fig.tight_layout()
        out_png = os.path.join(out_dir, f'{base}_fov_overlay.png')
        fig.savefig(out_png, dpi=80)
        print(f'Saved overlay: {out_png}')
    except ImportError:
        pass


if __name__ == '__main__':
    main()
