"""
@author: HuijeongJeong

Extract traces of days that were left out of the longitudinal suite2p run
(run_multisession_suite2p.py), using the longitudinal ROIs -- so the added
days get the same cells (same rows) as the days in the run, without
re-running suite2p on all days together.

Why this works:
The added day's *_remapped.hdf5 must come from the SAME remap_roicat.py run
as the longitudinal days (same geometric/nonrigid remap and crop, so same
frame size and coordinates). Then, per plane:

    1. Registration. If the longitudinal run registered the movie
       (ops['run']['do_registration']), each frame of the added day is
       registered to the longitudinal reference image ops['refImg'] with the
       longitudinal registration settings (suite2p register_frames: rigid +
       nonrigid). With smooth_sigma_time = 0 the shifts of a frame depend only
       on that frame and refImg, so this gives the same shifts the
       longitudinal run would have given. Registered frames are converted to
       int16 as suite2p's BinaryFile does before extraction.
    2. Extraction. Cell and neuropil masks from the longitudinal stat.npy and
       ops['extraction'] (create_masks), traces with extract_traces:
           F    = sum over cell pixels of lam * frame      (lam sums to 1)
           Fneu = mean over neuropil pixels of frame
    3. Deconvolution (full runs only, see --max-frames): dF = F -
       neuropil_coefficient * Fneu, baseline removal (dcnv.preprocess with
       ops['dcnv_preprocess']) and OASIS (ops['tau'], ops['fs']). The baseline
       is a sliding window (win_baseline s), so spks of the first / last
       window of a day can differ slightly from a longitudinal run.

QC (every run): is the field of view, and is each ROI's cell, still where the
longitudinal ROIs expect it? Reference = longitudinal ops['meanImg'] (mean of
all registered frames of all longitudinal days). The day's mean image is the
mean of its registered (int16) frames.
    day_r      Pearson r of the day's mean image with the reference inside the
               valid region ops['yrange'] x ops['xrange']
    roi_r      per ROI, Pearson r of the two images in a square patch of
               +-QC_PATCH_HALF px around the ROI center (stat['med']), clipped
               to the frame; NaN if a patch is flat
    day_r_hp, roi_r_hp   the same on high-pass versions of both images
               (suite2p highpass_mean_image, as for meanImgE)
Which ROIs to drop on an added day is decided by qc_added_days.py.
Run --validate on a day that IS in the longitudinal run to see the values of
a tracked day (the reference distribution for a threshold).

Validation (--validate): for a day that IS in the longitudinal run, compare
the re-extracted traces and registration offsets with that day's slice of
the longitudinal F.npy / Fneu.npy / spks.npy / ops offsets. spks are also
compared without the first / last win_baseline s of the day (baseline window
edge). Use --max-frames for a quick check on the first N frames.

Outputs, per plane:
    <longitudinal>/plane{i}/suite2p/plane0/added_days/Day{d}/      (without --validate)
        F.npy, Fneu.npy, spks.npy     float32, ROIs x frames (rows = stat.npy)
        reg_offsets.npy               dict: yoff, xoff, corrXY, yoff1, xoff1, corrXY1
        meanImg.npy                   Ly x Lx, mean registered frame
        qc.npy                        dict: day_r, roi_r (ROIs), day_r_hp, roi_r_hp, qc_patch_half
        source.npy                    dict: h5 file, n frames, longitudinal ops path
    <longitudinal>/plane{i}/suite2p/plane0/added_days/validation/Day{d}/   (--validate)
        meanImg.npy, qc.npy           as above
        comparison.npy                dict: per compared quantity, max_abs_diff, frac_equal, median_r

Run from the command line, e.g.:
    python extract_added_days.py -m HJ_2p_ext_F9 -d 20 -p 0 --validate --max-frames 2000
    python extract_added_days.py -m HJ_2p_ext_F9 -d 21,22 -p 0-2
"""

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from suite2p.extraction import dcnv
from suite2p.extraction.extract import extract_traces
from suite2p.extraction.masks import create_masks
from suite2p.registration.register import register_frames
from suite2p.registration.utils import highpass_mean_image

import functions.load as load
from run_multisession_suite2p import parse_days

nas_root = Path(os.environ["NAS_ROOT"]) / '2p'
H5_KEY = "data"
CHUNK = 1000            # frames read from the h5 file per step (RAM: CHUNK x Ly x Lx x 4 bytes)
QC_PATCH_HALF = 12      # px, half width of the square patch around each ROI center for roi_r
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def longitudinal_plane_dir(mouse_dir, iplane):
    """
    Folder of one plane's longitudinal suite2p output.

    Args:
        mouse_dir (Path): <NAS>/2p/<mouse>.
        iplane (int): physical plane.
    Returns:
        Path: <mouse_dir>/longitudinal/plane{iplane}/suite2p/plane0.
    """
    return mouse_dir / 'longitudinal' / f'plane{iplane}' / 'suite2p' / 'plane0'


def day_h5_file(mouse_dir, day, iplane):
    """
    The remapped movie of one day and plane (written by remap_roicat.py next to
    that day's single-session suite2p binary).

    Args:
        mouse_dir (Path): <NAS>/2p/<mouse>.
        day (int): recording day.
        iplane (int): physical plane.
    Returns:
        str: path of <...>/Day{day}/[TSeries-*/]suite2p/plane{iplane}/data_remapped.hdf5.
    """
    # direct glob of the two layouts load.find_suite2p_files accepts (max_depth=2): its
    # recursive search over every Day folder is very slow on the NAS
    h5s = sorted(str(p) for pattern in (f'Day{day}/suite2p/plane{iplane}/data_remapped.hdf5',
                                        f'Day{day}/*/suite2p/plane{iplane}/data_remapped.hdf5')
                 for p in mouse_dir.glob(pattern))
    if len(h5s) != 1:
        raise ValueError(f"Day{day} plane{iplane}: expected 1 remapped h5 file, found {h5s}")
    return h5s[0]


def day_frame_range(ops, day):
    """
    Frames of one day in the longitudinal (concatenated) traces.

    Args:
        ops (dict): longitudinal ops.npy ('file_list', 'nframes_per_folder').
        day (int): recording day.
    Returns:
        (int, int): first frame and end frame (exclusive).
    """
    days = [load.day_of(f) for f in ops['file_list']]
    if days.count(day) != 1:
        raise ValueError(f"Day{day} appears {days.count(day)} times in the longitudinal file_list {days}")
    k = days.index(day)
    edges = np.r_[0, np.cumsum(ops['nframes_per_folder'])]
    return int(edges[k]), int(edges[k + 1])


def registration_kwargs(reg):
    """
    register_frames() arguments from the longitudinal registration settings.

    Args:
        reg (dict): ops['registration'] of the longitudinal run.
    Returns:
        dict: keyword arguments for suite2p register_frames.
    """
    if reg['smooth_sigma_time'] != 0:
        raise ValueError("smooth_sigma_time > 0: shifts depend on neighbouring frames, "
                         "a day registered alone would not match the longitudinal run")
    if reg['do_bidiphase'] and reg['bidiphase'] == 0:
        raise ValueError("bidiphase was estimated from the longitudinal data; pass it explicitly")
    return dict(batch_size=reg['batch_size'], bidiphase=int(reg['bidiphase']), norm_frames=reg['norm_frames'],
                smooth_sigma=reg['smooth_sigma'], spatial_taper=reg['spatial_taper'],
                block_size=tuple(reg['block_size']), nonrigid=reg['nonrigid'], maxregshift=reg['maxregshift'],
                smooth_sigma_time=reg['smooth_sigma_time'], snr_thresh=reg['snr_thresh'],
                maxregshiftNR=reg['maxregshiftNR'], subpixel=reg['subpixel'])


def to_int16(frames):
    """
    Convert registered frames to int16 the way suite2p's BinaryFile stores them.

    Args:
        frames (ndarray): frames x Ly x Lx, any numeric dtype.
    Returns:
        ndarray: same shape, int16 (values above 2**15 - 2 clipped, then truncated).
    """
    if frames.dtype == np.int16:
        return frames
    return np.minimum(frames, 2 ** 15 - 2).astype(np.int16)


def register_and_extract(h5file, ops, stat, n_frames, chunk, device):
    """
    Register (if the longitudinal run did) and extract one day's traces with the
    longitudinal ROIs, reading the h5 movie in chunks.

    Args:
        h5file (str): the day's remapped movie, dataset H5_KEY (frames x Ly x Lx, int16).
        ops (dict): longitudinal ops.npy.
        stat (ndarray of dict): longitudinal stat.npy.
        n_frames (int): frames to process (from frame 0).
        chunk (int): frames per read.
        device (torch.device): device for registration / extraction.
    Returns:
        dict:
            F, Fneu (ndarray): ROIs x frames, float32, raw fluorescence (a.u.).
            offsets (dict or None): yoff, xoff, corrXY (frames), yoff1, xoff1, corrXY1
                (frames x blocks); None if the longitudinal run did not register.
            meanImg (ndarray): Ly x Lx, float32, mean of the registered int16 frames.
    """
    Ly, Lx = int(ops['Ly']), int(ops['Lx'])
    ext = ops['extraction']
    cell_masks, neuropil_masks = create_masks(
        stat, Ly, Lx, lam_percentile=ext['lam_percentile'], allow_overlap=ext['allow_overlap'],
        neuropil_extract=ext['neuropil_extract'], inner_neuropil_radius=ext['inner_neuropil_radius'],
        min_neuropil_pixels=ext['min_neuropil_pixels'], circular_neuropil=ext['circular_neuropil'])
    do_reg = bool(ops['run']['do_registration'])
    reg_kw = registration_kwargs(ops['registration']) if do_reg else None

    F = np.zeros((len(stat), n_frames), np.float32)
    Fneu = np.zeros((len(stat), n_frames), np.float32)
    offs = []
    img_sum = np.zeros((Ly, Lx), np.float64)
    t0 = time.time()
    with h5py.File(h5file, 'r') as h:
        mov = h[H5_KEY]
        if mov.shape[1:] != (Ly, Lx):
            raise ValueError(f"{h5file}: frame size {mov.shape[1:]} != longitudinal ({Ly}, {Lx}); "
                             "not from the same remap_roicat run?")
        for a in range(0, n_frames, chunk):
            b = min(a + chunk, n_frames)
            frames = np.asarray(mov[a:b])
            if do_reg:
                out = np.empty(frames.shape, np.float32)
                _, _, _, o, _, _, _, _ = register_frames(frames, ops['refImg'], f_align_out=out,
                                                        device=device, **reg_kw)
                offs.append(o)
                frames = to_int16(out)
            img_sum += frames.sum(axis=0, dtype=np.float64)
            F[:, a:b], Fneu[:, a:b] = extract_traces(frames, cell_masks, neuropil_masks,
                                                     batch_size=ext['batch_size'], device=device)
            print(f"    frames {b}/{n_frames} ({time.time() - t0:.0f} s)", flush=True)
    offsets = None
    if do_reg:
        names = ('yoff', 'xoff', 'corrXY', 'yoff1', 'xoff1', 'corrXY1')
        offsets = {n: (np.concatenate([o[i] for o in offs]) if offs[0][i] is not None else None)
                   for i, n in enumerate(names)}
    return {'F': F, 'Fneu': Fneu, 'offsets': offsets, 'meanImg': (img_sum / n_frames).astype(np.float32)}


def pearson_r(a, b):
    """
    Pearson correlation of two images (or patches) of the same shape.

    Args:
        a, b (ndarray): same shape.
    Returns:
        float: r; NaN if either is constant.
    """
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def image_agreement(img, ref, yrange, xrange, stat, patch_half):
    """
    Whole-image and per-ROI-patch Pearson r of two images.

    Args:
        img, ref (ndarray): Ly x Lx images.
        yrange, xrange (sequence of 2 int): region for the whole-image r.
        stat (ndarray of dict): ROIs ('med' = center, (y, x) px).
        patch_half (int): px, half width of the square patch around each ROI center.
    Returns:
        (float, ndarray): whole-image r; per-ROI r (ROIs, float32; patch clipped to
        the frame; NaN if a patch is constant).
    """
    if img.shape != ref.shape:
        raise ValueError(f"image {img.shape} != reference {ref.shape}")
    Ly, Lx = ref.shape
    ys, xs = slice(int(yrange[0]), int(yrange[1])), slice(int(xrange[0]), int(xrange[1]))
    roi_r = np.full(len(stat), np.nan, np.float32)
    for k, s in enumerate(stat):
        y, x = (int(round(v)) for v in s['med'])
        py = slice(max(y - patch_half, 0), min(y + patch_half + 1, Ly))
        px = slice(max(x - patch_half, 0), min(x + patch_half + 1, Lx))
        roi_r[k] = pearson_r(img[py, px], ref[py, px])
    return pearson_r(img[ys, xs], ref[ys, xs]), roi_r


def qc_day(mean_img, ref_img, yrange, xrange, stat, patch_half):
    """
    Field-of-view and per-ROI agreement of a day's mean image with the
    longitudinal mean image, on the plain mean images and on their high-pass
    versions (suite2p highpass_mean_image, as for meanImgE: removes slow
    brightness gradients, keeps cell-sized structure).

    Args:
        mean_img (ndarray): Ly x Lx, the day's mean registered frame.
        ref_img (ndarray): Ly x Lx, longitudinal ops['meanImg'].
        yrange, xrange (sequence of 2 int): valid region of the longitudinal
            registration (ops['yrange'], ops['xrange']).
        stat (ndarray of dict): longitudinal stat.npy ('med' = ROI center, (y, x) px).
        patch_half (int): px, half width of the square patch around each ROI center.
    Returns:
        dict:
            day_r, day_r_hp (float): r of the two images inside yrange x xrange
                (plain / high-pass).
            roi_r, roi_r_hp (ndarray): ROIs, float32, r in each ROI's patch
                (plain / high-pass); NaN if a patch is constant.
            qc_patch_half (int): as passed.
    """
    day_r, roi_r = image_agreement(mean_img, ref_img, yrange, xrange, stat, patch_half)
    hp = [highpass_mean_image(np.asarray(im, np.float32)) for im in (mean_img, ref_img)]
    day_r_hp, roi_r_hp = image_agreement(hp[0], hp[1], yrange, xrange, stat, patch_half)
    return {'day_r': day_r, 'roi_r': roi_r, 'day_r_hp': day_r_hp, 'roi_r_hp': roi_r_hp,
            'qc_patch_half': int(patch_half)}


def print_qc(qc):
    """
    One-line QC summary.

    Args:
        qc (dict): qc_day() output.
    Returns:
        None
    """
    for sfx, name in (('', 'plain    '), ('_hp', 'high-pass')):
        r = qc['roi_r' + sfx]
        q = np.nanquantile(r, [0.01, 0.05, 0.25, 0.5])
        print(f"  QC {name} day_r {qc['day_r' + sfx]:.4f} | roi_r quantiles 1/5/25/50%: "
              + " / ".join(f"{v:.3f}" for v in q)
              + f" | ROIs with r < 0.5: {np.sum(r < 0.5)} / {len(r)}")


def deconvolve(F, Fneu, ops, device):
    """
    Spike deconvolution as in the suite2p pipeline.

    Args:
        F, Fneu (ndarray): ROIs x frames, float32.
        ops (dict): longitudinal ops.npy ('extraction', 'dcnv_preprocess', 'tau', 'fs').
        device (torch.device): device for the baseline step.
    Returns:
        ndarray: ROIs x frames, float32, deconvolved activity (a.u.).
    """
    dF = F.copy() - ops['extraction']['neuropil_coefficient'] * Fneu
    dF = dcnv.preprocess(F=dF, fs=ops['fs'], batch_size=ops['extraction']['batch_size'], device=device,
                         **ops['dcnv_preprocess'])
    return dcnv.oasis(F=dF, batch_size=ops['extraction']['batch_size'], tau=ops['tau'], fs=ops['fs'])


def compare(name, new, ref):
    """
    Print how close re-extracted values are to the longitudinal ones.

    Args:
        name (str): label.
        new, ref (ndarray): same shape (ROIs x frames, or frames [x blocks]).
    Returns:
        dict: max_abs_diff, frac_equal, median_r (per-row Pearson r for 2-D input; NaN for 1-D).
    """
    new, ref = np.asarray(new, np.float64), np.asarray(ref, np.float64)
    if new.shape != ref.shape:
        raise ValueError(f"{name}: shape {new.shape} != {ref.shape}")
    d = np.abs(new - ref)
    r = np.nan
    if new.ndim == 2 and new.shape[1] > 1:
        nc, rc = new - new.mean(1, keepdims=True), ref - ref.mean(1, keepdims=True)
        rr = (nc * rc).sum(1) / np.sqrt((nc ** 2).sum(1) * (rc ** 2).sum(1))
        r = float(np.nanmedian(rr))
    out = {'max_abs_diff': float(d.max()), 'frac_equal': float((d == 0).mean()), 'median_r': r}
    scale = float(np.abs(ref).max())
    print(f"  {name:8s} max |diff| {out['max_abs_diff']:.4g} (max |ref| {scale:.4g})  "
          f"exactly equal {out['frac_equal']:.4f}  median r {r:.6f}")
    return out


def parse_args():
    """
    Command-line arguments.

    Returns:
        argparse.Namespace: mousename, days, planes, validate, max_frames.
    """
    parser = argparse.ArgumentParser(description="Extract added days with the longitudinal ROIs.")
    parser.add_argument("--mousename", "-m", type=str, required=True, help="e.g. HJ_2p_ext_F9")
    parser.add_argument("--days", "-d", type=str, required=True, help='e.g. "21,22" or "20"')
    parser.add_argument("--planes", "-p", type=str, default="0-2", help='e.g. "0-2"')
    parser.add_argument("--validate", action="store_true",
                        help="day is in the longitudinal run: compare with it, save nothing")
    parser.add_argument("--max-frames", type=int, default=None, help="only the first N frames (quick check)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mouse_dir = nas_root / args.mousename
    print(f"device: {DEVICE}")
    for iplane in parse_days(args.planes):
        plane_dir = longitudinal_plane_dir(mouse_dir, iplane)
        ops = np.load(plane_dir / 'ops.npy', allow_pickle=True).item()
        stat = np.load(plane_dir / 'stat.npy', allow_pickle=True)
        for day in parse_days(args.days):
            h5file = day_h5_file(mouse_dir, day, iplane)
            with h5py.File(h5file, 'r') as h:
                n_day = h[H5_KEY].shape[0]
            n = n_day if args.max_frames is None else min(args.max_frames, n_day)
            print(f"\n{args.mousename} plane{iplane} Day{day}: {len(stat)} ROIs, {n}/{n_day} frames, "
                  f"registration {'on' if ops['run']['do_registration'] else 'off'}\n  {h5file}")
            res = register_and_extract(h5file, ops, stat, n, CHUNK, DEVICE)
            full = n == n_day
            spks = deconvolve(res['F'], res['Fneu'], ops, DEVICE) if full else None
            qc = qc_day(res['meanImg'], ops['meanImg'], ops['yrange'], ops['xrange'], stat, QC_PATCH_HALF)
            print_qc(qc)

            if args.validate:
                a, b = day_frame_range(ops, day)
                if b - a != n_day:
                    raise ValueError(f"Day{day}: {n_day} frames in the h5, {b - a} in the longitudinal run")
                sl = slice(a, a + n)
                print(f"  compare with longitudinal frames {a}..{a + n}")
                comparison = {}
                if res['offsets'] is not None:
                    for k in ('yoff', 'xoff', 'yoff1', 'xoff1'):
                        if res['offsets'][k] is not None:
                            comparison[k] = compare(k, res['offsets'][k], np.asarray(ops[k])[sl])
                for k in ('F', 'Fneu'):
                    comparison[k] = compare(k, res[k], np.load(plane_dir / f'{k}.npy', mmap_mode='r')[:, sl])
                if spks is not None:
                    ref = np.load(plane_dir / 'spks.npy', mmap_mode='r')[:, sl]
                    comparison['spks'] = compare('spks', spks, ref)
                    edge = int(round(ops['dcnv_preprocess']['win_baseline'] * ops['fs']))
                    comparison['spks_mid'] = compare('spks_mid', spks[:, edge:-edge], ref[:, edge:-edge])
                out_dir = plane_dir / 'added_days' / 'validation' / f'Day{day}'
                os.makedirs(out_dir, exist_ok=True)
                np.save(out_dir / 'meanImg.npy', res['meanImg'])
                np.save(out_dir / 'qc.npy', qc, allow_pickle=True)
                np.save(out_dir / 'comparison.npy', comparison, allow_pickle=True)
                print(f"  saved {out_dir}")
                continue

            if not full:
                raise ValueError("--max-frames is only for --validate (saved days must be complete)")
            out_dir = plane_dir / 'added_days' / f'Day{day}'
            os.makedirs(out_dir, exist_ok=True)
            np.save(out_dir / 'meanImg.npy', res['meanImg'])
            np.save(out_dir / 'qc.npy', qc, allow_pickle=True)
            np.save(out_dir / 'F.npy', res['F'])
            np.save(out_dir / 'Fneu.npy', res['Fneu'])
            np.save(out_dir / 'spks.npy', spks)
            np.save(out_dir / 'reg_offsets.npy', res['offsets'], allow_pickle=True)
            np.save(out_dir / 'source.npy', {'h5file': h5file, 'n_frames': n_day,
                                             'longitudinal_ops': str(plane_dir / 'ops.npy')}, allow_pickle=True)
            print(f"  saved {out_dir}")
