"""
@author: HuijeongJeong

Decide which longitudinal ROIs are usable on days added with
extract_added_days.py: is each ROI's cell still visible where the ROI is?

Inputs (written by extract_added_days.py, per plane under
<longitudinal>/plane{i}/suite2p/plane0/added_days/):
    validation/Day{d}/meanImg.npy   tracked days (in the longitudinal run): the
                                    reference day and the null days
    Day{d}/meanImg.npy              added days
    Day{d}/reg_offsets.npy          registration offsets of the added days

Measure (extract_added_days.qc_day): per ROI, Pearson r between a day's mean
image and the longitudinal mean image (ops['meanImg']) in a +-QC_PATCH_HALF px
patch around the ROI center -- on the plain images (roi_r) and on high-pass
versions (roi_r_hp). Whole-image r in the valid region: day_r, day_r_hp.

Decision, per plane:
    delta_r(ROI, day) = roi_r(day) - roi_r(ref_day)       (each ROI vs itself)
    null    = delta_r of the null days (tracked days, cells known to be there),
              pooled over ROIs and null days
    threshold = alpha quantile of the null (ALPHA = 0.01: about 1% of ROIs whose
              cell IS there are dropped)
    image   = plain or high-pass, whichever null has the threshold closer to 0
              (narrower lower tail, i.e. the more sensitive test at the same alpha)
    keep(ROI, added day) = delta_r >= threshold on the chosen image; ROIs with a
              NaN r (flat patch) are not kept
Day level (reported, not used to drop): the added day's day_r (chosen image)
against the range of the tracked days, and its largest rigid registration
shift against the longitudinal maximum (maxregshift x min(Ly, Lx)).

Outputs (per plane, under added_days/):
    Day{d}/qc_keep.npy     dict: keep (ROIs, bool), delta_r (ROIs), roi_r (ROIs),
                           image ('plain' / 'hp'), threshold, alpha, ref_day,
                           null_days, day_r, day_r_tracked (min, max), max_shift_px
    qc_summary.png         null vs added-day delta_r (both images), and the
                           mean-image patches of up to N_EXAMPLES dropped ROIs
Printed: per plane and added day, the chosen image, threshold, and kept ROIs.

Run, e.g.:
    python qc_added_days.py -m HJ_2p_ext_F9 -p 0-2 --ref-day 20 --null-days 18,19 --added-days 21,22
"""

import argparse
import os
from pathlib import Path

import matplotlib
import numpy as np

import extract_added_days as ead
from run_multisession_suite2p import parse_days

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

# settings
ALPHA = 0.01            # lower-tail quantile of the null delta_r used as the drop threshold
N_EXAMPLES = 12         # dropped ROIs shown in the figure (lowest delta_r first)


def load_day_qc(path, ops, stat):
    """
    QC of one day from its saved mean image.

    Args:
        path (Path): folder with meanImg.npy.
        ops (dict): longitudinal ops.npy.
        stat (ndarray of dict): longitudinal stat.npy.
    Returns:
        (dict, ndarray): extract_added_days.qc_day() output; the mean image (Ly x Lx).
    """
    mean_img = np.load(path / 'meanImg.npy')
    qc = ead.qc_day(mean_img, ops['meanImg'], ops['yrange'], ops['xrange'], stat, ead.QC_PATCH_HALF)
    return qc, mean_img


def null_threshold(ref_r, null_rs, alpha):
    """
    Null distribution of the change of a ROI's r between tracked days, and its
    lower-tail threshold.

    Args:
        ref_r (ndarray): ROIs, r on the reference day.
        null_rs (list of ndarray): ROIs, r on each null day.
        alpha (float): lower-tail quantile.
    Returns:
        (ndarray, float): pooled null delta_r (ROIs x null days, flattened, NaN removed);
        its alpha quantile.
    """
    if not null_rs:
        raise ValueError("need at least one null day")
    null = np.concatenate([r - ref_r for r in null_rs])
    null = null[np.isfinite(null)]
    return null, float(np.quantile(null, alpha))


def max_rigid_shift(offsets_path):
    """
    Largest rigid registration shift of a day.

    Args:
        offsets_path (Path): reg_offsets.npy (dict with yoff, xoff; frames).
    Returns:
        float: px, max over frames of max(|yoff|, |xoff|); NaN if the file is missing.
    """
    if not offsets_path.exists():
        return np.nan
    o = np.load(offsets_path, allow_pickle=True).item()
    return float(max(np.abs(o['yoff']).max(), np.abs(o['xoff']).max()))


def plane_decision(qcs, ref_day, null_days, added_days, alpha):
    """
    Keep / drop decision of every ROI on every added day of one plane.

    Args:
        qcs (dict): {day: qc_day() output} for the reference, null and added days.
        ref_day (int), null_days (list of int), added_days (list of int).
        alpha (float): lower-tail quantile of the null delta_r.
    Returns:
        dict:
            image (str): 'plain' or 'hp', the image with the threshold closer to 0.
            null (dict): {'plain'/'hp': pooled null delta_r}.
            threshold (dict): {'plain'/'hp': threshold}.
            added (dict): {day: {'delta_r', 'roi_r', 'keep'}} on the chosen image
                (delta_r / roi_r: ROIs, float; keep: ROIs, bool).
    """
    null, thr = {}, {}
    for img, key in (('plain', 'roi_r'), ('hp', 'roi_r_hp')):
        null[img], thr[img] = null_threshold(qcs[ref_day][key], [qcs[d][key] for d in null_days], alpha)
    image = 'plain' if abs(thr['plain']) <= abs(thr['hp']) else 'hp'
    key = 'roi_r' if image == 'plain' else 'roi_r_hp'
    added = {}
    for d in added_days:
        delta = qcs[d][key] - qcs[ref_day][key]
        added[d] = {'delta_r': delta, 'roi_r': qcs[d][key], 'keep': np.isfinite(delta) & (delta >= thr[image])}
    return {'image': image, 'null': null, 'threshold': thr, 'added': added}


def patch(img, center, half):
    """
    Square patch of an image around a point, clipped to the frame.

    Args:
        img (ndarray): Ly x Lx.
        center (sequence of 2 float): (y, x) px.
        half (int): px, half width.
    Returns:
        ndarray: the patch.
    """
    y, x = (int(round(v)) for v in center)
    return img[max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1]


def plot_plane(dec, qcs, imgs, stat, ref_day, added_days, title, n_examples, half):
    """
    Null vs added-day delta_r histograms and the patches of the worst dropped ROIs.

    Args:
        dec (dict): plane_decision() output.
        qcs (dict): {day: qc_day() output}.
        imgs (dict): {day: mean image (Ly x Lx)}.
        stat (ndarray of dict): ROIs ('med').
        ref_day (int), added_days (list of int).
        title (str): figure title.
        n_examples (int): dropped ROIs to show.
        half (int): px, patch half width.
    Returns:
        matplotlib.figure.Figure
    """
    drops = [(d, k) for d in added_days for k in np.nonzero(~dec['added'][d]['keep'])[0]]
    drops = sorted(drops, key=lambda dk: np.nan_to_num(dec['added'][dk[0]]['delta_r'][dk[1]], nan=-9))[:n_examples]
    ncol = max(len(drops), 1)
    fig = plt.figure(figsize=(max(10, 1.3 * ncol), 7.5))
    gs = fig.add_gridspec(3, ncol, height_ratios=[2.2, 1, 1])
    for j, (img, key) in enumerate((('plain', 'roi_r'), ('hp', 'roi_r_hp'))):
        ax = fig.add_subplot(gs[0, :ncol // 2] if ncol > 1 and j == 0 else
                             gs[0, ncol // 2:] if ncol > 1 else gs[0, 0])
        bins = np.linspace(-1.5, 1, 101)
        ax.hist(dec['null'][img], bins, density=True, histtype='step', color='k', label='null (tracked days)')
        for d in added_days:
            delta = qcs[d][key] - qcs[ref_day][key]
            ax.hist(delta[np.isfinite(delta)], bins, density=True, histtype='step', label=f'Day{d}')
        ax.axvline(dec['threshold'][img], color='r', ls='--', label=f"threshold {dec['threshold'][img]:.3f}")
        ax.set_xlabel(f'delta r vs Day{ref_day} ({img}' + (', used)' if img == dec['image'] else ')'))
        ax.set_ylabel('density')
        ax.legend(fontsize=7, frameon=False)
    for i, (d, k) in enumerate(drops):
        for row, day in ((1, ref_day), (2, d)):
            ax = fig.add_subplot(gs[row, i])
            ax.imshow(patch(imgs[day], stat[k]['med'], half), cmap='gray')
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 1:
                ax.set_title(f"ROI {k}\nDay{d} dr {dec['added'][d]['delta_r'][k]:.2f}", fontsize=7)
            if i == 0:
                ax.set_ylabel(f'Day{day}', fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def parse_args():
    """
    Command-line arguments.

    Returns:
        argparse.Namespace: mousename, planes, ref_day, null_days, added_days.
    """
    parser = argparse.ArgumentParser(description="QC decision for days added with extract_added_days.py.")
    parser.add_argument("--mousename", "-m", type=str, required=True)
    parser.add_argument("--planes", "-p", type=str, default="0-2")
    parser.add_argument("--ref-day", type=int, required=True, help="tracked day each ROI is compared with")
    parser.add_argument("--null-days", type=str, required=True, help='tracked days for the null, e.g. "18,19"')
    parser.add_argument("--added-days", type=str, required=True, help='e.g. "21,22"')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mouse_dir = ead.nas_root / args.mousename
    null_days, added_days = parse_days(args.null_days), parse_days(args.added_days)
    for iplane in parse_days(args.planes):
        plane_dir = ead.longitudinal_plane_dir(mouse_dir, iplane)
        add_dir = plane_dir / 'added_days'
        ops = np.load(plane_dir / 'ops.npy', allow_pickle=True).item()
        stat = np.load(plane_dir / 'stat.npy', allow_pickle=True)
        qcs, imgs = {}, {}
        for d in [args.ref_day] + null_days:
            qcs[d], imgs[d] = load_day_qc(add_dir / 'validation' / f'Day{d}', ops, stat)
        for d in added_days:
            qcs[d], imgs[d] = load_day_qc(add_dir / f'Day{d}', ops, stat)

        dec = plane_decision(qcs, args.ref_day, null_days, added_days, ALPHA)
        img = dec['image']
        dkey = 'day_r' if img == 'plain' else 'day_r_hp'
        tracked = [qcs[d][dkey] for d in [args.ref_day] + null_days]
        max_allowed = ops['registration']['maxregshift'] * min(ops['Ly'], ops['Lx'])
        print(f"\n{args.mousename} plane{iplane}: {len(stat)} ROIs | thresholds plain {dec['threshold']['plain']:.3f}, "
              f"high-pass {dec['threshold']['hp']:.3f} -> using {img} | tracked day_r {min(tracked):.4f}-{max(tracked):.4f}")
        for d in added_days:
            a = dec['added'][d]
            shift = max_rigid_shift(add_dir / f'Day{d}' / 'reg_offsets.npy')
            flag = '' if qcs[d][dkey] >= min(tracked) else '  <-- day_r below tracked range'
            print(f"  Day{d}: day_r {qcs[d][dkey]:.4f}{flag} | max rigid shift {shift:.0f} px "
                  f"(limit {max_allowed:.0f}) | kept {a['keep'].sum()} / {len(stat)} ROIs "
                  f"(dropped {np.sum(~a['keep'])})")
            np.save(add_dir / f'Day{d}' / 'qc_keep.npy',
                    {'keep': a['keep'], 'delta_r': a['delta_r'], 'roi_r': a['roi_r'], 'image': img,
                     'threshold': dec['threshold'][img], 'alpha': ALPHA, 'ref_day': args.ref_day,
                     'null_days': null_days, 'day_r': qcs[d][dkey], 'day_r_tracked': (min(tracked), max(tracked)),
                     'max_shift_px': shift}, allow_pickle=True)
        both = np.logical_and.reduce([dec['added'][d]['keep'] for d in added_days])
        print(f"  kept on all added days: {both.sum()} / {len(stat)}")
        fig = plot_plane(dec, qcs, imgs, stat, args.ref_day, added_days,
                         f'{args.mousename} plane{iplane}: dropped ROIs (top: Day{args.ref_day}, bottom: added day)',
                         N_EXAMPLES, ead.QC_PATCH_HALF)
        fig.savefig(add_dir / 'qc_summary.png', dpi=150)
        plt.close(fig)
        print(f"  saved {add_dir / 'qc_summary.png'}")
