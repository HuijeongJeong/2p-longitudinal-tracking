"""
@author: HuijeongJeong

Remap multiple sessions using output from individual-session suite2p results.

Each session (day) is independently registered and segmented by suite2p first.
This script aligns the FOV across sessions and remaps each session's
registered binary movie into a common coordinate frame, enabling a single
longitudinal suite2p run across sessions without re-registering the raw
movies (see run_multisession_suite2p.py).

Why this step exists:
Suite2p's own registration (rigid + optional nonrigid) corrects translational
and local non-uniform shifts, but not rotation -- and small rotational drift
across days (e.g. from re-mounting the animal) is common. This script's
geometric alignment step corrects that before suite2p sees the data.

NOTE on the geometric constraint:
This script uses constraint='euclidean' (rotation + translation only), NOT
affine. Affine was tried first and produced a visibly squashed/sheared FOV on
at least one session, because it is free to introduce scale and shear in order
to force a match. All sessions were verified to have identical um_per_pixel
(1.769) and identical frame size (512x512), so no scaling is expected or
wanted. If a future dataset genuinely has a zoom change across days, use
'similarity' (uniform scale allowed, no shear) rather than 'affine'.

Aligning first also lets ROI detection run once on the combined,
pre-aligned multi-session movie, rather than per session followed by
cross-session ROI matching. Joint detection is more robust: it can pick up
cells that are dim in some sessions but clear in others, instead of requiring
independent detection in every session.

Pipeline, per imaging plane (looped over `iplane`):

    1. Load FOVs
       Load each session's suite2p output (stat.npy, ops.npy) for this plane
       via `load.filter_suite2p_files`, and read the pixel size (um/pixel)
       from the acquisition XML.

    2. Augment FOVs
       Build a roicat Data_suite2p object (one FOV image + ROI footprints per
       session), then augment each FOV by blending in the ROI footprints and
       applying CLAHE contrast enhancement (`aligner.augment_FOV_images`).
       This produces higher-contrast images that are easier to align than the
       raw mean-intensity FOVs alone.

    3. Geometric (rigid) alignment
       Fit a single global euclidean transform per session that brings each
       augmented FOV into alignment with a template session
       (`aligner.fit_geometric`), then apply it (`transform_images_geometric`).
       This corrects for whole-FOV shift and rotation drift across days
       (e.g. from re-mounting the animal).

    4. Non-rigid alignment
       Fit a dense, pixel-wise warp field on top of the geometric alignment
       to correct for local, non-uniform distortion that a single global
       transform can't capture (e.g. localized tissue drift)
       (`aligner.fit_nonrigid`), then apply it (`transform_images_nonrigid`).
       The nonrigid remap field is composed with the geometric one, so this
       step is applied directly to the original augmented FOVs in one warp.

    5. Crop to common valid region
       After warping, each session's FOV has some border pixels that are
       undefined (mapped from outside the original frame). `crop_FOVs` finds
       the largest rectangular region that is valid across (at least
       `threshold` fraction of) all sessions, so every session can be cropped
       to the same shared field of view.

    6. Save alignment metadata
       Save the aligner's fitted parameters, the suite2p data object's
       parameters, and the crop bounds to `dir_output`, for provenance and
       for re-applying the same transform later if needed.

    7. Remap binaries to HDF5
       Apply the same geometric+nonrigid remap and crop to each session's
       registered binary movie (not raw binary), and write the
       result out as a cropped, aligned .h5 file. Downstream, `run_multisession_suite2p.py` reads these
       remapped .h5 files directly and can skip its own registration step,
       since the movies are already registered within each session and remapped across sessions.
"""

import os
import re
from pathlib import Path
from datetime import date

import numpy as np
import matplotlib.pyplot as plt

import roicat
from roicat.util import get_default_parameters
from roicat.helpers import prepare_params

import functions.config as config
import functions.load as load
import functions.roicat_utils as roicat_utils


# =====================================================================
# Parameters
# =====================================================================
## start from roicat's own defaults, then apply config.py customizations
params = prepare_params(
    params=config.custom_alignment_overrides(),
    defaults=get_default_parameters(pipeline='tracking'),
    verbose=True,  # prints exactly what got overridden vs. defaulted
)

## ---- fit_geometric overrides -------------------------------------------
## NOTE: `fg` is a *reference* into params, not a copy. Mutating fg['key']
## mutates params['alignment']['fit_geometric'] too, so the fit_geometric()
## call further down picks these up automatically. (Rebinding `fg = {...}`
## would break that link -- only ever assign into fg, never reassign fg.)
## These override config.py, which is left untouched.
#fg = params['alignment']['fit_geometric']
#
#fg['constraint'] = 'euclidean'       # rotation + translation only -> no squashing.
#                                      # config.py leaves this at roicat's 'affine',
#                                      # which produced a squashed FOV.
# fg['method'] = 'RoMa'                # overrides config.py's 'DISK_LightGlue'.
#                                      # LightGlue is a sparse keypoint matcher and
#                                      # returned len(kptsA)=0 on some sessions ->
#                                      # "RuntimeError: Euclidean (rigid) fit failed".
#                                      # RoMa is dense, so it degrades gracefully
#                                      # instead of hard-failing. Slower on CPU.
# fg['kwargs_method']['RoMa'] = {
#     'model_type': 'outdoor',
#     'n_points': 10000,               # lower to 5000 if CPU/RAM is a problem
#     'batch_size': 1000,              # lower to 500 if CPU/RAM is a problem
# }
# fg['template_method'] = 'image'      # register every session directly to the
#                                      # template. 'sequential' chains neighbour-to-
#                                      # neighbour warps, so one bad link poisons
#                                      # every session downstream of it.
# fg['template'] = 11                  # int = session index (float = fraction).
#                                      # Default 0.5 put the template early in the
#                                      # series and the later sessions scored poorly;
#                                      # a later template sits closer to both halves.
#                                      # <-- TUNE THIS FIRST if alignment is poor.
# fg['mask_borders'] = [10, 10, 10, 10]   # ignore meanImgE edge artifacts, which
#                                         # attract false matches
# fg['kwargs_RANSAC'] = {
#     'inl_thresh': 3.0,
#     'max_iter': 1000,                # roicat default 100 is low
#     'confidence': 0.99,
# }

## ---- initialization overrides ------------------------------------------
## These control how roicat *judges* whether a session aligned, and what it
## does about failures -- they don't change registration quality directly.
# ini = params['alignment']['initialization']
#
# ini['all_to_all'] = False    # match all pairs, so a session that won't align to
#                             # the template can still be reached via another
#                             # session. O(N^2) and slow on CPU -- set False to
#                             # speed up a quick test run.
# ini['z_threshold'] = 4.0    # roicat default; config.py lowers it to 3.0, which
#                             # passed sessions that were visibly misaligned
# ini['radius_in'] = 4.0      # roicat default; config.py's 7.0 um is larger than a
#                             # cell, so clearly-offset sessions counted as aligned

# params['alignment']['fit_nonrigid']['method'] = 'OpticalFlowFarneback'
# params['alignment']['fit_nonrigid']['kwargs_method']['OpticalFlowFarneback'] = {
#     'pyr_scale': 0.7,
#     'levels': 3,
#     'winsize': 512,
#     'iterations': 10,
#     'poly_n': 7,
#     'poly_sigma': 1.5,
# }

# ## sanity-check what actually made it into params
# print('\n--- effective fit_geometric ---')
# for k in ['method', 'constraint', 'template_method', 'template', 'mask_borders']:
#     print(f'  {k}: {fg[k]}')
# print(f'  kwargs_method[{fg["method"]}]: {fg["kwargs_method"][fg["method"]]}')
# print(f'--- effective initialization ---\n  {ini}\n')
#

# =====================================================================
# Target animal & days
# =====================================================================
mousename = 'OR_OFC_assembly_C1_M1'
days = list(range(27)) + [28]
#days = [12,13,14,15,16,17]
## Sessions to drop entirely, by Day folder name.
## Day14 and Day18 could not be aligned to ANY other session: roicat tried the
## template, then every failed session as template, then a dense all-vs-all
## search, and still reported "Could not find a path to alignment". Excluding
## by folder name rather than by index because the index of a given Day shifts
## whenever a Day contributes a different number of TSeries (e.g. Day3).
days_exclude = []

nas_root = Path(os.environ["NAS_ROOT"])
onedrive_root = Path(os.environ["ONEDRIVE_ROOT"])
formatted_date = date.today().strftime("%Y%m%d")
dir_suite2p = nas_root / '2p' / mousename

Device = roicat.helpers.set_device(use_GPU=False)
SEED = roicat.util.set_random_seed(seed=None, deterministic=False)


def drop_sessions(paths_stat, paths_ops, paths_bin, day_names):
    """Drop sessions whose path contains any of `day_names` as a full path component."""
    if not day_names:
        return paths_stat, paths_ops, paths_bin
    pattern = re.compile(r'[\\/](' + '|'.join(map(re.escape, day_names)) + r')[\\/]')
    keep = [i for i, p in enumerate(paths_stat) if not pattern.search(str(p))]
    dropped = [str(paths_stat[i]) for i in range(len(paths_stat)) if i not in keep]
    for d in dropped:
        print(f'  DROPPED: {d}')
    return ([paths_stat[i] for i in keep],
            [paths_ops[i] for i in keep],
            [paths_bin[i] for i in keep])


def corr_report(ims, template_idx, label=''):
    """
    Correlation of each registered FOV against the template, ignoring the outer
    20% (which is dominated by warp border artifacts). Use this to compare
    parameter settings numerically instead of eyeballing every preview.
    Higher = better. Look for sessions that sit well below the rest.
    """
    ims = [np.asarray(x, dtype=np.float32) for x in ims]
    H, W = ims[0].shape
    m = int(0.2 * min(H, W))
    c = [np.nan_to_num(im[m:H - m, m:W - m]).ravel() for im in ims]
    r = [np.corrcoef(c[i], c[template_idx])[0, 1] for i in range(len(c))]
    print(f'\n--- corr vs template (idx {template_idx}) {label} ---')
    for i, v in enumerate(r):
        flag = '  <-- TEMPLATE' if i == template_idx else ('  <-- LOW' if v < 0.5 else '')
        print(f'  idx {i:2d}: {v:.3f}{flag}')
    others = [v for i, v in enumerate(r) if i != template_idx]
    print(f'  mean (excl. template): {np.nanmean(others):.3f}')
    return r


# =====================================================================
# Main loop
# =====================================================================
for iplane in range(1,3):
    print(f'\n{"=" * 60}\nPLANE {iplane}\n{"=" * 60}')

    # load suite2p fov
    paths_stat, paths_ops, paths_bin = load.filter_suite2p_files(dir_suite2p, days, iplane)
    paths_stat, paths_ops, paths_bin = drop_sessions(paths_stat, paths_ops, paths_bin, days_exclude)
    print(f'  using {len(paths_stat)} sessions')
    for i, p in enumerate(paths_stat):
        print(f'    idx {i:2d}: {p}')

    xmlfile = load.find_xmlfile(paths_stat[0])
    um_per_pixel = roicat_utils.read_mpp_x_iter(xmlfile)

    data = roicat.data_importing.Data_suite2p(
        paths_statFiles=paths_stat[:],
        paths_opsFiles=paths_ops[:],
        um_per_pixel=um_per_pixel,
        new_or_old_suite2p='new',
        type_meanImg='meanImg',
        verbose=True
    )
    roicat_utils.play_image_series(data.FOV_images, fps=5, clim=None, window_name=r"meanImgE from suite2p: hit 'q' to continue")

    # --- Alignment -------------------------------------------------------
    # Calling roicat's Aligner

    # generate aligner
    aligner = roicat.tracking.alignment.Aligner(
        um_per_pixel=data.um_per_pixel[0],
        device=Device,
        verbose=True,
        **params['alignment']['initialization'],
    )

    # FOV image augmentation
    FOV_images = aligner.augment_FOV_images(
        FOV_images=data.FOV_images,
        spatialFootprints=data.spatialFootprints,
        **params['alignment']['augment'],
    )
    roicat_utils.play_image_series(FOV_images, fps=5, clim=None,
                             window_name=r"augmented FOV: hit 'q' to continue")

    # fit geometric transformation
    aligner.fit_geometric(
        ims_moving=FOV_images,
        verbose=True,
        **params['alignment']['fit_geometric'],
    )
    aligner.transform_images_geometric(FOV_images)

    # numeric QC before the preview -- watch the "Alignment z_in scores" line
    # printed by fit_geometric above, and compare it to these correlations.
    # Sessions sitting just above z_threshold are the ones to distrust.
    # tmpl = fg['template']
    # tmpl = int(tmpl * len(FOV_images)) if isinstance(tmpl, float) else tmpl
    # corr_report(aligner.ims_registered_geo, tmpl, label='(geometric)')

    roicat_utils.play_image_series(aligner.ims_registered_geo, fps=5, clim=None,
                             window_name=r"geometric transformed FOV: hit 'q' to continue")

    # fit nonrigid transformation
    aligner.fit_nonrigid(
        ims_moving=aligner.ims_registered_geo,
        remappingIdx_init=aligner.remappingIdx_geo,
        **params['alignment']['fit_nonrigid'],
    )
    aligner.transform_images_nonrigid(FOV_images)

    ims = np.asarray(aligner.ims_registered_nonrigid, np.float32)
    ims_clean = np.nan_to_num(ims, nan=0.0)
    clim = np.nanpercentile(ims, [1, 99])
    roicat_utils.play_image_series(list(ims_clean), fps=5, clim=tuple(clim),
                                   window_name=r"nonrigid transformed FOV: hit 'q' to continue")

    # cut out the pixels that are being missed in any of frames after alignment
    crop_idx, cropped_FOV = roicat_utils.crop_FOVs(aligner)
    roicat_utils.play_image_series(cropped_FOV, fps=5, clim=None,
                             window_name=r"final FOV: hit 'q' to continue")

    # save remapping index and crop index
    dir_output = onedrive_root / '2p' / mousename / f'tracking_{formatted_date}' / f'plane{iplane}'
    dir_output.mkdir(parents=True, exist_ok=True)
    roicat_utils.save_remap_output(dir_output, data, aligner, crop_idx)

    # remap registered binary from each session to h5 file (this will save remapped h5 file in the
    # same folder as suite2p binary folder). Since we remap the registered binary here, the
    # registration process can be skipped when running multi-session suite2p later.
    # Increase frameperchunk based on capability of RAM.
    roicat_utils.remap_binary_to_h5(aligner, crop_idx, paths_bin, paths_ops, frameperchunk=2000)


# =====================================================================
# Interactive helpers -- paste into the debug console at a breakpoint
# =====================================================================
# Re-fitting geometric with RoMa on CPU takes ~40 s/session, so re-running the
# whole script to test one parameter is wasteful. Stop at a breakpoint AFTER
# augment_FOV_images and use try_geo() to sweep settings against the data
# already in memory.
#
#     def try_geo(label, **overrides):
#         kw = {**params['alignment']['fit_geometric'], **overrides}
#         aligner.fit_geometric(ims_moving=FOV_images, verbose=True, **kw)
#         aligner.transform_images_geometric(FOV_images)
#         t = kw.get('template', 0.5)
#         t = int(t * len(FOV_images)) if isinstance(t, float) else t
#         corr_report(aligner.ims_registered_geo, t, label=label)
#         return list(aligner.ims_registered_geo)
#
#     res11 = try_geo('template=11', template=11)
#     res12 = try_geo('template=12', template=12)
#     roicat_utils.play_image_series(res11, fps=5, clim=None, window_name="t=11: hit 'q'")
#
# Overlay two sessions to see how they differ (red/green, yellow = agreement):
#
#     def overlay(a, b):
#         import numpy as np
#         a = np.asarray(a, dtype=np.float32); b = np.asarray(b, dtype=np.float32)
#         a = (a - a.min()) / (np.ptp(a) + 1e-12)
#         b = (b - b.min()) / (np.ptp(b) + 1e-12)
#         return np.dstack([a, b, np.zeros_like(a)])
#
#     sl = np.s_[156:356, 156:356]   # centre 200x200, where misalignment shows
#     plt.imshow(overlay(np.asarray(aligner.ims_registered_geo[13])[sl],
#                        np.asarray(aligner.ims_registered_geo[tmpl])[sl])); plt.show()
