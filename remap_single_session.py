"""
Re-remap ONE (or a few) sessions' registered binary to data_remapped.hdf5,
reusing the alignment saved by save_remap_output (aligner_remaps.npz +
crop_mask.json). No refitting, so the redone session stays in exactly the
same frame and crop as the other sessions.
"""

import os
import re
from pathlib import Path

import h5py
import numpy as np
import roicat

import functions.load as load
import functions.roicat_utils as roicat_utils

# =====================================================================
# EDIT THESE (days / days_exclude must match the ORIGINAL run)
# =====================================================================
mousename = 'HJ_2p_ext_F10'
days = list(range(21))
days_exclude = []
iplane = 2                     # plane with the failed session
bad_days = ['Day12']             # folder name(s) of the failed session(s)
original_date = '20260908'      # date in the ORIGINAL tracking_<date> folder name

nas_root = Path(os.environ["NAS_ROOT"])
onedrive_root = Path(os.environ["ONEDRIVE_ROOT"])
dir_suite2p = nas_root / '2p' / mousename
dir_output = onedrive_root / '2p' / mousename / f'tracking_{original_date}' / f'plane{iplane}'

# =====================================================================
# 1. Rebuild the session list exactly as in remap_roicat.py
# =====================================================================
paths_stat, paths_ops, paths_bin = load.filter_suite2p_files(dir_suite2p, days, iplane)
if days_exclude:
    pat = re.compile(r'[\\/](' + '|'.join(map(re.escape, days_exclude)) + r')[\\/]')
    keep = [i for i, p in enumerate(paths_stat) if not pat.search(str(p))]
    paths_stat = [paths_stat[i] for i in keep]
    paths_ops = [paths_ops[i] for i in keep]
    paths_bin = [paths_bin[i] for i in keep]

pat_bad = re.compile(r'[\\/](' + '|'.join(map(re.escape, bad_days)) + r')[\\/]')
k_list = [i for i, p in enumerate(paths_bin) if pat_bad.search(str(p))]
assert k_list, f'no session matched {bad_days}'

print(f'{len(paths_bin)} sessions in plane {iplane}; re-remapping:')
for k in k_list:
    print(f'  idx {k:2d}: {paths_bin[k]}')

# =====================================================================
# 2. Load saved remap fields + crop
# =====================================================================
remappingIdx_nonrigid, crop_idx = roicat_utils.load_saved_remap(dir_output)
print(f'saved remaps: {remappingIdx_nonrigid.shape}, crop: {crop_idx}')

# Guard against index mismatch: saved fields are one per session, in order.
assert remappingIdx_nonrigid.shape[0] == len(paths_bin), (
    f'saved remaps have {remappingIdx_nonrigid.shape[0]} sessions but the list has '
    f'{len(paths_bin)} -- days/days_exclude/iplane do not match the original run')

# =====================================================================
# 3. Fresh Aligner, only used to hold the saved remap (nothing is fitted)
# =====================================================================
xmlfile = load.find_xmlfile(paths_stat[0])
um_per_pixel = roicat_utils.read_mpp_x_iter(xmlfile)
aligner = roicat.tracking.alignment.Aligner(
    um_per_pixel=um_per_pixel,
    device=roicat.helpers.set_device(use_GPU=False),
    verbose=True,
)

# =====================================================================
# 4. Remap only the failed session(s).
#    Paths AND remap fields are subset with the same k_list, so
#    ipath=0 inside remap_binary_to_h5 gets session k's own warp field.
#    The .h5 is opened with 'w', so the partial file is overwritten.
# =====================================================================
roicat_utils.remap_binary_to_h5(
    aligner, crop_idx,
    [paths_bin[k] for k in k_list],
    [paths_ops[k] for k in k_list],
    frameperchunk=2000,
    remappingIdx_nonrigid=remappingIdx_nonrigid[k_list],
)

# =====================================================================
# 5. Quick check: new file matches a good session's file
# =====================================================================
ref = next(i for i in range(len(paths_bin)) if i not in k_list)
ref_h5 = str(paths_bin[ref]).replace('data.bin', 'data_remapped.hdf5')
with h5py.File(ref_h5, 'r') as f:
    ref_shape = f['data'].shape[1:]
    ref_crop = [int(f.attrs[a]) for a in ('crop_y0', 'crop_y1', 'crop_x0', 'crop_x1')]

for k in k_list:
    new_h5 = str(paths_bin[k]).replace('data.bin', 'data_remapped.hdf5')
    nframes = np.load(paths_ops[k], allow_pickle=True).item()['nframes']
    with h5py.File(new_h5, 'r') as f:
        shape = f['data'].shape
        crop = [int(f.attrs[a]) for a in ('crop_y0', 'crop_y1', 'crop_x0', 'crop_x1')]
        last_mean = float(np.mean(f['data'][-1]))
    ok = shape[1:] == ref_shape and crop == ref_crop and shape[0] == nframes and last_mean != 0
    print(f'idx {k}: shape {shape}, crop {crop}, last-frame mean {last_mean:.1f} '
          f'-> {"OK" if ok else "CHECK THIS"}')
