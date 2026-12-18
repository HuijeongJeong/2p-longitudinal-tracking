import os
import roicat
from pathlib import Path
from roicat.util import get_default_parameters
from roicat.helpers import prepare_params
import functions.config as config
import functions.roicat_utils as roicat_utils
import functions.load as load

onedrive_root = Path(os.environ["ONEDRIVE_ROOT"])
mousename = 'HJ_2p_ext_M5'
days = list(range(24))

nas_root = Path(os.environ["NAS_ROOT"])
dir_suite2p = nas_root / '2p' / mousename
Device = roicat.helpers.set_device(use_GPU=False)
## set parameters: start from roicat's own defaults, then apply customizations
params = prepare_params(
    params=config.custom_alignment_overrides(),
    defaults=get_default_parameters(pipeline='tracking'),
    verbose=True,  # prints exactly what got overridden vs. defaulted
)

for iplane in range(3):
    paths_stat, paths_ops, paths_bin = load.filter_suite2p_files(dir_suite2p, days, iplane)
    xmlfile = load.find_xmlfile(paths_stat[0])
    um_per_pixel = roicat_utils.read_mpp_x_iter(xmlfile)

    dir_output = onedrive_root / '2p' / mousename / 'tracking_20260909' / f'plane{iplane}'
    remappingIdx_nonrigid, crop_idx = roicat_utils.load_saved_remap(dir_output)
    aligner = roicat.tracking.alignment.Aligner(um_per_pixel=um_per_pixel, device=Device, verbose=True,
                                                **params['alignment']['initialization'])
    roicat_utils.remap_binary_to_h5(aligner, crop_idx, paths_bin, paths_ops, frameperchunk=2000,remappingIdx_nonrigid=remappingIdx_nonrigid)
