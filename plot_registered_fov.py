""" Created on 9/4/2026 2:28 PM @author: huijeong """
import functions.load as load
import os
from pathlib import Path
import functions.roicat_utils as roicat_utils
import matplotlib.pyplot as plt
import numpy as np

nas_root = Path(os.environ["NAS_ROOT"])
onedrive_root = Path(os.environ["ONEDRIVE_ROOT"])

mousename = 'HJ_2p_PL_F1'
#days = [1,5,10,20]
days = list(range(1,21))
tracked_date = '20260908'
for iplane in range(3):
    dir_suite2p = nas_root / '2p' / mousename
    dir_output = onedrive_root / '2p' / mousename / f'tracking_{tracked_date}' / f'plane{iplane}'

    _, paths_ops, _ = load.filter_suite2p_files(dir_suite2p, days, iplane)
    remapped_maxproj, original_maxproj = roicat_utils.posthoc_maxproj_qc(dir_output, paths_ops)

    plt.close('all')
    nsession = len(paths_ops)
    plt.figure(figsize=(35,15))
    for isession in range(nsession):
        ax = plt.subplot2grid((4,12),(isession//12,np.remainder(isession,12)))
        vmin, vmax = np.nanpercentile(original_maxproj[isession], [1, 99])
        plt.imshow(original_maxproj[isession], cmap='gray', vmin=vmin, vmax=vmax)
        ax.axis('off')
        plt.title(f'raw:day{days[isession]}-plane{iplane}')

        ax = plt.subplot2grid((4,12),(2+isession//12,np.remainder(isession,12)))
        vmin, vmax = np.nanpercentile(remapped_maxproj[isession], [1, 99])
        plt.imshow(remapped_maxproj[isession], cmap='gray', vmin=vmin, vmax=vmax)
        plt.title(f'remapped:day{days[isession]}-plane{iplane}')
        ax.axis('off')

    plt.subplots_adjust(
         left=0.01, right=0.99,
         top=0.99, bottom=0.01,
         wspace=0.01,
         hspace=0.05
    )

    plt.savefig(os.path.join(dir_suite2p, f'remapped_maxproj_{mousename}_plane{iplane}.pdf'),bbox_inches='tight',dpi=600)

plotting_days = [2,6,16]
plt.close('all')
plt.figure(figsize=(15,5))
for ii,iday in enumerate(plotting_days):
    ax = plt.subplot2grid((1, len(plotting_days)), (0,ii))
    jd = [i for i,x in enumerate(days) if x==iday][0]
    vmin, vmax = np.nanpercentile(remapped_maxproj[jd], [1, 99])
    plt.imshow(remapped_maxproj[jd], cmap='gray', vmin=vmin, vmax=vmax)
    plt.title(f'Day{iday-1}')
    ax.axis('off')
plt.subplots_adjust(
     left=0.01, right=0.99,
     top=0.99, bottom=0.01,
     wspace=0.01,
     hspace=0.05
)
plt.savefig(os.path.join(dir_suite2p, f'remapped_maxproj_{mousename}_plane{iplane}_subset.pdf'),bbox_inches='tight',dpi=600)
