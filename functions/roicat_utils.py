import numpy as np
import torch
import cv2
import xml.etree.ElementTree as ET
from roicat.helpers import json_save, remap_images
import os
import h5py
import gc
import json

def largest_all_true_rectangle(good: np.ndarray):
    """
    Finds the largest axis-aligned rectangle within `good` that is True
    everywhere. Used by crop_FOVs() to find the common valid region across
    all aligned sessions.
    """

    H, W = good.shape
    heights = np.zeros(W, dtype=int)

    best_area = 0
    best = (0, 0, 0, 0)  # y0, y1, x0, x1 (end-exclusive)

    for y in range(H):
        heights = heights + 1
        heights[~good[y]] = 0

        # largest rectangle in histogram (heights)
        stack = []
        for x in range(W + 1):
            h = heights[x] if x < W else 0
            start = x
            while stack and stack[-1][1] > h:
                x0, h0 = stack.pop()
                area = h0 * (x - x0)
                if area > best_area:
                    best_area = area
                    y1 = y + 1
                    y0 = y1 - h0
                    best = (int(y0), int(y1), int(x0), int(x))
                start = x0
            stack.append((start, h))

    return best, best_area


def memmap_bin_chunk(bin_path: str, Ly: int, Lx: int, start: int, count: int, dtype=np.int16):
    bytes_per_frame = Ly * Lx * np.dtype(dtype).itemsize
    offset = start * bytes_per_frame
    return np.memmap(
        bin_path,
        dtype=dtype,
        mode='r',
        offset=offset,
        shape=(count, Ly, Lx),
        order='C'
    )


def play_image_series(images, fps=20, clim=None, window_name="Preview"):
    """
    Simple scrolling preview with a quit key ('q' or ESC).
    """

    # Convert tensors -> numpy
    frames = []
    for img in images:
        if isinstance(img, torch.Tensor):
            img = img.detach().cpu().numpy()

        img = np.asarray(img)

        # normalize to 0..255 for display
        if clim is None:
            vmin, vmax = float(np.min(img)), float(np.max(img))
        else:
            vmin, vmax = clim
        img = (img - vmin) / (vmax - vmin + 1e-12)
        img = np.clip(img, 0, 1)
        img8 = (img * 255).astype(np.uint8)

        # if grayscale, OpenCV is fine; if you want color, convert appropriately
        frames.append(img8)

    delay_ms = max(1, int(1000 / fps))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    while True:  # infinite replay loop
        for i, frame in enumerate(frames):
            disp = frame.copy()
            label = f"Frame {i + 1}/{len(frames)}"

            if disp.ndim == 2:
                disp_bgr = cv2.cvtColor(disp, cv2.COLOR_GRAY2BGR)
            else:
                disp_bgr = disp

            cv2.putText(
                disp_bgr,
                label,
                org=(10, 30),  # x, y
                fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.8,
                color=(0, 255, 0),  # green
                thickness=2,
                lineType=cv2.LINE_AA
            )

            cv2.imshow(window_name, disp_bgr)
            key = cv2.waitKey(delay_ms) & 0xFF

            # quit on ESC or q
            if key == 27 or key == ord('q'):
                cv2.destroyAllWindows()
                cv2.waitKey(1)
                return


def read_mpp_x_iter(xml_path):
    """Read microns-per-pixel (X axis) from a PrairieView/ScanImage-style XML file."""

    for _, elem in ET.iterparse(xml_path, events=("end",)):
        tag = elem.tag.rsplit("}", 1)[-1]  # strip namespace
        if tag == "PVStateValue" and elem.get("key") == "micronsPerPixel":
            # iterate children namespace-agnostically
            for child in list(elem):
                ctag = child.tag.rsplit("}", 1)[-1]
                if ctag == "IndexedValue" and child.get("index") == "XAxis":
                    return float(child.get("value"))
    return None

def crop_FOVs(aligner, threshold = 0.8):
    """
    Find the region that is valid (non-NaN, in-bounds) across at least
    `threshold` fraction of sessions after nonrigid alignment, then crop
    every FOV to the largest all-valid rectangle within that region.
    """

    ymask = [np.logical_and.reduce((x[:, :, 0] >0, ~np.isnan(x[:, :, 0]), x[:,:,0]<=np.shape(x)[0])) for x in aligner.remappingIdx_nonrigid]
    xmask = [np.logical_and.reduce((x[:, :, 1] >0, ~np.isnan(x[:, :, 1]), x[:,:,1]<=np.shape(x)[1])) for x in aligner.remappingIdx_nonrigid]
    mask = [np.logical_and(x, y) for x, y in zip(xmask, ymask)]
    mask_stack = np.stack(mask, axis=0)
    final_mask = mask_stack.mean(axis=0) > threshold
    (y0, y1, x0, x1), area = largest_all_true_rectangle(final_mask)
    crop_idx = {"y0": int(y0), "y1": int(y1), "x0": int(x0), "x1": int(x1)}
    cropped_FOV = [x[y0:y1, x0:x1] for x in aligner.ims_registered_nonrigid]
    return crop_idx, cropped_FOV

def save_remap_output(dir_output, suite2pdata, aligner, crop_idx):
    """
    Save alignment/remap metadata for this plane.

    Uses roicat.helpers.json_save (handles dir creation + serialization)
    instead of manual open()/json.dump() calls.
    """

    json_save(aligner.params, os.path.join(dir_output, "aligner_params.json"), mkdir=True)
    json_save(suite2pdata.params, os.path.join(dir_output, "data_params.json"), mkdir=True)
    json_save(crop_idx, os.path.join(dir_output, "crop_mask.json"), mkdir=True)

    np.savez(
        os.path.join(dir_output, "aligner_remaps.npz"),
        remappingIdx_geo=np.array(aligner.remappingIdx_geo)
        if hasattr(aligner, "remappingIdx_geo") else None,
        remappingIdx_nonrigid=np.array(aligner.remappingIdx_nonrigid),
    )


def transform_frames(ims_moving, remappingIdx):
    """
    Apply ONE remapping index to many frames (e.g. every frame of a session's movie).

    roicat's Aligner.transform_images expects one remappingIdx per image; for a movie
    every frame shares the session's remap, so this applies the same index to all.
    Border pixels are filled with each frame's minimum.

    Args:
        ims_moving: list of (H, W) or (H, W, C) arrays, or a single array.
        remappingIdx: (H, W, 2) array, the same for every frame.
    Returns:
        list of remapped arrays (a single array if a single array was given).
    """
    squeeze_output = not isinstance(ims_moving, (list, tuple))
    if squeeze_output:
        if not isinstance(ims_moving, np.ndarray):
            raise ValueError('ims_moving must be a list of images.')
        ims_moving = [ims_moving]

    ims_registered = []
    for im_moving in ims_moving:
        def remap(im):
            return remap_images(im, remappingIdx=remappingIdx, backend='cv2', interpolation_method='linear',
                                border_mode='constant', border_value=float(np.min(im_moving)))
        if im_moving.ndim == 3:
            ims_registered.append(np.stack([remap(im_moving[:, :, c]) for c in range(im_moving.shape[2])], axis=-1))
        else:
            ims_registered.append(remap(im_moving))
    return ims_registered[0] if squeeze_output else ims_registered


def remap_binary_to_h5(aligner,crop_idx,paths_bin,paths_ops,frameperchunk=2000,
                       remappingIdx_nonrigid=None):
    """
    Remap each session's registered suite2p binary movie into a cropped,
    aligned .h5 file using transform_frames().
    """

    if remappingIdx_nonrigid is None:
        remappingIdx_nonrigid = aligner.remappingIdx_nonrigid

    Ly = crop_idx['y1'] - crop_idx['y0']
    Lx = crop_idx['x1'] - crop_idx['x0']
    for ipath, (path_bin, path_ops) in enumerate(zip(paths_bin, paths_ops)):
        output_path = path_bin.replace('data.bin', 'data_remapped.hdf5')
#        if os.path.exists(output_path):
#            print(f"Skipping (already remapped): {output_path}")
#            continue

        ops = np.load(path_ops, allow_pickle=True).item()
        n_frames = ops['nframes']
        Ly_raw = ops['Ly']
        Lx_raw = ops['Lx']

        with h5py.File(output_path, 'w') as h5:
            dset = h5.create_dataset(
                "data",
                shape=(n_frames, Ly, Lx),
                dtype=np.int16,
                chunks=(min(frameperchunk, n_frames), Ly, Lx),  # chunking is key
                compression="lzf"
            )
            for start in range(0, n_frames, frameperchunk):
                count = min(frameperchunk, n_frames - start)
                print(path_bin)
                mm = memmap_bin_chunk(path_bin, Ly_raw, Lx_raw, start, count)
                chunk_np = np.asarray(mm).copy()
                try:
                    mm._mmap.close()
                except Exception:
                    pass
                del mm
                gc.collect()

                frames_list = [chunk_np[i] for i in range(chunk_np.shape[0])]

                remapped_chunk = transform_frames(frames_list, remappingIdx_nonrigid[ipath])
                remapped_chunk_cropped = [x[crop_idx['y0']:crop_idx['y1'], crop_idx['x0']:crop_idx['x1']] for x in remapped_chunk]
                dset[start:start + count] = remapped_chunk_cropped

                del chunk_np, frames_list, remapped_chunk, remapped_chunk_cropped
                gc.collect()

            h5.attrs["Ly"] = Ly
            h5.attrs["Lx"] = Lx
            h5.attrs["source_bin"] = path_bin

            h5.attrs["crop_y0"] = crop_idx["y0"]
            h5.attrs["crop_y1"] = crop_idx["y1"]
            h5.attrs["crop_x0"] = crop_idx["x0"]
            h5.attrs["crop_x1"] = crop_idx["x1"]

def posthoc_maxproj_qc(dir_output, paths_ops):
    """
    Post-hoc QC: reload saved crop_idx + remappingIdx_nonrigid from a completed
    remap_roicat.py run and re-derive the remapped (geometric+nonrigid combined)
    max-projection images.
    """
    with open(os.path.join(dir_output, "crop_mask.json")) as f:
        crop_idx = json.load(f)

    remaps = np.load(os.path.join(dir_output, "aligner_remaps.npz"), allow_pickle=True)
    remappingIdx_nonrigid = remaps["remappingIdx_nonrigid"]  # (n_sessions, H, W, 2) -- geo+nonrigid combined
    target_H, target_W = remappingIdx_nonrigid.shape[1:3]

    assert len(paths_ops) == remappingIdx_nonrigid.shape[0], \
        "number of ops files doesn't match number of saved remap fields -- check session order/count"

    original_maxproj = []
    remapped_maxproj = []
    for ipath, path_ops in enumerate(paths_ops):
        ops = np.load(path_ops, allow_pickle=True).item()
        max_proj = ops['max_proj']

        if max_proj.shape != (target_H, target_W):
            # max_proj is cropped to ops['yrange']/ops['xrange'] (the valid
            # registered region), not a resized/binned version of the full
            # frame -- so it must be PADDED back to its true position, not
            # resized/stretched, or every pixel's spatial location would be wrong.
            yr, xr = ops['yrange'], ops['xrange']
            border_val = float(np.min(max_proj))
            full = np.full((target_H, target_W), border_val, dtype=np.float32)
            full[yr[0]:yr[1], xr[0]:xr[1]] = max_proj
            max_proj = full

        remapped = remap_images(
            images=max_proj,
            remappingIdx=remappingIdx_nonrigid[ipath],
            backend='cv2',
            interpolation_method='linear',
            border_mode='constant',
            border_value=float(np.min(max_proj)),  # same border convention as transform_frames
        )
        remapped = remapped.reshape(max_proj.shape)
        remapped_cropped = remapped[crop_idx['y0']:crop_idx['y1'], crop_idx['x0']:crop_idx['x1']]
        remapped_maxproj.append(remapped_cropped)
        original_maxproj.append(max_proj)

    return remapped_maxproj, original_maxproj


def load_saved_remap(dir_output):
    """
    Reload remappingIdx_nonrigid + crop_idx previously saved by
    save_remap_output, for reuse with remap_binary_to_h5() without
    re-running fit_geometric/fit_nonrigid.
    """
    with open(os.path.join(dir_output, "crop_mask.json")) as f:
        crop_idx = json.load(f)

    remaps = np.load(os.path.join(dir_output, "aligner_remaps.npz"), allow_pickle=True)
    remappingIdx_nonrigid = remaps["remappingIdx_nonrigid"]

    return remappingIdx_nonrigid, crop_idx
