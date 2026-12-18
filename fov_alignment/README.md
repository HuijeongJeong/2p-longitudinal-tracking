# FOV alignment (x, y, z) for longitudinal 2p imaging

Gets you back to the same FOV every session by comparing today's images to a
Day-0 reference. The shift is found by FFT cross-correlation over the whole image
(no hand-picked cells). Bruker / Prairie View folders are read directly.

Two tools, same method and same calibration file:
- `FOV_align.ijm`: ImageJ/Fiji macro (ImageJ 1.53+). Nothing to install, so use it on the imaging PC.
- `fov_align.py`: Python (`2pimaging` env, `environment.yml` in this repo).

Use the same tool for the Day-0 calibration and the daily runs. The two tools differ
by a few um, so mixing them adds that bias.

## Workflow

**Day 0 (once)**
1. Record the 3-plane T-series at the FOV you want, plus a z-stack in the same session
   (e.g. 5 um steps covering all planes, about 30 um above and below).
2. Run with reference = any image of the FOV (e.g. `References/...Reference.tif`) and
   folder = the Day-0 T-series (about 1000 frames; much fewer gives a noisy reference).
   This saves `Day0/FOV_alignment/<T-series>_Ch2_meanproj.tif` (16-bit, one slice per
   plane), in the folder above the T-series. This file is the reference from now on.
   The Day-0 Z focus, plane z and um/px are stored inside the tif, so it can be moved.
3. Run with reference = that `meanproj.tif`, folder = the Day-0 z-stack, and tick
   **Day 0 calibration** (Python: `--calibrate`). This saves `<meanproj>_zcalib.json` next to it:
   how deep each plane sits relative to the Z focus. It is a difference within one
   session, so it does not depend on where Z was zeroed.

**Every session**
1. Go roughly to the FOV and take a z-stack around the planes.
2. Run with reference = `meanproj.tif`, folder = today's z-stack. Optionally give the
   current Z focus.
3. The output tells you `Set Z focus to ... um` (in today's readout) and the XY offset.
   Move the Z focus and the stage. Keep the ETL offsets the same as on Day 0.
4. Record the T-series. Optional: run again on a short T-series to confirm XY.

## Running

ImageJ: **Plugins > Macros > Run...** and pick `FOV_align.ijm`. In Fiji's script editor,
set Language > IJ1 Macro first if it shows "Active language: None". It asks for the reference, the folder, the channel, Day-0 calibration on/off and the
current Z focus.

Python:
```
python fov_align.py MEANPROJ.tif TODAY_ZSTACK --current-z -372
python fov_align.py MEANPROJ.tif DAY0_ZSTACK --calibrate
```

## Reading the output
- dx, dy: a cell at (x, y) in the reference is at (x+dx, y+dy) today (+x right, +y down).
  Which way to move the stage depends on the rig: check the sign once by moving the
  stage on purpose.
- r: how well the images match after the shift. Below 0.3 there is a warning: the FOV
  is too far off, at another depth, or a different spot.
- If the three planes give Z focus values more than 10 um apart there is a note: this
  can mean tilt, an ETL change or a bad match. Check the match-vs-depth plot.

All outputs go to `FOV_alignment/` in the folder above the recording you run on
(e.g. `Day0/FOV_alignment/`), so they are not mixed with the recording. Files with `proj` in their name are never read as recording frames.
