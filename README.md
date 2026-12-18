# Longitudinal two-photon imaging: tracking the same neurons across days

Pipeline for following the same neurons across weeks of two-photon calcium imaging. It covers
three stages:
- holding the field of view (FOV) at the rig,
- aligning sessions to one another, and
- extracting and checking traces from one shared set of ROIs.

It is built on [suite2p](https://github.com/MouseLand/suite2p) and
[ROICaT](https://github.com/RichieHakim/ROICaT). Data come from a Bruker (Prairie View) microscope
with three imaging planes.

## Why this pipeline
The usual approach detects ROIs in each session separately and matches them afterwards. Instead,
this pipeline **aligns every session's movie into a common frame first**, then runs suite2p **once
on the concatenated movie**:

* **One ROI set for all days.** Row *i* of the traces is the same neuron on every day, with no
  cross-session matching step.
* **Better detection.** A cell that is dim on some days but clear on others is still found.
* **Rotation is corrected.** suite2p registration corrects translation and local warps, but not
  the small rotations that come from re-mounting an animal. ROICaT's geometric step handles them.
  The fit is constrained to rotation + translation (`euclidean`). An affine fit was tried first,
  and it sheared the FOV of some sessions.

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 0. At the rig | `fov_alignment/` | Compares today's images with a Day-0 reference (FFT cross-correlation) and reports the x / y / z correction needed to return to the same FOV. Comes as both a Fiji macro and a Python version (see its README) |
| 1. Per-session suite2p | *(standard suite2p)* | Registers and segments each session separately |
| 2. Align sessions | `remap_roicat.py` | Aligns the FOVs with ROICaT (geometric, then non-rigid), crops to the region every session covers, and writes each session's registered movie into the common frame (`data_remapped.hdf5`). Saves the remaps for reuse |
| 3. Longitudinal suite2p | `run_multisession_suite2p.py` | Runs suite2p once per plane on the concatenated aligned movies (registration off) |
| 4. Split by day | `split_by_sessions.py` | Writes F / Fneu / spks back out per day |
| 5. Add days later | `extract_added_days.py` | Extracts traces for sessions that were not in the longitudinal run, using the longitudinal ROIs and registration reference, without re-running suite2p on everything |
| 6. QC added days | `qc_added_days.py` | Decides, ROI by ROI, whether each cell is still visible on the added days. The threshold comes from a null built from days that were in the run (α = 0.01) |

Repair and QC tools:
* `remap_single_session.py` re-writes one or a few sessions using the **saved** remap, so the
  redone sessions stay in exactly the same frame and crop as the others.
* `remap_binary_from_saved_roicat.py` does the same for every session.
* `plot_registered_fov.py` shows max projections before and after alignment for every session.

Shared code lives in `functions/`:
* `load.py` finds suite2p outputs by day.
* `roicat_utils.py` handles cropping, writing remapped movies and saving / loading remaps.
* `config.py` holds the non-default ROICaT alignment parameters, each annotated with ROICaT's
  default value.

## Setup
```bash
conda env create -f environment.yml          # Windows; environment_linux.yml on Linux
conda activate 2pimaging
```
Data paths are read from environment variables, so the scripts run unchanged on different
machines:

| Variable | Meaning |
|---|---|
| `NAS_ROOT` | holds `2p/<mouse>/Day*/...` (raw data and suite2p outputs) |
| `ONEDRIVE_ROOT` | where alignment outputs (`2p/<mouse>/tracking_<date>/`) are saved |
| `SUITE2P_FAST_DISK` | optional local scratch for suite2p binaries (default `~/suite2p_fast`) |

```bash
# macOS / Linux: add to ~/.zshrc or ~/.bashrc
export NAS_ROOT="/path/to/nas"
export ONEDRIVE_ROOT="/path/to/onedrive"
```
```bash
# Windows (PowerShell)
setx NAS_ROOT "D:\path\to\nas"
```

## Example
```bash
python remap_roicat.py                                  # set mousename / days at the top
python run_multisession_suite2p.py -m MOUSE -d 1-5,8-20 -p 0-2
python split_by_sessions.py -m MOUSE -p 0-2
python extract_added_days.py -m MOUSE -d 21,22 -p 0-2
python qc_added_days.py -m MOUSE -p 0-2 --ref-day 20 --null-days 18,19 --added-days 21,22
```
