"""
Run a single longitudinal suite2p pass per imaging plane, across multiple
sessions (days), using the pre-aligned .h5 movies produced by
remap_roicat.py.

Because remap_roicat.py already geometrically + non-rigidly aligned and
cropped each session's registered movie into a common coordinate frame,
suite2p's own registration is skipped here (do_registration left at
default, but the data is already aligned so registration has nothing left
to correct) -- ROI detection and extraction run directly on the
concatenated multi-session movie for one physical plane at a time.

Notes on suite2p's internal folder naming:
suite2p always writes output to <save_path0>/suite2p/plane0 (nplanes=1 is
set per call, so its internal plane index is always 0), regardless of which
physical `iplane` this run is for. To avoid different physical planes
overwriting each other, each plane gets its own save_dir
(<mouse>/plane{iplane}/), so the final path is
<mouse>/plane{iplane}/suite2p/plane0/. The internal "plane0" segment is a
suite2p naming quirk, not a data organization choice -- the outer
plane{iplane} folder is what actually distinguishes physical planes.

Usage (per physical plane, looped over --planes):
    1. Locate this plane's remapped .h5 files across the requested days
       (functions.load.filter_suite2p_files).
    2. Run suite2p (run_s2p) with tau/fs set for this dataset's indicator
       and frame rate, saving to <mouse>/plane{iplane}/.
    3. Verify stat.npy was produced; raise if suite2p finished without it.

Run from the command line, e.g.:
    python run_multisession_suite2p.py -m HJ_2p_ext_F9 -d 1-5,8-20 -p 0-2 2>&1 | tee run_$(date +%Y%m%d_%H%M%S).log
"""

from pathlib import Path
import functions.load as load
from suite2p.run_s2p import run_s2p, logger_setup
from suite2p.parameters import default_settings
import os
import shutil
import argparse
import threading
import time
import logging

# NAS_ROOT: folder that holds 2p/<mouse>/Day*/...; SUITE2P_FAST_DISK: local scratch for suite2p binaries
nas_root = Path(os.environ["NAS_ROOT"]) / "2p"
fast_disk_root = Path(os.environ.get("SUITE2P_FAST_DISK", Path.home() / "suite2p_fast"))
ops_path = nas_root / 'suite2p_ops.npy'
H5_KEY = "data"


def reset_s2p_logger():
    s2p_logger = logging.getLogger('suite2p')
    for h in s2p_logger.handlers[:]:
        h.close()
        s2p_logger.removeHandler(h)

def start_heartbeat(label, interval_sec=300):
    """
    Prints a timestamped 'still running' message every `interval_sec` seconds
    in a background thread, independent of whatever suite2p itself is doing.
    Returns a stop function -- call it when the work is done.
    """
    stop_event = threading.Event()

    def _beat():
        start = time.time()
        while not stop_event.is_set():
            elapsed_min = (time.time() - start) / 60
            print(f"[heartbeat {time.strftime('%H:%M:%S')}] "
                  f"{label} still running ({elapsed_min:.1f} min elapsed)",
                  flush=True)
            stop_event.wait(interval_sec)

    t = threading.Thread(target=_beat, daemon=True)
    t.start()
    return stop_event.set

def run_suite2p_longitudinal(mousename, iplane, days, dir_root, fast_disk_root):
    dir_suite2p = dir_root / mousename
    paths_stat, paths_ops, paths_bin = load.filter_suite2p_files(dir_suite2p, days, iplane)
    h5datalist = [x.replace('.bin', '_remapped.hdf5') for x in paths_bin]

    ops = default_settings()
    ops["tau"] = 1.25
    ops["fs"] = 7.0
    ops["run"]["do_registration"] = False

    fast_disk = fast_disk_root / mousename
    fast_disk.mkdir(parents=True, exist_ok=True)

    save_dir = dir_suite2p / f"plane{iplane}"
    save_dir.mkdir(parents=True, exist_ok=True)

    db = {
        "file_list": h5datalist,
        "data_path": [os.path.dirname(h5datalist[0])],
        "save_path0": str(save_dir),
        "fast_disk": str(fast_disk),

        "input_format": "h5",
        "h5py_key": H5_KEY,

        "look_one_level_down": False,
        "nplanes": 1,
        "nchannels": 1,
        "functional_chan": 1,
    }

    print("\nRunning longitudinal Suite2p")
    print("  mouse:             ", mousename)
    print("  actual plane:      ", iplane)
    print("  days:              ", days)
    print("  virtual H5:        ", h5datalist)
    print("  h5 key:            ", H5_KEY)
    print("  do_registration:   ", ops["run"]["do_registration"])
    print("  save_path0:        ", save_dir)
    print("  fast_disk:         ", fast_disk)

    logger_setup(str(save_dir / "suite2p" / "plane0"))

    stop_heartbeat = start_heartbeat(f"{mousename} plane{iplane}", interval_sec=300)
    try:
        run_s2p(db=db, settings=ops)
    finally:
        stop_heartbeat()
        reset_s2p_logger()

    long_plane_dir = save_dir / "suite2p" / "plane0"

    if not (long_plane_dir / "stat.npy").exists():
        raise FileNotFoundError(
            f"Suite2p finished but longitudinal stat.npy was not found:\n"
            f"{long_plane_dir / 'stat.npy'}"
        )

    return long_plane_dir.resolve()


def cleanup_fast_disk_for_plane(fast_disk_root, mousename, iplane):
    """
    Delete Suite2p fast-disk files for one animal x plane after that plane finishes.
    This frees disk space, not RAM.
    """
    plane_fast_disk = fast_disk_root / mousename  / "suite2p" / "plane0"

    if plane_fast_disk.exists():
        print("\nDeleting fast-disk folder for completed plane:")
        print(f"  {plane_fast_disk}")
        shutil.rmtree(plane_fast_disk)
        print("Plane fast-disk cleanup complete.")
    else:
        print("\nNo plane fast-disk folder found to delete:")
        print(f"  {plane_fast_disk}")


def parse_days(days_str):
    """
    Parse a days argument like "0-22" or "0,1,2,5,9" or a single "3" into a list of ints.
    """
    days = set()
    for part in days_str.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-")
            days.update(range(int(start), int(end) + 1))
        else:
            days.add(int(part))
    return sorted(days)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run longitudinal Suite2p registration/extraction for a given mouse."
    )
    parser.add_argument(
        "--mousename", "-m",
        type=str,
        required=True,
        help="Mouse name, e.g. HJ_2p_ext_F9",
    )
    parser.add_argument(
        "--days", "-d",
        type=str,
        required=True,
        help='Days to include. Accepts a range "0-22", a comma list "0,1,2,5", '
             'or a mix "0-5,9,12-14".',
    )
    parser.add_argument(
        "--planes", "-p",
        type=str,
        default="0-2",
        help='Planes to process, same format as --days. Default: "0-2".',
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mousename = args.mousename
    days = parse_days(args.days)
    planes = parse_days(args.planes)

    for iplane in planes:
        try:
            run_suite2p_longitudinal(
                mousename, iplane, days, nas_root, fast_disk_root
            )
        except Exception as e:
            print(f"Plane {iplane} failed: {e}")
        finally:
            cleanup_fast_disk_for_plane(fast_disk_root, mousename, iplane)
