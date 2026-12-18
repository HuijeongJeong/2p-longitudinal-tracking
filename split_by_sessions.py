"""
Split the traces of a longitudinal (multi-session) suite2p run back into sessions.

suite2p concatenates the sessions of run_multisession_suite2p.py into one movie, so
F.npy / Fneu.npy / spks.npy have all days back to back. This writes them per day:
    <plane>/suite2p/plane0/by_day/Day{N}/F.npy, Fneu.npy, spks.npy
(the same layout as a single-day suite2p output). Day numbers come from the file list
suite2p used, so skipped days are handled.

Run, e.g.:
    python split_by_sessions.py -m HJ_2p_ext_F9 -p 0-2
"""
import argparse
import os
import numpy as np
import re

def split_outputs_by_session(planedir, files=('F.npy', 'Fneu.npy', 'spks.npy')):
    output_ops = np.load(os.path.join(planedir, 'ops.npy'), allow_pickle=True).item()
    nframes_per_folder = output_ops['nframes_per_folder']
    split_points = np.cumsum(nframes_per_folder)[:-1]

    # Pull the actual day numbers from the h5 file list suite2p used, rather than
    # assuming a contiguous 0..N index -- robust to any skipped/missing days.
    filelist = output_ops['file_list']  # key name varies by suite2p version, check yours
    day_numbers = [int(re.search(r'Day(\d+)', str(p)).group(1)) for p in filelist]
    assert len(day_numbers) == len(nframes_per_folder), "day count doesn't match nframes_per_folder count"

    split_data = {}
    for fname in files:
        path = os.path.join(planedir, fname)
        if not os.path.exists(path):
            continue
        arr = np.load(path, allow_pickle=True)
        assert arr.shape[1] == sum(nframes_per_folder), \
            f"{fname} shape {arr.shape} doesn't match total frames -- check axis"
        key = fname.replace('.npy', '')
        split_data[key] = dict(zip(day_numbers, np.split(arr, split_points, axis=1)))

    return split_data  # {'F': {1: arr, 2: arr, 5: arr, ...}, 'Fneu': {...}, 'spks': {...}}


def save_by_day(planedir, split_data, out_root):
    """Writes out_root/Day{N}/F.npy, Fneu.npy, spks.npy -- same layout as single-day suite2p output."""
    day_numbers = sorted(next(iter(split_data.values())).keys())
    for day in day_numbers:
        day_dir = os.path.join(out_root, f'Day{day}')
        os.makedirs(day_dir, exist_ok=True)
        for key, per_day in split_data.items():
            np.save(os.path.join(day_dir, f'{key}.npy'), per_day[day])

def parse_range(text):
    """'0-2' -> [0, 1, 2]; '0,2' -> [0, 2]"""
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split longitudinal suite2p traces by session.')
    parser.add_argument('-m', '--mousename', required=True)
    parser.add_argument('-p', '--planes', default='0-2', help="imaging planes, e.g. '0-2' or '1'")
    parser.add_argument('--root', default=os.path.join(os.environ.get('NAS_ROOT', '.'), '2p'),
                        help='folder that holds <mouse>/longitudinal/ (default: $NAS_ROOT/2p)')
    args = parser.parse_args()

    for iplane in parse_range(args.planes):
        planedir = os.path.join(args.root, args.mousename, 'longitudinal', f'plane{iplane}', 'suite2p', 'plane0')
        split_data = split_outputs_by_session(planedir)
        save_by_day(planedir, split_data, out_root=os.path.join(planedir, 'by_day'))
        print(f'plane{iplane}: wrote {os.path.join(planedir, "by_day")}')
