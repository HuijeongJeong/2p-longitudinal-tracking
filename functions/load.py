import re
import numpy as np
from pathlib import Path
import shutil

_DAY_RE = re.compile(r'^Day_?(\d+)(?!\d)', re.IGNORECASE)   # Day17, Day17_reacquisition, Day_17


def day_of(path):
    """Day number from the first folder in the path named 'Day<N>...' (None if there is none)."""
    for part in Path(path).parts:
        m = _DAY_RE.match(part)
        if m:
            return int(m.group(1))
    return None


def day_key(path):
    """Sort key: by day number, then by the full path."""
    d = day_of(path)
    return (d if d is not None else float('inf'), str(path))


def _natural_key(p):
    """Sort 'Day2' before 'Day10' and 'plane2' before 'plane10'."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(p))]


def find_suite2p_files(root, max_depth=2, skip_dirs=()):
    """
    Finds stat.npy / ops.npy / data.bin of every plane in every 'suite2p' folder
    under root / DayX, at any depth up to max_depth levels below DayX, e.g.
        root / DayX / suite2p / plane*
        root / DayX / TSeries-* / suite2p / plane*
    max_depth: 1 = only DayX/suite2p, 2 = also one folder in between, None = any depth.
    skip_dirs: folder names to ignore while searching (e.g. ('longitudinal', 'roicat')).
    Returns three parallel lists (stat, ops, bin). Only planes with a stat.npy are
    included; ops/bin paths are listed even if those files are missing.
    """
    root = Path(root)
    paths_stat, paths_ops, paths_bin = [], [], []

    day_dirs = sorted((d for d in root.glob("Day*") if d.is_dir()), key=_natural_key)
    for day_dir in day_dirs:
        suite2p_dirs = []
        for s2p in day_dir.rglob("suite2p"):
            if not s2p.is_dir():
                continue
            rel = s2p.relative_to(day_dir).parts          # e.g. ('TSeries-...', 'suite2p')
            if max_depth is not None and len(rel) > max_depth:
                continue
            if any(part in skip_dirs for part in rel[:-1]):
                continue
            suite2p_dirs.append(s2p)

        for suite2p_dir in sorted(suite2p_dirs, key=_natural_key):
            for plane_dir in sorted(suite2p_dir.glob("plane*"), key=_natural_key):
                stat_path = plane_dir / "stat.npy"
                if not stat_path.exists():
                    continue
                ops_path = plane_dir / "ops.npy"
                bin_path = plane_dir / "data.bin"
                paths_stat.append(str(stat_path.resolve()))
                paths_ops.append(str(ops_path.resolve() if ops_path.exists() else ops_path))
                paths_bin.append(str(bin_path.resolve() if bin_path.exists() else bin_path))
    return paths_stat, paths_ops, paths_bin



def filter_suite2p_files(root, days, plane):
    paths_stat, paths_ops, paths_bin = find_suite2p_files(root)
    days = {int(d) for d in days}
    plane_dir = f'plane{plane}'
    keep = [i for i, x in enumerate(paths_stat)
            if plane_dir in Path(x).parts and day_of(x) in days]
    keep = sorted(keep, key=lambda i: day_key(paths_stat[i]))
    stats = [paths_stat[i] for i in keep]
    opss = [paths_ops[i] for i in keep]
    bins = [paths_bin[i] for i in keep]
    return stats, opss, bins


def find_xmlfile(statpath, exclude=('Voltage',), search_subfolders=True):
    """
    Find the Bruker acquisition .xml for a suite2p plane, whether suite2p sits in
        DayX/TSeries-*/suite2p/planeN/stat.npy   (xml: DayX/TSeries-*/TSeries-*.xml)
    or  DayX/suite2p/planeN/stat.npy             (xml: DayX/*.xml or DayX/TSeries-*/TSeries-*.xml)
    Search order, starting from the folder that contains 'suite2p':
        1. <folder>/<folder name>.xml
        2. any .xml in <folder> (TSeries* names first)
        3. if search_subfolders: any .xml one level down, e.g. <folder>/TSeries-*/TSeries-*.xml
    Files whose name contains any string in `exclude` (e.g. VoltageRecording xmls) are skipped.
    Returns a Path, or None if nothing is found. If several candidates are equally
    good, the first (sorted) is returned with a warning.
    """
    statpath = Path(statpath)
    # folder that contains 'suite2p' (robust even if the path depth changes)
    s2p = next((p for p in statpath.parents if p.name == 'suite2p'), None)
    folder = s2p.parent if s2p is not None else statpath.parents[2]

    def ok(p):
        return p.is_file() and not any(x in p.name for x in exclude)

    def natural(p):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', str(p))]

    def pick(cands, where):
        cands = sorted(cands, key=lambda p: (not p.name.startswith('TSeries'), natural(p)))
        if not cands:
            return None
        if len(cands) > 1:
            warnings.warn(f'{len(cands)} xml files {where}: {[c.name for c in cands]} -> using {cands[0].name}')
        return cands[0]

    # 1. name-matched xml in the folder holding suite2p
    candidate = folder / (folder.name + '.xml')
    if ok(candidate):
        return candidate
    # 2. any xml in that folder
    found = pick([p for p in folder.glob('*.xml') if ok(p)], f'in {folder}')
    if found is not None:
        return found
    # 3. one level down (e.g. DayX/TSeries-*/TSeries-*.xml), name-matched first
    if search_subfolders:
        sub = [d / (d.name + '.xml') for d in folder.iterdir() if d.is_dir() and d.name != 'suite2p']
        found = pick([p for p in sub if ok(p)], f'in subfolders of {folder}')
        if found is not None:
            return found
        found = pick([p for d in folder.iterdir() if d.is_dir() and d.name != 'suite2p'
                      for p in d.glob('*.xml') if ok(p)], f'in subfolders of {folder}')
        if found is not None:
            return found
    return None


def find_h5py(path):
    tseries_folder = Path(path).parents[2]