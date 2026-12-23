#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import argparse
import copy
import glob
import re
from os.path import join

import numpy as np

from .. import PAData
from ..io.hdf.hdf5_interface import renumber_group
from ..utils import sort_key


def init_argparse():
    map = {
        "TRUE": True,
        "FALSE": False,
        "T": True,
        "F": False,
        "YES": True,
        "NO": False,
        "Y": True,
        "N": False,
    }

    def map_fn(x):
        return map[x.upper()]

    parser = argparse.ArgumentParser(
        description="Copy ROIs between scans made of same thing at same time."
    )
    parser.add_argument("input", type=str, help="Data Folder")
    parser.add_argument(
        "-r", "--regex", default=None, type=str, help="Regex for parsing name"
    )
    parser.add_argument(
        "-c",
        "--copyclose",
        default=False,
        type=map_fn,
        help="Automatically copy over roi to closest "
        "slice if not exact matches (tolerance "
        "1mm)",
    )
    parser.add_argument(
        "-d", "--deleteold", default=True, type=map_fn, help="Delete old copies."
    )
    parser.add_argument(
        "-j",
        "--justdeletecopies",
        default=False,
        type=map_fn,
        help="Just delete copies of rois.",
    )
    parser.add_argument(
        "-f", "--copyfrom", default=None, help="Copy only from scan type (e.g. OE)."
    )
    parser.add_argument(
        "-t", "--copyto", default=None, help="Copy only to scan type (e.g. DCE)."
    )
    return parser


def main():
    p = init_argparse()
    args = p.parse_args()

    DATA_FOLDER = args.input

    regex = args.regex

    if args.regex is None:
        regex = r"^(?P<mouse>[^_\- ]+)[_\- ](?P<ear>[^_\- ]+)[_\- ]((?P<scan_number>[0-9]+)[_\- ])?(?P<scan_type>.+)$"
    elif args.regex == "tom":
        regex = r"^(?P<date>[0-9]+)\-(?P<mouse>.+)\-(?P<scan_type>.+)"
    elif args.regex == "marilena":
        regex = r"VMstudy_MEO#(?P<number>[0-9]+)_((Day(?P<day>[0-9]+))|MSOT)_?(?P<scan_type>GS|SS|MS|GC|again)?"

    regex = re.compile(regex)

    scan_groups = {}

    for file in sorted(
        glob.glob(join(DATA_FOLDER, "**", "*.hdf5"), recursive=True), key=sort_key
    ):
        with PAData.from_hdf5(file) as data:
            scan_name = data.get_scan_name()
        name_regex = regex.fullmatch(scan_name)
        print(file, scan_name, name_regex)
        if name_regex is None:
            continue
        name_regex = name_regex.groupdict()
        scan_group = []
        for k in name_regex:
            if k != "scan_type":
                if name_regex[k] is not None:
                    scan_group.append(name_regex[k])
                else:
                    scan_group.append("1")
        scan_group = "-".join(scan_group)
        if scan_group not in scan_groups:
            scan_groups[scan_group] = [file]
        else:
            scan_groups[scan_group].append(file)

    for group in scan_groups:
        rois = []  # (group name, ROI, scan name)
        for file in scan_groups[group]:
            with PAData.from_hdf5(file, "r+") as data:
                scan_name = data.get_scan_name()
                if args.copyfrom is not None and args.copyfrom not in scan_name:
                    continue
                roi_groups = data.scan_writer.file.get("rois", {})
                for (name, number), roi in data.get_rois().items():
                    if not roi_groups[name][number].attrs.get("copy", False):
                        rois.append((name, roi, scan_name))
                    elif args.deleteold or args.justdeletecopies:
                        del roi_groups[name][number]
                for name in roi_groups:
                    renumber_group(roi_groups[name])
        if args.justdeletecopies:
            continue

        for file in scan_groups[group]:
            with PAData.from_hdf5(file, "r+") as data:
                scan_name = data.get_scan_name()
                if args.copyto is not None and args.copyto not in scan_name:
                    continue
                frame_z = data.get_z_positions()[:, 0]
                for name, roi, origin in rois:
                    if origin == scan_name:
                        continue
                    # An own copy, z and the frames belong to the target scan
                    roi = copy.copy(roi)
                    if roi.z not in frame_z:
                        nearest = frame_z[np.argmin(np.abs(frame_z - roi.z))]
                        if not np.isclose(nearest, roi.z, atol=1, rtol=0):
                            continue
                        print("Not exact, but close for: ", origin, "to", scan_name)
                        if not args.copyclose and input(
                            "Not exact match, copy anyway? Y/[N]"
                        ) not in ["Y", "y"]:
                            continue
                        print(f"Copying, changing z from {roi.z:.2f} to {nearest:.2f}")
                        roi.z = nearest
                    roi.ax0_index = np.flatnonzero(frame_z == roi.z)
                    data.add_roi(roi, generated=roi.generated)
                    roi_group = data.scan_writer.file["rois"][name]
                    roi_group[str(len(roi_group) - 1)].attrs["copy"] = True
