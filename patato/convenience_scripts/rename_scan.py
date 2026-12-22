#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import argparse

from .. import PAData


def init_argparse():
    parser = argparse.ArgumentParser(description="Rename MSOT Scans.")
    parser.add_argument("input_file", type=str, help="Input file name")
    return parser


def main():
    p = init_argparse()
    args = p.parse_args()
    data = PAData.from_hdf5(args.input_file, "r+")
    file_attrs = data.scan_writer.file.attrs
    name = data.get_scan_name()
    original_name = file_attrs.get("original_name", None)
    if original_name is None:
        original_name = name
        file_attrs["original_name"] = name
    print(f"Current name: {name}. Original name: {original_name}.")
    while not (question := input("What would you like to change the name to? ")):
        print("Please enter a valid name.")

    data.scan_writer.set_scan_name(question)
    data.close()
