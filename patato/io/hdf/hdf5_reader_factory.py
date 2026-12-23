from __future__ import annotations

import h5py

from ...io.attribute_tags import IPASCTags
from ..ipasc.read_ipasc import IPASCInterface
from .hdf5_interface import HDF5Reader


def is_ipasc_hdf5(file) -> bool:
    """
    Check if a given HDF5 file follows the IPASC format.

    The IPASC format stores the raw time series under a fixed dataset name
    alongside an acquisition metadata group.
    """
    return IPASCTags.BINARY_DATA in file and IPASCTags.META_DATA in file


def get_hdf5_reader(file, mode="r"):
    """Open a PATATO or IPASC HDF5 file with the reader for its format."""
    owns_file = not isinstance(file, h5py.File)
    if owns_file:
        file = h5py.File(file, mode)

    if is_ipasc_hdf5(file):
        # pacfish opens the file itself, so hand over the path rather than the handle.
        filename = file.filename
        if owns_file:
            file.close()
        return IPASCInterface(filename)

    reader = HDF5Reader(file)
    reader._owns_file = owns_file
    return reader
