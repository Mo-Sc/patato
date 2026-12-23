"""This defines the data structure for unmixed datasets."""

#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from ...core.image_structures.image_sequence import ImageSequence
from ...io.attribute_tags import AxisNameTags, HDF5Tags


class UnmixedData(ImageSequence):
    """UnmixedData stores unmixed datasets."""

    save_output = True
    axis1_label_tag = AxisNameTags.SPECTRA

    @staticmethod
    def is_single_instance():
        return False

    def get_hdf5_group_name(self):
        return HDF5Tags.UNMIXED

    @property
    def spectra(self):
        return self.ax_1_labels
