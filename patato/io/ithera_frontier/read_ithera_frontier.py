"""Reader for iThera Frontier captures.

Needs the `custom_python_libraries` package (.NET), imported only when a capture is
read. Not yet checked against a real capture, see the TODOs.
"""

import logging

import numpy as np

from ...core.image_structures.reconstruction_image import Reconstruction
from ..attribute_tags import HDF5Tags, ReconAttributeTags
from ..hdf.fileimporter import ReaderInterface

logger = logging.getLogger(__name__)


def _capture_db(db_path):
    from custom_python_libraries import FrontierReader

    return FrontierReader(db_path=str(db_path))._capture_db


def frontier_patients(db_path) -> list[int]:
    """The patient numbers in a Frontier database."""
    # TODO https://github.com/Mo-Sc/OPTARI/issues/105: EnumPatients is a guess
    # modelled on EnumCaptures and fails if the library has no such call.
    return list(_capture_db(db_path).EnumPatients().Result)


def frontier_captures(db_path, patient_id: int) -> dict:
    """One patient's captures by GUID, for `iTheraFrontier`."""
    session = _capture_db(db_path).GetPatient(patient_id).Result
    return {
        str(i.get_Guid().ToString()): session.GetCapture(i).Result
        for i in session.EnumCaptures().Result
    }


def _stack_sweeps(generator) -> np.ndarray:
    """Frames as (sweeps, wavelengths, ...), empty if the capture has none."""
    sweeps = [np.stack([np.asarray(f) for f in sweep]) for sweep in generator]
    # As in the iThera reader, a sweep that was cut off at the end is dropped. One
    # missing frames anywhere else fails in np.stack.
    if sweeps and len(sweeps[-1]) < len(generator.wavelengths):
        sweeps.pop()
    return np.stack(sweeps) if sweeps else np.empty(0)


class iTheraFrontier(ReaderInterface):
    """An interface for one iThera Frontier capture."""

    # TODO: fill in from the capture metadata or the device specification. Without
    # geometry and sampling frequency a scan opens, but cannot be reconstructed.
    SAMPLING_FREQUENCY = np.nan  # Hz
    GEOMETRY = None  # (detectors, 3), metres
    SPEED_OF_SOUND = None  # m/s
    ACQUISITION_DELAY = None  # seconds between laser pulse and first sample
    IMPULSE_RESPONSE = None

    def __init__(self, capture):
        super().__init__()
        from custom_python_libraries.dataloader.frame_generators import (
            OARawSweepGenerator,
        )

        self.capture = capture
        generator = OARawSweepGenerator(capture)
        self.wavelengths = np.array(generator.wavelengths, dtype=float)
        raw = _stack_sweeps(generator)
        if raw.ndim != 4:
            raise ValueError(f"capture {capture.Name} holds no complete raw sweep")
        # frames are (samples, detectors), PATATO wants (detectors, samples)
        self.time_series = raw.swapaxes(2, 3)
        if self.GEOMETRY is not None and len(self.GEOMETRY) != raw.shape[3]:
            raise ValueError(
                f"geometry has {len(self.GEOMETRY)} detectors, the data {raw.shape[3]}"
            )
        logger.warning(
            "%s: laser energies are not read, so spectra and sO2 are only valid if the "
            "device already corrected the raw data for energy",
            capture.Name,
        )

    def _per_acquisition(self, value) -> np.ndarray:
        return np.full(self.time_series.shape[:2], value)

    def _get_pa_data(self):
        return self.time_series, {"fs": self.get_sampling_frequency()}

    def _get_wavelengths(self):
        return self.wavelengths

    def _get_sampling_frequency(self):
        return self.SAMPLING_FREQUENCY

    def _get_sensor_geometry(self):
        if self.GEOMETRY is None:
            return np.full((self.time_series.shape[2], 3), np.nan)
        return np.asarray(self.GEOMETRY, dtype=float)

    def get_speed_of_sound(self):
        return self.SPEED_OF_SOUND

    def get_acquisition_delay(self):
        return self.ACQUISITION_DELAY

    def get_impulse_response(self):
        return self.IMPULSE_RESPONSE

    def _get_datasets(self):
        """The device's own reconstructions."""
        from custom_python_libraries.dataloader.frame_generators import (
            OAReconSweepGenerator,
        )

        # TODO: ultrasound
        generator = OAReconSweepGenerator(self.capture)
        images = _stack_sweeps(generator)
        if not images.size:
            return {}
        # TODO: confirm that frames are (depth, lateral), and the direction of depth
        images = images[:, :, :, None, :]
        nz, _, nx = images.shape[2:]
        fov = (generator.fov.extent_x, 0.0, generator.fov.extent_y)
        # Square pixels expose swapped axes, the size an FOV in millimetres.
        if max(fov) > 0.5 or not np.isclose(fov[0] / nx, fov[2] / nz, rtol=0.01):
            raise ValueError(f"implausible field of view {fov} m for {nx} x {nz} pixels")

        name = "iThera Frontier"
        attributes = {
            ReconAttributeTags.RECONSTRUCTION_ALGORITHM: name,
            ReconAttributeTags.X_NUMBER_OF_PIXELS: nx,
            ReconAttributeTags.Y_NUMBER_OF_PIXELS: 1,
            ReconAttributeTags.Z_NUMBER_OF_PIXELS: nz,
            ReconAttributeTags.X_FIELD_OF_VIEW: fov[0],
            ReconAttributeTags.Y_FIELD_OF_VIEW: fov[1],
            ReconAttributeTags.Z_FIELD_OF_VIEW: fov[2],
        }
        recon = Reconstruction(
            images,
            np.array(generator.wavelengths, dtype=float),
            attributes=attributes,
            field_of_view=fov,
            hdf5_sub_name=name,
        )
        return {HDF5Tags.RECONSTRUCTION: {(name, "0"): recon}}

    def _get_correction_factor(self):
        # TODO: laser energies. Ones leave the time series untouched.
        return self._per_acquisition(1.0)

    def _get_scan_times(self):
        # TODO: frame.timestamp, once its unit and epoch are known
        return self._per_acquisition(np.nan)

    def get_scan_datetime(self):
        return np.nan

    def _get_temperature(self):
        return self._per_acquisition(np.nan)

    def _get_scanner_z_position(self):
        return self._per_acquisition(np.nan)

    def _get_run_numbers(self):
        return self._per_acquisition(0)

    def _get_repetition_numbers(self):
        return self._per_acquisition(0)

    def _get_water_absorption(self):
        return None, None

    def _get_rois(self):
        return {}

    def _get_segmentation(self):
        return None

    def get_scan_name(self):
        return str(self.capture.Name)

    def get_scan_comment(self):
        return ""

    def close(self):
        pass
