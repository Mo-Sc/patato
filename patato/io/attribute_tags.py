#  Copyright (c) Thomas Else 2023-25.
#  License: MIT


class PreprocessingAttributeTags:
    HIGH_PASS_FILTER = "FILTER_HIGH_PASS"
    LOW_PASS_FILTER = "FILTER_LOW_PASS"
    TIME_INTERPOLATION = "INTERPOLATE_TIME"
    DETECTOR_INTERPOLATION = "INTERPOLATE_DETECTORS"
    IMPULSE_RESPONSE = "IRF"
    HILBERT_TRANSFORM = "HILBERT_TRANSFORM"
    ENVELOPE_DETECTION = "ENVELOPE_DETECTION"
    # Magnitude of the image instead of the channels
    ENVELOPE_AFTER_RECONSTRUCTION = "ENVELOPE_AFTER_RECONSTRUCTION"
    WINDOW_SIZE = "WINDOW_SIZE"
    PROCESSING_ALGORITHM = "PREPROCESSING_ALGORITHM"
    COUPLANT_CORRECTION = "COUPLANT_CORRECTION"
    COUPLANT_PATH_LENGTH = "COUPLANT_PATH_LENGTH"
    ACQUISITION_DELAY_CORRECTION = "DAQ_DELAY_CORRECTION"
    IRF_TIME_ZERO = "IRF_TIME_ZERO"
    FIR_TAPS = "FILTER_FIR_TAPS"
    INVERT_POLARITY = "INVERT_POLARITY"


class ReconAttributeTags:
    ADDITIONAL_PARAMETERS = "RECONSTRUCTION_PARAMS"
    X_FIELD_OF_VIEW = "RECONSTRUCTION_FIELD_OF_VIEW_X"
    Y_FIELD_OF_VIEW = "RECONSTRUCTION_FIELD_OF_VIEW_Y"
    Z_FIELD_OF_VIEW = "RECONSTRUCTION_FIELD_OF_VIEW_Z"
    X_NUMBER_OF_PIXELS = "RECONSTRUCTION_NX"
    Y_NUMBER_OF_PIXELS = "RECONSTRUCTION_NY"
    Z_NUMBER_OF_PIXELS = "RECONSTRUCTION_NZ"
    RECONSTRUCTION_ALGORITHM = "RECONSTRUCTION_ALGORITHM"
    SPEED_OF_SOUND = "RECONSTRUCTION_SPEED_OF_SOUND"
    OLD_FIELD_OF_VIEW = "RECON_FOV"
    OLD_RECON_NX = "RECON_NX"


class UnmixingAttributeTags:
    RESOLUTION_REDUCE = "RESOLUTION_REDUCE"
    WAVELENGTH_RANGE = "WAVELENGTH_RANGE"
    WAVELENGTH_INDICES = "WAVELENGTH_INDICES"
    UNMIXING_WAVELENGTHS = "WAVELENGTHS"
    SPECTRA = "SPECTRA"
    COMPUTE_SO2 = "SO2"
    COMPUTE_THB = "THB"
    SUFFIX = "SUFFIX"
    UNMIXING_METHOD = "UNMIXING_METHOD"
    # Values of SPECTRA, spelled like the names in SPECTRA_NAMES
    HAEMOGLOBIN = "Hb"
    OXYHAEMOGLOBIN = "HbO2"
    MELANIN = "Melanin"
    ICG = "ICG"


class ROITags:
    Z_POSITION = "z"
    REPETITION = "repetition"
    ROI_NAME = "class"
    ROI_POSITION = "position"
    RUN = "run"
    GENERATED_ROI = "generated"
    ROI_TYPE = "SHAPE_TYPE"
    AX0_INDEX = "AX0_INDEX"
    ROI_GROUP = "ROI_GROUP"
    ROI_ID = "ROI_ID"
    ROI_GROUP_UID = "ROI_GROUP_UID"


class GCAttributeTags:
    STEPS = "steps"
    BUFFER = "buffer"
    SKIP_START = "skip_start"


class HDF5Tags:
    POWER = "POWER"
    OVERALL_CORR = "OverallCorrectionFactor"
    RAW_DATA = "raw_data"
    RECONSTRUCTION = "recons"
    UNMIXED = "unmixed"
    SO2 = "so2"
    THB = "thb"
    SPEED_OF_SOUND = "speedofsound"
    SAMPLING_FREQ = "fs"
    SCAN_GEOMETRY = "GEOMETRY"
    WAVELENGTH = "wavelengths"
    IMPULSE_RESPONSE = "irf"
    Z_POSITION = "Z-POS"
    REPETITION = "REPETITION"
    REGIONS_OF_INTEREST = "rois"
    RUN = "RUN"
    DELTA_SO2 = "dso2"
    BASELINE_SO2 = "baseline_so2"
    BASELINE_SO2_STANDARD_DEVIATION = "baseline_so2_sigma"
    TIMESTAMP = "timestamp"
    TEMPERATURE = "TEMPERATURE"
    ULTRASOUND_FRAME_OFFSET = "ultraSound-frame-offset"
    DATE = "date"
    ORIGINAL_NAME = "original_name"
    SCAN_COMMENT = "comment"
    WATER_ABSORPTION_COEFF = "water-absorption-coefficients"
    WATER_PATHLENGTH = "pathlength"
    ULTRASOUND = "ultrasound"
    ULTRASOUND_FIELD_OF_VIEW = "fov"
    SCAN_NAME = "name"
    CLINICAL_METADATA = "clinical_metadata"
    DEVICE_INFO = "device_info"
    ACQUISITION_START_FRAME = "acquisition_start_frame"
    ACQUISITION_DELAY = "acquisition_delay"
    FILE_ORIGIN = "file_origin"
    SEGMENTATION = "seg"
    DELTA_ICG = "dicg"
    BASELINE_ICG = "baseline_icg"
    BASELINE_ICG_SIGMA = "baseline_icg_sigma"
    AXIS0_MEANING = "axis0_meaning"
    AXIS1_MEANING = "axis1_meaning"


class IPASCTags:
    """Group and dataset names of the IPASC format."""

    BINARY_DATA = "binary_time_series_data"
    META_DATA = "meta_data"
    META_DATA_DEVICE = "meta_data_device"
    CORRECTION_FACTOR = "patato_overall_correction_factor"
    # Names in native IPASC files, the same as in upstream PATATO
    EXPORT_CORRECTION_FACTOR = "patato_correction_factor"
    EXPORT_IMPULSE_RESPONSE = "patato_impulse_response"
    DEVICE_INFO = "patato_device_info"
    # Group that holds the IPASC metadata inside a PATATO file
    GROUP = "ipasc"


class AxisNameTags:
    WAVELENGTH = "WAVELENGTH"
    SPECTRA = "SPECTRA"
    PARAM = "PARAMETER"
    FRAME = "FRAME"
    REDUNDANT = "REDUNDANT"  # axis exists only for structural consistency
    UNSPECIFIED = "UNSPECIFIED"  # no information available about axis meaning


# Map axis-1 meaning to the HDF5 attribute key that stores its labels
_AXIS1_HDF5ATTR_MAP = {
    AxisNameTags.WAVELENGTH: HDF5Tags.WAVELENGTH,
    AxisNameTags.SPECTRA: UnmixingAttributeTags.SPECTRA,
}
