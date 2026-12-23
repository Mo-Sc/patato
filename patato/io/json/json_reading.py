#  Copyright (c) Thomas Else 2023-25.
#  License: MIT

import json

from ...processing.preprocessing_types import PREPROCESSING_NAMES
from ...recon import RECONSTRUCTION_NAMES
from ...unmixing.unmixer import SO2Calculator, SpectralUnmixer, THbCalculator
from ..attribute_tags import (
    PreprocessingAttributeTags,
    ReconAttributeTags,
    UnmixingAttributeTags,
)
from ..msot_data import PAData


def read_reconstruction_preset(json_path: str | dict):
    """
    Load and parse the reconstruction preset from the specified JSON file or dictionary.

    Parameters
    ----------
    json_path : Union[str, dict]
        The path to the JSON file or a dictionary containing the reconstruction preset.

    Returns
    -------
    settings : SpatialProcessingAlgorithm
        The parsed reconstruction preset as a pipeline element.
    """
    # Load json
    if isinstance(json_path, str):
        with open(json_path) as json_file:
            settings = json.load(json_file)
    else:
        settings = json_path

    # Preprocessing parameters
    filter_highpass = settings.get(PreprocessingAttributeTags.HIGH_PASS_FILTER, None)
    filter_lowpass = settings.get(PreprocessingAttributeTags.LOW_PASS_FILTER, None)

    time_interpolation_factor = settings.get(
        PreprocessingAttributeTags.TIME_INTERPOLATION, 3
    )
    detector_interpolation_factor = settings.get(
        PreprocessingAttributeTags.DETECTOR_INTERPOLATION, 2
    )

    correct_for_impulse_response = settings.get(
        PreprocessingAttributeTags.IMPULSE_RESPONSE, True
    )
    do_hilbert_transform = settings.get(
        PreprocessingAttributeTags.HILBERT_TRANSFORM, False
    )
    do_envelope_detection = settings.get(
        PreprocessingAttributeTags.ENVELOPE_DETECTION, False
    )

    envelope_after_reconstruction = settings.get(
        PreprocessingAttributeTags.ENVELOPE_AFTER_RECONSTRUCTION, False
    )
    if envelope_after_reconstruction:
        # Only the JAX preprocessor and backprojection pass complex data through
        if not do_hilbert_transform:
            raise ValueError(
                f"{PreprocessingAttributeTags.ENVELOPE_AFTER_RECONSTRUCTION} needs HILBERT_TRANSFORM."
            )
        if do_envelope_detection:
            raise ValueError(
                f"Use either {PreprocessingAttributeTags.ENVELOPE_AFTER_RECONSTRUCTION} or ENVELOPE_DETECTION, not both."
            )
        for tag, supported in (
            (PreprocessingAttributeTags.PROCESSING_ALGORITHM, "Standard Preprocessor"),
            (ReconAttributeTags.RECONSTRUCTION_ALGORITHM, "Reference Backprojection"),
        ):
            if settings[tag] != supported:
                raise ValueError(
                    f"{PreprocessingAttributeTags.ENVELOPE_AFTER_RECONSTRUCTION} needs {tag} '{supported}', not '{settings[tag]}'."
                )

    # Not every preprocessor has these options, and their defaults differ
    options = {}
    if PreprocessingAttributeTags.WINDOW_SIZE in settings:
        options["filter_window_size"] = settings[PreprocessingAttributeTags.WINDOW_SIZE]
    # Whether to do universal backprojection.
    if settings.get("UBP", False):
        options["universal_backprojection"] = True

    absolute_transformation = "imag"
    if envelope_after_reconstruction:
        absolute_transformation = "complex"
    elif do_envelope_detection:
        absolute_transformation = "abs"
    elif not do_hilbert_transform:
        absolute_transformation = "real"

    preprocessing_algorithm = PREPROCESSING_NAMES[
        settings[PreprocessingAttributeTags.PROCESSING_ALGORITHM]
    ]

    # Reconstruction parameters.
    recon_params = settings.get(
        ReconAttributeTags.ADDITIONAL_PARAMETERS, {}
    )  # Custom parameters

    # Grid, passed only when the preset sets one: algorithms with a fixed output grid
    pixel_tags = (
        ReconAttributeTags.X_NUMBER_OF_PIXELS,
        ReconAttributeTags.Y_NUMBER_OF_PIXELS,
        ReconAttributeTags.Z_NUMBER_OF_PIXELS,
    )
    fov_tags = (
        ReconAttributeTags.X_FIELD_OF_VIEW,
        ReconAttributeTags.Y_FIELD_OF_VIEW,
        ReconAttributeTags.Z_FIELD_OF_VIEW,
    )
    grid = {}
    if any(tag in settings for tag in pixel_tags + fov_tags):
        grid = dict(
            n_pixels=tuple(settings.get(tag, 1) for tag in pixel_tags),
            field_of_view=tuple(settings.get(tag, 0.0) for tag in fov_tags),
        )

    # Speed of sound override from preset (falls back to the scan's recorded value if None).
    speed_of_sound = settings.get(ReconAttributeTags.SPEED_OF_SOUND, None)

    # Number of pixels x and y
    reconstruction_algorithm = RECONSTRUCTION_NAMES[
        settings[ReconAttributeTags.RECONSTRUCTION_ALGORITHM]
    ]

    # needed to align ithera recons with PATATO BP
    options |= {
        argument: settings[tag]
        for argument, tag in (
            (
                "acquisition_delay_correction",
                PreprocessingAttributeTags.ACQUISITION_DELAY_CORRECTION,
            ),
            ("irf_time_zero", PreprocessingAttributeTags.IRF_TIME_ZERO),
            ("fir_taps", PreprocessingAttributeTags.FIR_TAPS),
            ("invert_polarity", PreprocessingAttributeTags.INVERT_POLARITY),
        )
        if tag in settings
    }
    step_1 = preprocessing_algorithm(
        time_factor=time_interpolation_factor,
        detector_factor=detector_interpolation_factor,
        irf=correct_for_impulse_response,
        hilbert=do_hilbert_transform,
        lp_filter=filter_lowpass,
        hp_filter=filter_highpass,
        absolute=absolute_transformation,
        **options,
    )
    step_2 = reconstruction_algorithm(
        **grid,
        speed_of_sound=speed_of_sound,
        **recon_params,
    )
    step_1.add_child(step_2)
    return step_1


def read_unmixing_preset(json_path: str | dict, example_data: PAData | None, **kwargs):
    """
    Load and parse the unmixing preset from the specified JSON file or dictionary.

    Parameters
    ----------
    json_path : Union[str, dict]
        The path to the JSON file or a dictionary containing the unmixing preset.

    example_data : PAData or None
        An example dataset used to obtain settings such as wavelengths.

    Returns
    -------
    unmixing_preset : SpatialProcessingAlgorithm
        The parsed unmixing preset as a pipeline element.
    """
    # Load json
    if isinstance(json_path, str):
        with open(json_path) as json_file:
            settings = json.load(json_file)
    else:
        settings = json_path
    settings.update(kwargs)

    # Load wavelengths from the preset or use the wavelengths from the example data
    wavelengths = settings.get(UnmixingAttributeTags.UNMIXING_WAVELENGTHS, None)
    wavelength_indices = settings.get(UnmixingAttributeTags.WAVELENGTH_INDICES, None)
    wavelength_range = settings.get(UnmixingAttributeTags.WAVELENGTH_RANGE, None)

    if wavelengths is None and wavelength_indices is None and wavelength_range is None:
        # Use all wavelengths from the example data
        wavelengths = example_data.get_wavelengths()[:]
    elif wavelengths is None and wavelength_indices is None:
        # Use all wavelengths within the specified range
        wavelengths = example_data.get_wavelengths()[:]
        wavelengths = wavelengths[
            (wavelengths >= wavelength_range[0]) & (wavelengths <= wavelength_range[1])
        ]
    elif wavelengths is None:
        # Use the specified indices from the example data
        wavelengths = example_data.get_wavelengths()[:][wavelength_indices]

    # Get other unmixing settings from the preset
    resolution_reduction_factor = settings[UnmixingAttributeTags.RESOLUTION_REDUCE]
    spectra_names = settings[UnmixingAttributeTags.SPECTRA]

    # Initialize the spectral unmixer pipeline
    from patato.unmixing.spectra import SPECTRA_NAMES

    spectra = [SPECTRA_NAMES[x]() for x in spectra_names]

    compute_so2 = settings[UnmixingAttributeTags.COMPUTE_SO2]

    suffix = settings[UnmixingAttributeTags.SUFFIX]

    pipeline = SpectralUnmixer(
        spectra, wavelengths, resolution_reduction_factor, algorithm_id=suffix
    )

    # If haemoglobin and oxyhaemoglobin are present in the spectra, add THb and SO2 calculations to the pipeline
    if (
        UnmixingAttributeTags.HAEMOGLOBIN in spectra_names
        and UnmixingAttributeTags.OXYHAEMOGLOBIN in spectra_names
    ):
        thb = THbCalculator(suffix)
        pipeline.add_child(thb)
        if compute_so2:
            so2 = SO2Calculator(suffix)
            pipeline.add_child(so2)
    return pipeline
