#  License: MIT
"""Time-series filter shared by the JAX, numpy and GPU preprocessors"""

from typing import Optional

import numpy as np
from scipy.signal import firwin
from scipy.signal import hilbert as analytic_signal
from scipy.signal.windows import hann

Array = np.typing.NDArray


def check_irf_time_zero(irf_time_zero: str) -> None:
    if irf_time_zero not in ("centre", "peak"):
        raise ValueError(
            f"IRF_TIME_ZERO must be 'centre' or 'peak', not {irf_time_zero!r}."
        )


def acquisition_delay(pa_data) -> float:
    """Seconds between the laser pulse and the first recorded sample of *pa_data*."""
    delay = pa_data.get_acquisition_delay() if pa_data is not None else None
    if delay is None:
        # for compatibility with legacy scans that do not record an acquisition delay
        raise ValueError(
            "DAQ_DELAY_CORRECTION is on, but this scan records no acquisition delay. "
            "Re-import it from the original scan, or turn the option off."
        )
    return delay


def make_filter(
    n_samples: int,
    fs: float,
    irf: Array,
    hilbert: bool,
    lp_filter: Optional[float],
    hp_filter: Optional[float],
    rise: float = 0.2,
    n_filter: int = 1024,
    window: Optional[str] = None,
    delay: float = 0.0,
    irf_time_zero: str = "centre",
    fir_taps: Optional[int] = None,
    invert_polarity: bool = False,
):
    """
    Make the filter for the time series.

    Parameters
    ----------
    n_samples : int
    fs : float
    irf : Array
    hilbert : bool
    lp_filter : float or None
    hp_filter : float or None
    rise : float
    n_filter : int
    window
    delay : float
        Seconds between the laser pulse and the first recorded sample. Every signal is
        delayed by this much, so sample n means time n / fs as the reconstruction assumes.
    irf_time_zero : str
        "centre": the impulse response's time zero is its middle sample (what fftshift
        assumes). "peak": it is the envelope peak, so the deconvolution sharpens without
        moving signals in time.
    fir_taps : int or None
        Band-pass as a Hann-windowed sinc FIR with this many (odd) taps, applied with zero
        phase, instead of the ideal band-pass truncated to n_filter samples. The cutoffs are
        the -6 dB points. Matches iThera's "FIR zero phase" filter.
    invert_polarity : bool
        Negate the signals. iThera's own images are the negated backprojection.

    Returns
    -------
    """
    output = np.ones((n_samples,), dtype=np.cdouble)

    # Impulse response correction
    if irf is not None:
        if irf_time_zero == "peak":
            peak = int(np.argmax(np.abs(analytic_signal(irf))))
            irf = np.roll(irf, len(irf) // 2 - peak)
        irf_shifted = np.fft.fftshift(irf)
        # Divide by the impulse response to deconvolve
        output *= (
            np.conj(np.fft.fft(irf_shifted)) / np.abs(np.fft.fft(irf_shifted)) ** 2
        )
        # Suppress high frequencies to avoid amplifying noise - apply a window.
        output *= np.fft.fftshift(hann(n_samples))

    # Acquisition delay as a phase ramp. The shift is circular: the last samples wrap to
    # t ~ 0, distances of a fraction of a millimetre from the detectors, outside any FOV.
    if delay:
        output *= np.exp(-2j * np.pi * np.fft.fftfreq(n_samples, 1 / fs) * delay)

    # Hilbert Transform
    frequencies = np.fft.fftfreq(n_samples)
    if hilbert:
        # TODO: check this
        # Multiply positive frequencies by
        output *= (1 + np.sign(frequencies)) / 2

    if invert_polarity:
        output = -output

    if fir_taps is not None:
        taps = firwin(
            fir_taps,
            [f for f in (hp_filter, lp_filter) if f is not None],
            pass_zero=hp_filter is None,
            fs=fs,
            window="hann",
        )
        # Centre the taps on t = 0 (circularly), so the filter has no group delay
        half = fir_taps // 2
        centred = np.zeros(n_samples)
        centred[: half + 1] = taps[half:]
        centred[n_samples - half :] = taps[:half]
        return output * np.fft.fft(centred)

    frequencies = np.abs(np.fft.fftfreq(n_filter, 1 / fs))
    filter_output = np.ones_like(frequencies, dtype=np.cdouble)

    if hp_filter is not None:
        filter_output[frequencies < hp_filter * (1 - rise)] = 0
        in_rise = np.logical_and(
            frequencies > hp_filter * (1 - rise), frequencies < hp_filter
        )
        filter_output[in_rise] = (frequencies[in_rise] - hp_filter * (1 - rise)) / (
            hp_filter * rise
        )

    if lp_filter is not None:
        filter_output[frequencies > lp_filter * (1 + rise)] = 0
        in_rise = np.logical_and(
            frequencies < lp_filter * (1 + rise), frequencies > lp_filter
        )
        filter_output[in_rise] = 1 - (frequencies[in_rise] - lp_filter) / (
            lp_filter * rise
        )

    time_series = np.fft.ifft(filter_output)

    if window == "hann":
        time_series *= np.fft.fftshift(hann(n_filter))

    filter_time = np.zeros_like(output)
    filter_time[: n_filter // 2] = time_series[: n_filter // 2]
    filter_time[-n_filter // 2 :] = time_series[-n_filter // 2 :]

    filter_output = np.fft.fft(filter_time)
    output *= filter_output
    return output
