import numpy as np

def energy_compare(spectrum1, spectrum2):
    """
    Compare two spectra by calculating the energy difference.
    """
    # 1. Extract shift and intensity data
    shift1, intensity1 = spectrum1["shift"], spectrum1["intensity"]
    shift2, intensity2 = spectrum2["shift"], spectrum2["intensity"]
    
    # 2. Interpolate spectrum2's intensity onto spectrum1's shift grid
    # (This replaces the strict np.array_equal check)
    interp_intensity2 = np.interp(shift1, shift2, intensity2)
    
    # 3. Calculate the absolute energy difference
    energy_diff = intensity1 - interp_intensity2
    
    # 4. Return the standard dictionary format for your plotting loop
    return {
        "shift": shift1,
        "energy_difference": energy_diff
    }

def peak_analysis(spectrum, threshold=0.1):
    """
    Analyze peaks in a spectrum based on a given threshold.
    """
    # Identify peaks above the threshold
    peaks = np.where(spectrum["intensity"] > threshold)[0]
    
    return {
        "shift": spectrum["shift"][peaks],
        "intensity": spectrum["intensity"][peaks]
    }

def estimate_snr():
    """
    Estimate the signal-to-noise ratio (SNR) of a spectrum.
    """

def split_group(spectra, term="wBreast", case_sensitive=False):
    """
    Split a group of spectra based on a term in their filename.
    """
    if not case_sensitive:
        term = term.lower()

    group1 = []
    group2 = [] # Without the term

    for spectrum in spectra:
        filename = spectrum["filename"]
        if not case_sensitive:
            filename = filename.lower()

        if term in filename:
            group1.append(spectrum)
        else:
            group2.append(spectrum)

    return group1, group2

def _sorted_axis_and_intensity(shift, intensity):
    order = np.argsort(shift)
    return shift[order], intensity[order]

def _stack_intensities(spectra, align=True):
    if not spectra:
        raise ValueError(
            "Cannot average an empty spectra list. Check split_group() term "
            "matching or loaded filenames."
        )

    reference_shift = np.asarray(spectra[0]["shift"])
    axes = []
    intensities = []

    for idx, spectrum in enumerate(spectra):
        shift = np.asarray(spectrum["shift"], dtype=np.float64)
        intensity = np.asarray(spectrum["intensity"], dtype=np.float64)
        filename = spectrum.get("filename", f"spectrum {idx}")

        if intensity.shape != shift.shape:
            raise ValueError(
                f"{filename} has intensity shape {intensity.shape}, but its "
                f"shift axis has shape {shift.shape}."
            )

        axes.append(shift)
        intensities.append(intensity)

    same_axis = all(
        axis.shape == reference_shift.shape and np.allclose(axis, reference_shift)
        for axis in axes
    )
    if same_axis:
        return reference_shift, np.stack(intensities, axis=0)

    if not align:
        for idx, axis in enumerate(axes):
            if axis.shape != reference_shift.shape or not np.allclose(axis, reference_shift):
                filename = spectra[idx].get("filename", f"spectrum {idx}")
                raise ValueError(
                    f"{filename} uses a different Raman shift axis. Resample spectra "
                    "to a common axis before averaging."
                )

    lower = max(float(np.min(axis)) for axis in axes)
    upper = min(float(np.max(axis)) for axis in axes)
    if lower >= upper:
        raise ValueError("Spectra do not share an overlapping Raman shift range.")

    num_points = min(axis.size for axis in axes)
    common_shift = np.linspace(lower, upper, num_points)
    aligned = []

    for shift, intensity in zip(axes, intensities):
        shift, intensity = _sorted_axis_and_intensity(shift, intensity)
        aligned.append(np.interp(common_shift, shift, intensity))

    return common_shift, np.stack(aligned, axis=0)

def spectra_average(spectra):
    """
    Calculate the average spectrum from a list of spectra.
    """
    shift, stacked = _stack_intensities(spectra)
    mean_intensity = np.mean(stacked, axis=0)

    return {
        "shift": shift,
        "intensity": mean_intensity
    }
