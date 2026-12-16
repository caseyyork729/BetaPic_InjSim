import os
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from scipy.ndimage import median_filter
from scipy.optimize import least_squares
from scipy.stats import chi2
from pathlib import Path
import pickle

FILTER_NAME = os.environ.get('FILTER_NAME').upper()

if FILTER_NAME == 'F210M':
    import BetaPic.MULT_InjectionRecovery.psfInjectionConfig_F210M as config
elif FILTER_NAME == 'F410M':
    import BetaPic.MULT_InjectionRecovery.psfInjectionConfig_F410M as config
else:
    raise ValueError("JWST_FILTER must be F210M or F410M")

DATA_ROOT = Path(config.DATA_ROOT)

CHECKPOINT_DIR = DATA_ROOT / "variability_checkpoints"
PLOT_OUTPUT_DIR = DATA_ROOT / "revised_plots"

PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DPI = 200
MARKER_SIZE = 4

# COPIED FROM MISC.PY BECAUSE IT DIDN'T WANT TO IMPORT
def _validate_bin_size(bin_size):
    if not isinstance(bin_size, (int, np.integer)) or bin_size < 1:
        raise ValueError("bin_size must be a positive integer")

# COPIED FROM MISC.PY BECAUSE IT DIDN'T WANT TO IMPORT
def rebin(values, bin_size):
    """Return the mean of consecutive bins, dropping an incomplete final bin."""
    _validate_bin_size(bin_size)
    values = np.asarray(values)
    n_bins = values.shape[0] // bin_size
    if n_bins == 0:
        return np.array([], dtype=float)
    trimmed = values[:n_bins * bin_size]
    return np.nanmean(trimmed.reshape(n_bins, bin_size), axis=1)

def estimate_noise_median(data, filter_size=50):
    """
    Estimate noise by subtracting median-filtered signal and computing std.
    
    Parameters:
    -----------
    data : array_like
        1D input signal
    filter_size : int, optional
        Size of median filter window (default=50)
    
    Returns:
    --------
    noise_estimate : float
        Standard deviation of residual after median filtering
    residual : array_like
        High-frequency residual (data - median_filtered)
    """
    # Apply median filter to remove low-frequency trends
    median_filtered = median_filter(data, size=filter_size)
    
    # Calculate residual (high-frequency component)
    residual = data - median_filtered
    
    # Estimate noise as standard deviation of residual
    noise_estimate = np.std(residual)
    
    return noise_estimate

def test_deviation_from_flat(values, errors):
    """
    Test 1 & 2: Test if sample deviates from a flat line
    Uses chi-squared test with known uncertainties
    """
    # Weighted mean (best estimate of flat line level)
    weights = 1.0 / errors**2
    weighted_mean = np.average(values, weights=weights)
    
    # Chi-squared statistic
    chi2_stat = np.sum((values - weighted_mean)**2 / errors**2)
    
    # Degrees of freedom
    dof = len(values) - 1
    
    # p-value
    p_value = stats.chi2.sf(chi2_stat, dof)
    
    return chi2_stat / dof, p_value, dof, weighted_mean

chisq_non_variable_amplitudes = np.zeros(5)
chisq_variable_amplitudes = np.zeros(5)
deltaBIC = np.zeros(5)
plt.close('all')

def save_variability_visualization(run_dir, sep, flux, amplitude, pa):
    lightcurve_dir = Path(run_dir) / "lightcurves"

    viz_root = Path(config.DATA_ROOT) / "revised_plots"
    viz_dir = viz_root / f"Sep_{int(sep)}_Flux_{int(flux)}"
    lightcurve_plot_dir = viz_dir / "lightcurves"

    lightcurve_plot_dir.mkdir(parents=True, exist_ok=True)

    output_file = (
        lightcurve_plot_dir
        / f"VAR_{amplitude*100:.4f}_PA_{int(pa)}.png"
    )

    # Find lightcurve files for each roll and unpack data
    roll0_file = (lightcurve_dir / "Planet_LightCurve_Corrected_Roll_0.txt")
    roll1_file = (lightcurve_dir / "Planet_LightCurve_Corrected_Roll_1.txt")

    if not roll0_file.exists() or not roll1_file.exists():
        print()
        print("WARNING: Cannot create visualization.")
        print("Missing light curve files:")
        print(f"    {roll0_file}")
        print(f"    {roll1_file}")
        return

    time0, lc0 = np.loadtxt(
        roll0_file,
        unpack=True,
    )

    time1, lc1 = np.loadtxt(
        roll1_file,
        unpack=True,
    )

    time_start = time0[0]
    t_hr0 = (time0 - time_start) * 24
    t_hr1 = (time1 - time_start) * 24

    # Combined light curve for the statistic
    time = np.concatenate([time0, time1])
    lc = np.concatenate([lc0, lc1])

    # Calculate chi square value
    lc_noise = (
        np.ones_like(lc)
        * estimate_noise_median(lc)
    )

    chisq, _, _, _ = test_deviation_from_flat(
        lc,
        lc_noise,
    )

    fig, ax = plt.subplots(
        figsize=(8, 4.5),
        constrained_layout=True,
    )

    # Rebin and plot
    ax.plot(
        rebin(t_hr0, 20),
        rebin(lc0, 20),
        drawstyle="steps-mid",
        linewidth=1.2,
        label="Roll 0",
    )

    ax.plot(
        rebin(t_hr1, 20),
        rebin(lc1, 20),
        drawstyle="steps-mid",
        linewidth=1.2,
        label="Roll 1",
    )

    ax.axhline(
        1.0,
        linestyle="--",
        linewidth=1.0,
        alpha=0.7,
        label="Normalized flux",
    )

    # Format
    ax.set_xlabel("Time [hr]")
    ax.set_ylabel("Normalized flux")
    ax.set_title(
        f"Variability Injection Recovery\n"
        f"{FILTER_NAME} | Sep = {sep} mas | "
        f"Flux = {flux} | PA = {pa}°\n"
        f"Amplitude = {amplitude:.6f} | "
        rf"Reduced $\chi^2$ = {chisq:.4f}"
    )

    ax.grid(
        alpha=0.2,
        linewidth=0.7,
    )

    ax.legend(
        loc="best",
        frameon=False,
    )

    ymin = np.nanmin(
        np.concatenate([lc0, lc1])
    )
    ymax = np.nanmax(
        np.concatenate([lc0, lc1])
    )

    padding = 0.10 * (ymax - ymin)

    if padding > 0:
        ax.set_ylim(
            ymin - padding,
            ymax + padding,
        )

    fig.savefig(
        output_file,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(fig)
    print()
    print(f"SAVED VARIABLE LIGHTCURVE: {lightcurve_plot_dir.name}/{output_file.name}")

def load_checkpoint(checkpoint_file):
    """
    Load a variability-search checkpoint from a pickle file.
    """

    with open(checkpoint_file, "rb") as f:
        result = pickle.load(f)

    return result


def get_iteration_arrays(result):
    """
    Extract iteration number, amplitude, and PA-averaged
    reduced chi-square from the checkpoint history.
    """

    history = result["iteration_history"]

    iterations = np.array([
        entry["iteration"] for entry in history
    ])

    amplitudes = np.array([
        entry["amplitude"] for entry in history
    ])

    statistics = np.array([
        entry["stat"] for entry in history
    ])

    return iterations, amplitudes, statistics


def get_limiting_entry(result):
    """
    Find the iteration-history entry corresponding to amp_max.

    This is the evaluation that determines the limiting amplitude.
    """

    amp_max = result["amp_max"]

    history = result["iteration_history"]

    matching_entries = [
        entry for entry in history
        if np.isclose(
            entry["amplitude"],
            amp_max,
            rtol=1e-8,
            atol=1e-12
        )
    ]

    if not matching_entries:
        raise ValueError(
            f"No iteration-history entry found for amp_max={amp_max}"
        )

    # In case the amplitude appears more than once, use the last
    # evaluation at that amplitude.
    return matching_entries[-1]

def plot_chisq_vs_amplitude(result, output_file, dpi=DPI):

    iterations, amplitudes, statistics = get_iteration_arrays(result)

    threshold = result["threshold"]
    amp_min = result["amp_min"]
    amp_max = result["amp_max"]

    order = np.argsort(amplitudes)

    sorted_amplitudes = amplitudes[order]
    sorted_statistics = statistics[order]

    fig, (ax, ax_zoom) = plt.subplots(
        1, 2,
        figsize=(12, 5.5),
        gridspec_kw={"width_ratios": [1.5, 1]}
    )

    # Metadata
    title = "Reduced chi-square vs. injection amplitude"
    subtitle = (
        f"Separation: {result['separation']} mas | "
        f"Flux: {result['flux']:}"
    )

    fig.suptitle(
        f"{title}\n{subtitle}",
        fontsize=13,
    )

    # --------------------------------------------------
    # Full-range panel
    # --------------------------------------------------

    ax.plot(
        sorted_amplitudes,
        sorted_statistics,
        marker="o",
        markersize=MARKER_SIZE,
        linewidth=1.1
    )

    ax.axhline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=r"$5\sigma$ threshold"
    )
    
    ax.axvline(
        amp_max,
        color="tab:red",
        linestyle=":",
        linewidth=1.3,
        label="Limiting amplitude",
    )

    ax.set_xlabel("Fractional injection amplitude")
    ax.set_ylabel(r"Reduced $\chi^2$")
    ax.set_title("Full amplitude range")

    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # --------------------------------------------------
    # Zoomed panel
    # --------------------------------------------------

    ax_zoom.plot(
        sorted_amplitudes,
        sorted_statistics,
        marker="o",
        markersize=MARKER_SIZE,
        linewidth=1.1
    )

    ax_zoom.axhline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=r"$5\sigma$ threshold"
    )
    
    ax_zoom.axvline(
        amp_max,
        color="tab:red",
        linestyle=":",
        linewidth=1.3,
        label="Limiting amplitude",
    )
    
    ax_zoom.axvspan(
        amp_min,
        amp_max,
        color="gray",
        alpha=0.25
    )

    # Zoomed x-axis limits
    bracket_width = amp_max - amp_min

    if bracket_width > 0:
        padding = 3 * bracket_width
    else:
        padding = max(abs(amp_max) * 0.05, 1e-6)

    zoom_min = max(
        min(sorted_amplitudes),
        amp_min - padding
    )

    zoom_max = min(
        max(sorted_amplitudes),
        amp_max + padding
    )

    ax_zoom.set_xlim(zoom_min, zoom_max)

    # Tightened y-axis limits
    zoom_mask = (
        (sorted_amplitudes >= zoom_min) &
        (sorted_amplitudes <= zoom_max)
    )

    zoom_statistics = sorted_statistics[zoom_mask]

    y_values = np.append(zoom_statistics, threshold)

    y_min = np.min(y_values)
    y_max = np.max(y_values)

    y_padding = max((y_max - y_min) * 0.15, 0.01)

    ax_zoom.set_ylim(
        y_min - y_padding,
        y_max + y_padding
    )

    ax_zoom.set_xlabel("Fractional injection amplitude")
    ax_zoom.set_ylabel(r"Reduced $\chi^2$")
    ax_zoom.set_title("Final amplitude bracket")

    # Smaller, rotated x-axis tick labels
    ax_zoom.tick_params(
        axis="x",
        labelsize=8
    )

    plt.setp(
        ax_zoom.get_xticklabels(),
        rotation=35,
        ha="right"
    )

    ax_zoom.grid(alpha=0.25)
    ax_zoom.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.close(fig)
    
def plot_chisq_vs_iteration(result, output_file, dpi=DPI):

    iterations, amplitudes, statistics = get_iteration_arrays(result)

    threshold = result["threshold"]
    limiting_entry = get_limiting_entry(result)

    limiting_iteration = limiting_entry["iteration"]
    limiting_stat = limiting_entry["stat"]
    
    amp_max = float(result["amp_max"])

    fig, ax = plt.subplots(figsize=(8, 5.5))

    title = "Reduced chi-square vs. iteration"
    subtitle = (
        f"Separation: {result['separation']} mas | "
        f"Flux: {result['flux']:}"
    )

    fig.suptitle(
        f"{title}\n{subtitle}",
        fontsize=13,
    )

    ax.plot(
        iterations,
        statistics,
        marker="o",
        markersize=MARKER_SIZE,
        linewidth=1.1,
        label="PA-averaged reduced chi-square"
    )

    ax.axhline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.1,
        label=r"$5\sigma$ threshold"
    )

    ax.scatter(
        limiting_iteration,
        limiting_stat,
        color="red",
        s=40,
        zorder=5,
        label="Limiting amplitude"
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"Reduced $\chi^2$")

    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)

    fig.tight_layout()

    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.close(fig)
    
def plot_chisq_by_pa(result, output_file, dpi=DPI):

    entry = get_limiting_entry(result)

    PAs = np.asarray(result["PAs"])
    statistics = np.asarray(entry["stat_all"])

    if len(PAs) != len(statistics):
        raise ValueError("PAs and stat_all must have the same length.")

    threshold = result["threshold"]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.bar(
        PAs,
        statistics,
        alpha=0.75,
        label="Reduced chi-square",
        width=50
    )

    ax.axhline(
        threshold,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=r"$5\sigma$ threshold"
    )

    title = "Reduced chi-square vs. position angle"
    subtitle = (
        f"Separation: {result['separation']} mas | "
        f"Flux: {result['flux']:} | "
        f"Limiting amplitude: {result['amp_max']:.5g}"
    )

    fig.suptitle(
        f"{title}\n{subtitle}",
        fontsize=13,
        y=0.98
    )

    ax.set_xlabel("Position angle (degrees)")
    ax.set_ylabel(r"Reduced $\chi^2$")

    ax.set_xticks(PAs)

    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left")

    fig.tight_layout()

    fig.savefig(
        output_file,
        dpi=dpi,
        bbox_inches="tight"
    )

    plt.close(fig)
    
def plot_checkpoint(checkpoint_file, dpi=DPI):
    """
    Generate all three plots for one finalized checkpoint.

    Output:
        MULT_VariabilityPlots_revised/
            Sep_{sep}_Flux_{flux}/
                chi2_vs_amplitude.png
                chi2_vs_iteration.png
                chi2_by_PA.png
    """

    result = load_checkpoint(checkpoint_file)

    # Only plot finalized checkpoints.
    if result.get("status") != "FINALIZED":
        print(
            f"Skipping {checkpoint_file.name}: "
            f"status = {result.get('status')}"
        )
        return None

    sep = result["separation"]
    flux = result["flux"]

    output_dir = (
        PLOT_OUTPUT_DIR /
        f"Sep_{sep}_Flux_{flux}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    # Output filenames
    amplitude_file = output_dir / "chi2_vs_amplitude.png"
    iteration_file = output_dir / "chi2_vs_iteration.png"
    pa_file = output_dir / "chi2_by_PA.png"

    # Generate plots
    plot_chisq_vs_amplitude(
        result,
        amplitude_file,
        dpi=dpi
    )

    plot_chisq_vs_iteration(
        result,
        iteration_file,
        dpi=dpi
    )

    plot_chisq_by_pa(
        result,
        pa_file,
        dpi=dpi
    )

    print(
        f"Generated plots for separation={sep}, flux={flux}"
    )

    return output_dir

def plot_all_checkpoints(
    checkpoint_dir=CHECKPOINT_DIR,
    dpi=DPI
):
    """
    Loop through all checkpoint files and generate plots
    for finalized separation/flux combinations.
    """

    checkpoint_files = sorted(
        checkpoint_dir.glob(
            "Sep_*_Flux_*_variability_search.pkl"
        )
    )

    print(
        f"Found {len(checkpoint_files)} checkpoint files."
    )

    plotted = 0
    skipped = 0
    failed = 0

    for checkpoint_file in checkpoint_files:

        try:
            result = load_checkpoint(checkpoint_file)

            if result.get("status") != "FINALIZED":
                print(
                    f"Skipping {checkpoint_file.name}: "
                    f"not finalized."
                )
                skipped += 1
                continue

            plot_checkpoint(
                checkpoint_file,
                dpi=dpi
            )

            plotted += 1

        except Exception as error:
            print(
                f"Error processing {checkpoint_file.name}: "
                f"{error}"
            )
            failed += 1

    print("\nPlotting summary")
    print("----------------")
    print(f"Finalized checkpoints plotted: {plotted}")
    print(f"Checkpoints skipped:            {skipped}")
    print(f"Checkpoints with errors:        {failed}")

    return {
        "plotted": plotted,
        "skipped": skipped,
        "failed": failed
    }