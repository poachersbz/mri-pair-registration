"""
Batch rigid/affine registration for paired clinical MRI slices (clean vs. noisy
acquisitions of the same patient) using SimpleITK.

Purpose
-------
Your 12k real pairs are separate acquisitions, so they are not pixel-perfectly
aligned. This script registers each noisy slice onto its paired clean slice
(or vice versa - your choice via FIXED_IS) so that downstream pixel-wise
metrics (SSIM/PSNR) aren't biased by misalignment. It logs per-pair quality
scores so you can spot-check outliers before trusting any metric computed on
the registered pairs.

Expected input layout
----------------------
A CSV (or auto-scanned folder pair) listing, per row:
    patient_id, sequence, fixed_path, moving_path
where fixed_path/moving_path point to 2D slice images (png/tif) or you adapt
IMAGE_LOADER below for your actual format (e.g. .npy, dicom).

Usage
-----
    python register_pairs.py --manifest pairs.csv --out-dir ./registered

Or import functions directly and call `register_pair(...)` per pair from your
own dataloader loop.
"""

import argparse
import csv
import os
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# =============================================================================
# CONFIG - edit these to match your setup
# =============================================================================

# Which image is the fixed (reference) image? "clean" or "noisy".
# Convention here: we register MOVING -> FIXED. Registering noisy onto clean
# is usually preferred so the clean image's geometry stays the untouched
# reference for downstream metric computation.
FIXED_IS = "clean"  # "clean" or "noisy"

# Registration type: "rigid" (6 DOF: rotation+translation) or
# "affine" (12 DOF: + scale/shear). Start with rigid; only use affine if you
# see residual scale/shear mismatch during spot checks (e.g. different FOV).
TRANSFORM_TYPE = "rigid"

# Similarity metric. Mutual information handles cross-contrast pairs
# (e.g. T1 clean vs T2 noisy is NOT expected here, but different contrast
# *levels* between clean/noisy acquisitions of the same sequence still
# benefit from MI over plain correlation/MSE).
METRIC = "mattes_mi"  # "mattes_mi" or "correlation"
MATTES_MI_BINS = 50

# Interpolator for resampling the moving image after transform is found.
INTERPOLATOR = sitk.sitkLinear

# Optimizer settings (regular step gradient descent works well for rigid MRI
# registration and is more robust than plain gradient descent).
OPT_LEARNING_RATE = 2.0
OPT_MIN_STEP = 1e-4
OPT_ITERATIONS = 200
OPT_GRADIENT_TOLERANCE = 1e-6

# Multi-resolution pyramid: coarse-to-fine helps avoid local minima and
# speeds things up a lot over 12k pairs.
SHRINK_FACTORS = [4, 2, 1]
SMOOTHING_SIGMAS = [2, 1, 0]

# Sampling: use a fraction of voxels per iteration instead of all of them.
# Big speedup with negligible quality loss for 2D slices.
SAMPLING_PERCENTAGE = 0.20

# Outlier flagging thresholds on the FINAL metric value (Mattes MI is
# negative of MI in SimpleITK's convention -> more negative = better match).
# These are starting points; look at the distribution in the output CSV and
# adjust based on your own data (see workflow notes at bottom of file).
METRIC_OUTLIER_Z = 2.5          # flag pairs whose metric is > Z std from mean
MAX_TRANSLATION_MM = 30.0        # flag pairs with implausibly large shifts
MAX_ROTATION_DEG = 15.0          # flag pairs with implausibly large rotation

# Output
SAVE_REGISTERED_IMAGES = True
REGISTERED_SUBDIR = "registered_moving"
LOG_CSV_NAME = "registration_log.csv"

# Number of worker processes for batch mode (set to 1 to debug serially).
N_WORKERS = 8

# =============================================================================
# RUN DEFAULTS - for running straight from VS Code (Run button / F5), no
# terminal args needed. Edit these paths once per machine; edit RUN_MODE and
# TEST_INDEX per run. CLI args (if you do use a terminal) always override
# these.
# =============================================================================

RUN_MODE = "test_index"  # "test_index" (spot-check one slice) or "batch" (full run)

# Point these at your own data (or set the equivalent env vars instead of
# editing the file, e.g. so multiple people can share this script without
# stepping on each other's paths).
FAST_NPY_PATH = os.environ.get("FAST_NPY_PATH", "./data/example_fast.npy")
REF_NPY_PATH = os.environ.get("REF_NPY_PATH", "./data/example_ref.npy")
METADATA_CSV_PATH = os.environ.get("METADATA_CSV_PATH", "./data/metadata.csv")
OUT_DIR = os.environ.get("OUT_DIR", "./registered")

TEST_INDEX = 0          # <- change this to spot-check a different slice
TEST_SHOW_PLOT = True   # pop up the before/after error-map figure
TEST_SAVE_PLOT = True   # also save it as a PNG in OUT_DIR


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class PairResult:
    patient_id: str
    sequence: str
    fixed_path: str
    moving_path: str
    success: bool
    final_metric: float = float("nan")
    translation_mm: tuple = (float("nan"), float("nan"))
    rotation_deg: float = float("nan")
    iterations_used: int = -1
    stop_condition: str = ""
    registered_path: str = ""
    error: str = ""
    elapsed_s: float = 0.0


# =============================================================================
# Image I/O - adapt this if your slices aren't plain 2D images
# =============================================================================

def load_slice(path: str) -> sitk.Image:
    """
    Load a single 2D slice as a SimpleITK image (float32, single channel).
    Adapt this if your data is .npy arrays or DICOM instead of png/tif:

        arr = np.load(path).astype(np.float32)
        img = sitk.GetImageFromArray(arr)

    Set img.SetSpacing((x,y)) if you know real pixel spacing - it affects
    the MAX_TRANSLATION_MM sanity check below, though not the registration
    itself for single-slice rigid alignment.
    """
    img = sitk.ReadImage(path, sitk.sitkFloat32)
    if img.GetDimension() != 2:
        # collapse a trivial 3rd dimension (e.g. (1, H, W) DICOM slice) if present
        img = sitk.Extract(img, img.GetSize()[:2] + (0,), (0, 0, 0)) if img.GetDimension() == 3 and img.GetSize()[2] == 1 else img
    return img


def array_to_slice(arr: np.ndarray) -> sitk.Image:
    """Wrap a single 2D numpy slice (H, W) as a SimpleITK float32 image."""
    return sitk.GetImageFromArray(arr.astype(np.float32))


# =============================================================================
# Registration core
# =============================================================================

def build_registration_method() -> sitk.ImageRegistrationMethod:
    R = sitk.ImageRegistrationMethod()

    if METRIC == "mattes_mi":
        R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=MATTES_MI_BINS)
    elif METRIC == "correlation":
        R.SetMetricAsCorrelation()
    else:
        raise ValueError(f"Unknown METRIC: {METRIC}")

    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(SAMPLING_PERCENTAGE)

    R.SetInterpolator(INTERPOLATOR)

    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=OPT_LEARNING_RATE,
        minStep=OPT_MIN_STEP,
        numberOfIterations=OPT_ITERATIONS,
        gradientMagnitudeTolerance=OPT_GRADIENT_TOLERANCE,
    )
    R.SetOptimizerScalesFromPhysicalShift()

    R.SetShrinkFactorsPerLevel(shrinkFactors=SHRINK_FACTORS)
    R.SetSmoothingSigmasPerLevel(smoothingSigmas=SMOOTHING_SIGMAS)
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()

    return R


def initial_transform(fixed: sitk.Image, moving: sitk.Image) -> sitk.Transform:
    tx_class = sitk.Euler2DTransform if TRANSFORM_TYPE == "rigid" else sitk.AffineTransform
    if TRANSFORM_TYPE not in ("rigid", "affine"):
        raise ValueError(f"Unknown TRANSFORM_TYPE: {TRANSFORM_TYPE}")

    return sitk.CenteredTransformInitializer(
        fixed, moving,
        sitk.Euler2DTransform() if TRANSFORM_TYPE == "rigid" else sitk.AffineTransform(2),
        sitk.CenteredTransformInitializerFilter.GEOMETRY,
    )


def extract_transform_params(final_tx: sitk.Transform):
    """Return (translation_mm, rotation_deg) regardless of rigid/affine."""
    params = final_tx.GetParameters()
    if TRANSFORM_TYPE == "rigid":
        # Euler2DTransform params: (angle, tx, ty)
        angle_rad, tx, ty = params
        rot_deg = np.degrees(angle_rad)
        return (tx, ty), rot_deg
    else:
        # AffineTransform(2) params: (a11, a12, a21, a22, tx, ty)
        a11, a12, a21, a22, tx, ty = params
        # approximate rotation from the linear part
        rot_deg = np.degrees(np.arctan2(a21, a11))
        return (tx, ty), rot_deg


def _run_registration(fixed: sitk.Image, moving: sitk.Image, result: PairResult):
    """Shared registration core. Mutates `result` in place, returns final_tx."""
    R = build_registration_method()
    tx0 = initial_transform(fixed, moving)
    R.SetInitialTransform(tx0, inPlace=False)

    final_tx = R.Execute(fixed, moving)

    translation_mm, rotation_deg = extract_transform_params(final_tx)
    result.final_metric = R.GetMetricValue()
    result.translation_mm = translation_mm
    result.rotation_deg = rotation_deg
    result.iterations_used = R.GetOptimizerIteration()
    result.stop_condition = R.GetOptimizerStopConditionDescription()
    return final_tx


def register_pair(fixed_path: str, moving_path: str, out_dir: str,
                   patient_id: str, sequence: str) -> PairResult:
    t0 = time.time()
    result = PairResult(patient_id=patient_id, sequence=sequence,
                         fixed_path=fixed_path, moving_path=moving_path,
                         success=False)
    try:
        fixed = load_slice(fixed_path)
        moving = load_slice(moving_path)

        final_tx = _run_registration(fixed, moving, result)

        if SAVE_REGISTERED_IMAGES:
            resampled = sitk.Resample(
                moving, fixed, final_tx, INTERPOLATOR, 0.0, moving.GetPixelID()
            )
            reg_dir = Path(out_dir) / REGISTERED_SUBDIR
            reg_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{patient_id}_{sequence}_{Path(moving_path).stem}_reg.tif"
            out_path = str(reg_dir / out_name)
            sitk.WriteImage(sitk.Cast(resampled, sitk.sitkFloat32), out_path)
            result.registered_path = out_path

        result.success = True

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
        result.error += "\n" + traceback.format_exc(limit=3)

    result.elapsed_s = time.time() - t0
    return result


def register_pair_from_arrays(fixed_arr: np.ndarray, moving_arr: np.ndarray,
                               out_dir: str, patient_id: str, sequence: str,
                               row_idx: int) -> PairResult:
    """Same as register_pair but source images are in-memory 2D numpy slices
    (e.g. one row of a stacked .npy volume) instead of on-disk files."""
    t0 = time.time()
    fixed_label = f"row{row_idx}_ref"
    moving_label = f"row{row_idx}_fast"
    result = PairResult(patient_id=patient_id, sequence=sequence,
                         fixed_path=fixed_label, moving_path=moving_label,
                         success=False)
    try:
        fixed = array_to_slice(fixed_arr)
        moving = array_to_slice(moving_arr)

        final_tx = _run_registration(fixed, moving, result)

        if SAVE_REGISTERED_IMAGES:
            resampled = sitk.Resample(
                moving, fixed, final_tx, INTERPOLATOR, 0.0, moving.GetPixelID()
            )
            reg_dir = Path(out_dir) / REGISTERED_SUBDIR
            reg_dir.mkdir(parents=True, exist_ok=True)
            out_name = f"{patient_id}_{sequence}_row{row_idx}_reg.tif"
            out_path = str(reg_dir / out_name)
            sitk.WriteImage(sitk.Cast(resampled, sitk.sitkFloat32), out_path)
            result.registered_path = out_path

        result.success = True

    except Exception as e:
        result.error = f"{type(e).__name__}: {e}"
        result.error += "\n" + traceback.format_exc(limit=3)

    result.elapsed_s = time.time() - t0
    return result


# =============================================================================
# Batch driver
# =============================================================================

def read_manifest(manifest_path: str):
    rows = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        required = {"patient_id", "sequence", "fixed_path", "moving_path"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {missing}")
        for row in reader:
            rows.append(row)
    return rows


def flag_outliers(results: list) -> list:
    """Add an 'outlier_reason' field by mutating and returning dicts."""
    metrics = np.array([r.final_metric for r in results if r.success and not np.isnan(r.final_metric)])
    mean, std = (metrics.mean(), metrics.std()) if len(metrics) > 0 else (0.0, 1.0)
    std = std if std > 1e-9 else 1e-9

    rows = []
    for r in results:
        reasons = []
        if not r.success:
            reasons.append("registration_failed")
        else:
            z = abs((r.final_metric - mean) / std)
            if z > METRIC_OUTLIER_Z:
                reasons.append(f"metric_zscore_{z:.1f}")
            tx, ty = r.translation_mm
            if abs(tx) > MAX_TRANSLATION_MM or abs(ty) > MAX_TRANSLATION_MM:
                reasons.append("large_translation")
            if abs(r.rotation_deg) > MAX_ROTATION_DEG:
                reasons.append("large_rotation")

        rows.append({
            "patient_id": r.patient_id,
            "sequence": r.sequence,
            "fixed_path": r.fixed_path,
            "moving_path": r.moving_path,
            "success": r.success,
            "final_metric": r.final_metric,
            "translation_x_mm": r.translation_mm[0],
            "translation_y_mm": r.translation_mm[1],
            "rotation_deg": r.rotation_deg,
            "iterations_used": r.iterations_used,
            "stop_condition": r.stop_condition,
            "registered_path": r.registered_path,
            "elapsed_s": round(r.elapsed_s, 3),
            "outlier_flags": ";".join(reasons) if reasons else "",
            "error": r.error.replace("\n", " | "),
        })
    return rows


def write_log(rows: list, out_dir: str):
    log_path = Path(out_dir) / LOG_CSV_NAME
    if not rows:
        print("No results to log.")
        return log_path
    fieldnames = list(rows[0].keys())
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return log_path


def test_index_ssim_psnr(fast_npy: str, ref_npy: str, row_idx: int,
                          patient_id: str = "", sequence: str = "",
                          plot_path: str = None, show: bool = False):
    """
    Spot-check one slice pair: compute SSIM/PSNR before registration (raw
    fixed vs moving) and after (fixed vs registered moving), so you can see
    the improvement registration buys before trusting it on the full stack.

    If plot_path is given (or show=True), also renders fixed/moving/
    registered images plus the absolute error map before and after.
    """
    from skimage.metrics import structural_similarity as ssim
    from skimage.metrics import peak_signal_noise_ratio as psnr

    fixed_stack = np.load(ref_npy)
    moving_stack = np.load(fast_npy)
    fixed_arr = fixed_stack[row_idx]
    moving_arr = moving_stack[row_idx]

    data_range = fixed_arr.max() - fixed_arr.min()
    ssim_before = ssim(fixed_arr, moving_arr, data_range=data_range)
    psnr_before = psnr(fixed_arr, moving_arr, data_range=data_range)

    fixed_img = array_to_slice(fixed_arr)
    moving_img = array_to_slice(moving_arr)
    dummy_result = PairResult(patient_id=patient_id, sequence=sequence,
                               fixed_path=f"row{row_idx}_ref",
                               moving_path=f"row{row_idx}_fast", success=False)
    final_tx = _run_registration(fixed_img, moving_img, dummy_result)
    resampled = sitk.Resample(moving_img, fixed_img, final_tx, INTERPOLATOR,
                               0.0, moving_img.GetPixelID())
    registered_arr = sitk.GetArrayFromImage(resampled)

    ssim_after = ssim(fixed_arr, registered_arr, data_range=data_range)
    psnr_after = psnr(fixed_arr, registered_arr, data_range=data_range)

    print(f"Row {row_idx}: SSIM {ssim_before:.4f} -> {ssim_after:.4f} "
          f"| PSNR {psnr_before:.2f} -> {psnr_after:.2f} dB "
          f"| translation_mm={dummy_result.translation_mm} "
          f"rotation_deg={dummy_result.rotation_deg:.3f} "
          f"metric={dummy_result.final_metric:.4f}")

    if plot_path or show:
        error_before = np.abs(fixed_arr - moving_arr)
        error_after = np.abs(fixed_arr - registered_arr)
        err_vmax = max(error_before.max(), error_after.max())

        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))

        axes[0, 0].imshow(fixed_arr, cmap="gray")
        axes[0, 0].set_title("fixed (ref)")
        axes[0, 1].imshow(moving_arr, cmap="gray")
        axes[0, 1].set_title("moving (fast), before")
        im0 = axes[0, 2].imshow(error_before, cmap="hot", vmin=0, vmax=err_vmax)
        axes[0, 2].set_title(f"|error| before\nSSIM={ssim_before:.4f} PSNR={psnr_before:.2f}dB")
        fig.colorbar(im0, ax=axes[0, 2], fraction=0.046)

        axes[1, 0].imshow(fixed_arr, cmap="gray")
        axes[1, 0].set_title("fixed (ref)")
        axes[1, 1].imshow(registered_arr, cmap="gray")
        axes[1, 1].set_title("moving, after registration")
        im1 = axes[1, 2].imshow(error_after, cmap="hot", vmin=0, vmax=err_vmax)
        axes[1, 2].set_title(f"|error| after\nSSIM={ssim_after:.4f} PSNR={psnr_after:.2f}dB")
        fig.colorbar(im1, ax=axes[1, 2], fraction=0.046)

        for ax in axes.ravel():
            ax.axis("off")
        fig.suptitle(f"row {row_idx} - {patient_id} {sequence}".strip())
        fig.tight_layout()

        if plot_path:
            fig.savefig(plot_path, dpi=150)
            print(f"Saved plot to {plot_path}")
        if show:
            plt.show()
        plt.close(fig)

    return {
        "ssim_before": ssim_before, "ssim_after": ssim_after,
        "psnr_before": psnr_before, "psnr_after": psnr_after,
        "translation_mm": dummy_result.translation_mm,
        "rotation_deg": dummy_result.rotation_deg,
        "final_metric": dummy_result.final_metric,
    }


def run_batch_npy(fast_npy: str, ref_npy: str, metadata_csv: str, out_dir: str,
                   n_workers: int = N_WORKERS):
    """
    Register a stack of paired slices stored as two .npy volumes of shape
    (N, H, W): `ref_npy` = fixed/clean, `fast_npy` = moving/noisy. Per-row
    patient_id/sequence come from metadata_csv (row order must line up 1:1
    with the array's first axis, as in T2-TRA-TSE/metadata.csv).
    """
    fixed_stack = np.load(ref_npy)
    moving_stack = np.load(fast_npy)
    if fixed_stack.shape != moving_stack.shape:
        raise ValueError(f"Shape mismatch: ref {fixed_stack.shape} vs fast {moving_stack.shape}")

    meta_rows = []
    with open(metadata_csv, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            meta_rows.append(row)
    if len(meta_rows) != fixed_stack.shape[0]:
        raise ValueError(
            f"metadata.csv has {len(meta_rows)} rows but npy stack has {fixed_stack.shape[0]} slices"
        )

    print(f"Loaded {fixed_stack.shape[0]} slice pairs from {fast_npy} / {ref_npy}")

    tasks = []
    for i, row in enumerate(meta_rows):
        tasks.append((fixed_stack[i], moving_stack[i], out_dir,
                      row["patient_id"], row["sequence"], i))

    results = []
    if n_workers <= 1:
        for i, t in enumerate(tasks):
            results.append(register_pair_from_arrays(*t))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(tasks)} done")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(register_pair_from_arrays, *t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures)):
                results.append(fut.result())
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(tasks)} done")

    rows_out = flag_outliers(results)
    log_path = write_log(rows_out, out_dir)

    n_success = sum(r["success"] for r in rows_out)
    n_flagged = sum(1 for r in rows_out if r["outlier_flags"])
    print(f"\nDone. {n_success}/{len(rows_out)} succeeded. "
          f"{n_flagged} flagged for review. Log written to {log_path}")
    return log_path


def run_batch(manifest_path: str, out_dir: str, n_workers: int = N_WORKERS):
    rows_in = read_manifest(manifest_path)
    print(f"Loaded {len(rows_in)} pairs from {manifest_path}")

    tasks = []
    for row in rows_in:
        # respect FIXED_IS: swap fixed/moving if the manifest's "fixed_path"
        # column doesn't already correspond to the chosen reference. Here we
        # assume manifest columns are literally named fixed_path/moving_path
        # already reflecting FIXED_IS - adjust if your CSV instead has
        # clean_path/noisy_path columns.
        tasks.append((row["fixed_path"], row["moving_path"], out_dir,
                      row["patient_id"], row["sequence"]))

    results = []
    if n_workers <= 1:
        for i, t in enumerate(tasks):
            results.append(register_pair(*t))
            if (i + 1) % 100 == 0:
                print(f"  {i + 1}/{len(tasks)} done")
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(register_pair, *t): t for t in tasks}
            for i, fut in enumerate(as_completed(futures)):
                results.append(fut.result())
                if (i + 1) % 100 == 0:
                    print(f"  {i + 1}/{len(tasks)} done")

    rows_out = flag_outliers(results)
    log_path = write_log(rows_out, out_dir)

    n_success = sum(r["success"] for r in rows_out)
    n_flagged = sum(1 for r in rows_out if r["outlier_flags"])
    print(f"\nDone. {n_success}/{len(rows_out)} succeeded. "
          f"{n_flagged} flagged for review. Log written to {log_path}")
    return log_path


# =============================================================================
# CLI
# =============================================================================

def main():
    # No CLI args (e.g. hit Run/F5 in VS Code) -> just use the RUN DEFAULTS
    # config block near the top of the file instead of parsing argv.
    if len(sys.argv) == 1:
        if RUN_MODE == "test_index":
            plot_path = None
            if TEST_SAVE_PLOT:
                os.makedirs(OUT_DIR, exist_ok=True)
                plot_path = str(Path(OUT_DIR) / f"row{TEST_INDEX}_before_after.png")
            test_index_ssim_psnr(FAST_NPY_PATH, REF_NPY_PATH, TEST_INDEX,
                                  plot_path=plot_path, show=TEST_SHOW_PLOT)
        elif RUN_MODE == "batch":
            os.makedirs(OUT_DIR, exist_ok=True)
            run_batch_npy(FAST_NPY_PATH, REF_NPY_PATH, METADATA_CSV_PATH, OUT_DIR,
                          n_workers=N_WORKERS)
        else:
            raise ValueError(f"Unknown RUN_MODE: {RUN_MODE!r}, use 'test_index' or 'batch'")
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",
                         help="CSV with columns: patient_id, sequence, fixed_path, moving_path")
    parser.add_argument("--fast-npy",
                         help="Path to moving/noisy stack .npy, shape (N, H, W)")
    parser.add_argument("--ref-npy",
                         help="Path to fixed/clean stack .npy, shape (N, H, W)")
    parser.add_argument("--metadata",
                         help="metadata.csv with patient_id/sequence per row, aligned to the npy stacks")
    parser.add_argument("--out-dir",
                         help="Directory to write registered images and the log CSV")
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    parser.add_argument("--test-index", type=int,
                         help="Skip batch run; just print SSIM/PSNR before/after "
                              "registration for this row of --fast-npy/--ref-npy")
    parser.add_argument("--plot", nargs="?", const="", default=None,
                         help="With --test-index, save error-map plot. Optional path "
                              "(default: <out-dir or cwd>/row<idx>_before_after.png)")
    parser.add_argument("--show", action="store_true",
                         help="With --test-index, display the plot interactively")
    args = parser.parse_args()

    if args.test_index is not None:
        if not (args.fast_npy and args.ref_npy):
            parser.error("--test-index requires --fast-npy and --ref-npy")
        plot_path = None
        if args.plot is not None:
            plot_path = args.plot or str(
                Path(args.out_dir or ".") / f"row{args.test_index}_before_after.png"
            )
        test_index_ssim_psnr(args.fast_npy, args.ref_npy, args.test_index,
                              plot_path=plot_path, show=args.show)
        return

    if not args.out_dir:
        parser.error("--out-dir is required")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.fast_npy or args.ref_npy or args.metadata:
        if not (args.fast_npy and args.ref_npy and args.metadata):
            parser.error("--fast-npy, --ref-npy and --metadata must be given together")
        run_batch_npy(args.fast_npy, args.ref_npy, args.metadata, args.out_dir,
                      n_workers=args.workers)
    elif args.manifest:
        run_batch(args.manifest, args.out_dir, n_workers=args.workers)
    else:
        parser.error("Provide either --manifest or --fast-npy/--ref-npy/--metadata")


if __name__ == "__main__":
    main()


# =============================================================================
# Workflow notes (spot-check outliers, visual sanity checks)
# =============================================================================
#
# 1. Run on a small pilot subset first (e.g. 1 sequence x 20 patients) with
#    N_WORKERS=1 so you can read tracebacks directly if something breaks.
#
# 2. Inspect registration_log.csv:
#      - Sort by final_metric (Mattes MI is *negative*, so most negative =
#        best match; values near 0 = poor/failed alignment).
#      - Look at the outlier_flags column for anything flagged.
#
# 3. For flagged pairs, overlay fixed vs. registered-moving (e.g. checkerboard
#    or difference image) to confirm whether it's:
#      a) genuinely bad registration (try affine, or increase OPT_ITERATIONS)
#      b) a mismatched pair in your manifest (data bug)
#      c) legitimately large anatomical difference between acquisitions
#
# 4. Once thresholds look sane on the pilot, scale to the full 12k with
#    N_WORKERS set to your CPU core count (leave 1-2 free).
#
# 5. Keep both the *unregistered* and *registered* paths in your dataset
#    metadata - use distribution-level noise metrics (variance maps,
#    histograms) as a cross-check, since they're more robust to residual
#    misalignment than strict pixel-wise SSIM/PSNR.
