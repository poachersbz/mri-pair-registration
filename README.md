# MRI Pair Registration

Batch rigid/affine registration for paired clinical MRI slices (clean vs.
noisy acquisitions of the same patient/sequence), using
[SimpleITK](https://simpleitk.org/).

## Why

When "clean" and "noisy" acquisitions of the same slice come from separate
scans, they aren't pixel-perfectly aligned. Computing pixel-wise metrics
(SSIM/PSNR) directly on unaligned pairs biases the numbers with alignment
error, not just noise. This script registers each noisy (moving) slice onto
its paired clean (fixed) slice first, and logs per-pair quality metrics so
you can spot outliers before trusting anything computed downstream.

## Features

- Rigid (6 DOF) or affine (12 DOF) registration via `sitk.ImageRegistrationMethod`
- Mattes mutual information or correlation similarity metric
- Multi-resolution pyramid + regular-step gradient descent optimizer
- Two input modes:
  - **npy stacks**: paired `(N, H, W)` arrays + a `metadata.csv` for per-row `patient_id`/`sequence`
  - **manifest CSV**: one row per pair, pointing at individual image files (png/tif/etc.)
- Batch mode with multiprocessing, writes a `registration_log.csv` (metric, translation, rotation, outlier flags per pair)
- Single-index spot-check mode: SSIM/PSNR before vs. after registration, plus a before/after error-map plot
- Runs either from the CLI or directly from an IDE (VS Code Run/F5) with zero args, using a config block at the top of the file

## Install

```bash
pip install -r requirements.txt
```

Python 3.9+.

## Usage

### Quick spot-check (recommended first step)

Check whether registration is actually helping on one slice before running
the full batch:

```bash
python register_pairs.py --fast-npy path/to/fast.npy --ref-npy path/to/ref.npy --test-index 0 --plot
```

Prints SSIM/PSNR before and after registration, and saves a 2x3 figure
(fixed / moving / |error| for both before and after) so you can see it, not
just the numbers.

### Full batch run — npy stacks

For paired data stored as two `(N, H, W)` numpy arrays (`ref` = fixed/clean,
`fast` = moving/noisy) plus a `metadata.csv` with `patient_id,sequence`
columns aligned row-for-row with the arrays:

```bash
python register_pairs.py --fast-npy fast.npy --ref-npy ref.npy --metadata metadata.csv --out-dir ./registered
```

### Full batch run — manifest CSV

For data stored as individual image files, point at a CSV with columns
`patient_id, sequence, fixed_path, moving_path`:

```bash
python register_pairs.py --manifest pairs.csv --out-dir ./registered
```

### Running with no arguments (VS Code Run/F5)

Edit the `RUN DEFAULTS` block near the top of `register_pairs.py` — set
`FAST_NPY_PATH`, `REF_NPY_PATH`, `METADATA_CSV_PATH`, `OUT_DIR`, and
`RUN_MODE` (`"test_index"` or `"batch"`) — then just run the script with no
CLI args. Paths can also come from environment variables of the same name
(`FAST_NPY_PATH`, `REF_NPY_PATH`, `METADATA_CSV_PATH`, `OUT_DIR`) instead of
editing the file, so multiple people can share the script without stepping
on each other's local paths.

## Configuration

All registration parameters (transform type, similarity metric, optimizer
settings, pyramid schedule, outlier thresholds) live in the `CONFIG` block
near the top of `register_pairs.py`, each with an inline comment explaining
when/why you'd change it. Notably:

- `TRANSFORM_TYPE`: `"rigid"` (default) or `"affine"` — start rigid, only go affine if you see residual scale/shear in spot checks
- `METRIC`: `"mattes_mi"` (default, robust to contrast differences) or `"correlation"`
- `METRIC_OUTLIER_Z`, `MAX_TRANSLATION_MM`, `MAX_ROTATION_DEG`: thresholds used to flag suspect pairs in the output log

## Output

- `registered_moving/*.tif`: resampled moving images aligned to their fixed pair
- `registration_log.csv`: one row per pair — final metric value, translation (mm), rotation (deg), iterations used, stop condition, and `outlier_flags` for anything that looks off

## Workflow notes

1. Run on a small pilot subset first (`--workers 1` so tracebacks are readable) before scaling to the full dataset.
2. Sort `registration_log.csv` by `final_metric` (Mattes MI is negative — more negative is better) and check `outlier_flags`.
3. For flagged pairs, visually compare fixed vs. registered-moving (checkerboard or difference image) to tell apart: genuinely bad registration, a mismatched pair in your manifest, or legitimate large anatomical difference.
4. Once thresholds look sane on the pilot, scale up `--workers` to your core count (leave 1-2 free).
5. Keep both unregistered and registered paths in your dataset metadata — distribution-level noise metrics are a useful cross-check since they're more robust to residual misalignment than strict pixel-wise SSIM/PSNR.

## License

MIT — see [LICENSE](LICENSE).
