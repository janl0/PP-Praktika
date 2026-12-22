# PP_FFT

1D FFT test application: reproducible synthetic signals, exchangeable FFT backends with
timing, terminal/GUI visualization, and a rounding-tolerant comparison of results.

## Preparation

Load the modules and the Python environment (created on first use):
```
source setup.sh
```

## Build

Requires a C++17 compiler with OpenMP and CMake ≥ 3.16.

```
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
```

## Usage

`build/fftapp --help` gives an overview of all commands, and `build/fftapp <command> --help`
lists all options of a command.

Results go to `$FFT_RUNS_DIR`, generated datasets to `$FFT_DATA_DIR`
(defaults: `/work/scratch/kurse/kurs00107/$USER/runs` and `.../data`), into a directory
named by `--label` (`_2`, `_3`, ... if reused), or by `--out DIR`.

```
R=/work/scratch/kurse/kurs00107/$USER/runs

# Run an FFT (input generated in memory; N must be a power of two: --n 2^20 or --log2n 20)
build/fftapp run --backend radix2    --log2n 20 --seed 42 --repeat 5 --label baseline
build/fftapp run --backend recursive --log2n 20 --seed 42 --repeat 5 --label recursive

# Compare two results: labels, speedup and verdict
# (exit 0 = equal within rounding, 1 = different, 2 = not comparable)
build/fftapp compare $R/baseline $R/recursive

# Repeat a measurement exactly, optionally with another backend
build/fftapp run --repeat-run $R/baseline --backend radix2_omp --label omp

# Own signal (see configs/); --n/--log2n/--seed override the file
build/fftapp run --backend radix2 --config configs/multitone.json --label mt

# Generate an input dataset once, then run on it
build/fftapp generate --config configs/multitone.json --log2n 22 --seed 7 --label sig22
build/fftapp run --backend radix2 --input /work/scratch/kurse/kurs00107/$USER/data/sig22

# Visualize in the terminal: signal, spectrum and peak table
build/fftapp show $R/baseline
build/fftapp show $R/baseline --what spectrum --db --peaks 10
build/fftapp run --backend radix2 --log2n 16 --show        # plot right after the run

# Python GUI, or save an image (see viz/README.md)
python3 viz/fftviz.py
python3 viz/fftviz.py --run $R/baseline --save plot.png
```

- **Timing** covers only the FFT itself. `--timing-csv times.csv` appends one line per run.
- **Run directory:** `meta.json` (parameters, label, timing, peaks) and `output.bin`; for
  large N use `--no-output` or `--output-sample K`. Format: `docs/FORMAT.md`.
- **Reproducibility:** the same config, N and seed always give an identical input.
- **Batch jobs:** `job.sh` for Slurm.

## Adding a backend

Create `src/backends/<name>.cpp`, implement `FftBackend` (`src/backends/backend.h`), add
`REGISTER_FFT_BACKEND(<Class>, "<name>")` and re-run cmake. Only `forward()` is timed.
The tests check every backend against `dft` automatically.
