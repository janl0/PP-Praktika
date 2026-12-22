# Visualization

Both scripts need `numpy`, `matplotlib` and, for their windows, `tkinter` (`source setup.sh`
provides them). They read the runs root (`$FFT_RUNS_DIR`, default
`/work/scratch/kurse/kurs00107/$USER/runs`). The GUI window needs X forwarding (`ssh -X`).

## fftviz.py: signals and spectra

```
python3 viz/fftviz.py                                # GUI
python3 viz/fftviz.py --run DIR --save plot.png      # headless PNG (time, amplitude, phase); --db
```

In the GUI you set up a signal (or "Load config…"), **Generate** a dataset, **Run FFT** with a
backend (optionally with a run label), and inspect the time domain and spectrum. The
**Compare** tab runs `fftapp compare` on two runs. "Save config…" stores the signal so it can
be regenerated with `fftapp generate --config`. The script calls `build/fftapp` (or `--fftapp PATH`).

## perfplot.py: runtime vs. threads

Plots the timings of all runs with the same N and seed, one curve per backend.

```
python3 viz/perfplot.py                              # window with N/seed/backend selection
python3 viz/perfplot.py --list                       # what is available
python3 viz/perfplot.py --n 2^20 --seed 42 --backends radix2_omp recursive_omp --save plot.png
python3 viz/perfplot.py --n 2^20 --seed 42 --text    # in the terminal
```

Repetitions are pooled (band = min..max; `--stat`, `--no-band`).

**Plot controls (both scripts):** mouse wheel zooms, **Pan**/**Zoom** set the left-drag mode,
**Reset** restores the view, **Save…** exports PNG/PDF/SVG.
