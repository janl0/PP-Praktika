#!/usr/bin/env python3
"""fftviz: GUI and headless plots for PP_FFT run directories.

  fftviz.py                              GUI (tkinter + embedded matplotlib)
  fftviz.py --run DIR --save plot.png    headless: time, amplitude and phase as PNG
  common option: --fftapp PATH           default: <repo>/build/fftapp, then PATH

The GUI runs fftapp subprocesses in worker threads; widgets are only touched from the
main thread (results come back through a queue polled with after()).
"""
import argparse
import base64
import io
import copy
import datetime as dt
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO = Path(__file__).resolve().parent.parent

def default_root(env_var, name):
    """Same default as fftapp: $FFT_RUNS_DIR/$FFT_DATA_DIR, else /work/scratch/kurse/kurs00107/<user>/<name>."""
    import getpass
    return Path(os.environ.get(env_var) or f"/work/scratch/kurse/kurs00107/{getpass.getuser()}/{name}")
MAX_POINTS = 4000          # plotted points per curve; larger data is reduced first
DB_RANGE = 120.0           # dB plots are clamped to max - 120 dB
PHASE_THRESHOLD = 10.0     # phase is shown for bins with amplitude > this x median amplitude

TOP_KEYS = {"n", "seed", "sample_rate", "dc_offset", "components", "noise"}
NOISE_TYPES = ("gaussian", "uniform", "none")
PERIODIC = ("sine", "cosine", "square", "sawtooth")
COMPONENT_KEYS = {t: ("amplitude", "frequency", "phase") for t in PERIODIC}
COMPONENT_KEYS["chirp"] = ("amplitude", "f0", "f1", "phase")
COMPONENT_KEYS["impulse"] = ("amplitude", "position")
FIELD_DEFAULTS = {"amplitude": 1.0, "frequency": 50.0, "phase": 0.0, "f0": 10.0, "f1": 200.0, "position": 0}

DEFAULT_CONFIG = {
    "n": 4096,
    "seed": 42,
    "sample_rate": 1000.0,
    "dc_offset": 0.0,
    "components": [
        {"type": "sine", "amplitude": 1.0, "frequency": 50.0, "phase": 0.0},
        {"type": "sine", "amplitude": 0.5, "frequency": 120.0, "phase": 1.57},
    ],
    "noise": {"type": "gaussian", "sigma": 0.3},
}


# ---------------------------------------------------------------- fftapp access

class FFTAppError(RuntimeError):
    def __init__(self, args, code, stdout, stderr):
        self.code = code
        text = stderr.strip() or stdout.strip() or "(no output)"
        super().__init__(f"fftapp {' '.join(args)} failed with exit code {code}:\n{text}")


def find_fftapp(explicit=None):
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        raise FileNotFoundError(f"fftapp not found: {explicit}")
    local = REPO / "build" / "fftapp"
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which("fftapp")
    if found:
        return found
    raise FileNotFoundError("fftapp not found (build/fftapp missing and not on PATH); use --fftapp PATH")


def run_fftapp(exe, args):
    return subprocess.run([exe, *args], capture_output=True, text=True)


def call_fftapp(exe, args, ok_codes=(0,)):
    proc = run_fftapp(exe, args)
    if proc.returncode not in ok_codes:
        raise FFTAppError(args, proc.returncode, proc.stdout, proc.stderr)
    return proc.stdout


def list_backends(exe):
    return [line.strip() for line in call_fftapp(exe, ["--list-backends"]).splitlines() if line.strip()]


# ---------------------------------------------------------------- run directories

class RunDir:
    """A run directory: meta.json plus optional clean.bin, input.bin, output.bin."""

    def __init__(self, path):
        self.path = Path(path)
        meta_path = self.path / "meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"{self.path}: no meta.json (not a run directory)")
        self.meta = json.loads(meta_path.read_text())
        self.signal = self.meta.get("signal", {})
        self.n = int(self.signal.get("n", 0))
        self.fs = float(self.signal.get("sample_rate", 1000.0))

    def file(self, key, default_name):
        files = self.meta.get("files")
        name = files.get(key) if isinstance(files, dict) else default_name
        if not name:
            return None
        p = self.path / name
        return p if p.is_file() else None

    def output_spectrum(self):
        """(bins, X, stride) for bins 0..N/2, or None when there is no output.bin."""
        out = self.meta.get("output", {})
        layout = out.get("layout", "none")
        p = self.file("output", "output.bin")
        if p is None or layout == "none":
            return None
        X = np.fromfile(p, dtype="<c16")
        stride = 1 if layout == "full" else max(1, int(out.get("stride", 1)))
        bins = np.arange(len(X), dtype=np.int64) * stride
        keep = bins <= self.n // 2
        return bins[keep], X[keep], stride

    def configured_frequencies(self):
        marks = []
        for c in self.signal.get("components", []):
            t = c.get("type")
            if t in PERIODIC:
                marks.append((float(c.get("frequency", 0.0)), t))
            elif t == "chirp":
                marks.append((float(c.get("f0", 0.0)), "chirp f0"))
                marks.append((float(c.get("f1", 0.0)), "chirp f1"))
        return marks


def read_time_files(run):
    ip, cp = run.file("input", "input.bin"), run.file("clean", "clean.bin")
    noisy = np.fromfile(ip, dtype="<f8") if ip else None
    clean = np.fromfile(cp, dtype="<f8") if cp else None
    return noisy, clean


def load_time(run, exe):
    """(noisy, clean, note). Missing time data is regenerated from meta.signal with fftapp."""
    noisy, clean = read_time_files(run)
    if noisy is not None or clean is not None:
        return noisy, clean, "time data from run dir"
    src = run.meta.get("input", {})
    if src.get("source") == "file":
        src_dir = src.get("path", "")
        if src_dir and (Path(src_dir) / "meta.json").is_file():
            noisy, clean = read_time_files(RunDir(src_dir))
            if noisy is not None or clean is not None:
                return noisy, clean, f"time data from {src_dir}"
        return None, None, "input dir of this run is not available"
    with tempfile.TemporaryDirectory(prefix="fftviz_") as tmp:
        cfg = Path(tmp) / "signal.json"
        cfg.write_text(json.dumps(run.signal))
        gen = Path(tmp) / "gen"
        call_fftapp(exe, ["generate", "--config", str(cfg), "--out", str(gen)])
        noisy, clean = read_time_files(RunDir(gen))
    return noisy, clean, "time data regenerated from meta.signal"


def amplitudes(bins, X, n):
    """Single-sided amplitude estimate per bin (DC and Nyquist use |X|/N) and phase."""
    amp = np.abs(X) * 2.0 / n
    special = (bins == 0) | (bins == n // 2)
    amp[special] = np.abs(X[special]) / n
    return amp, np.angle(X)


# ---------------------------------------------------------------- plotting helpers

def reduce_max(y, max_points=MAX_POINTS):
    """Maximum per group of bins; keeps peaks visible in a long spectrum."""
    if len(y) <= max_points:
        return np.arange(len(y)), y
    b = -(-len(y) // max_points)
    nb = -(-len(y) // b)
    yp = np.concatenate([y, np.full(nb * b - len(y), -np.inf)]).reshape(nb, b)
    return np.arange(nb) * b + (b - 1) / 2, yp.max(axis=1)


def reduce_minmax(y, max_points=MAX_POINTS):
    """Min and max per block of samples (time domain)."""
    b = -(-len(y) // max_points)
    nb = -(-len(y) // b)
    yp = np.concatenate([y, np.full(nb * b - len(y), np.nan)]).reshape(nb, b)
    return np.arange(nb) * b + (b - 1) / 2, np.nanmin(yp, axis=1), np.nanmax(yp, axis=1)


LINE_LIMIT = 20000  # visible samples up to which the raw data is drawn as lines


class TimeSeriesPlot:
    """Noisy (thin gray) and clean (blue, on top) series.

    Raw lines while the visible range has at most LINE_LIMIT samples, min/max envelopes
    above that. With interactive=True the visible range is re-decimated on every zoom
    or pan (xlim_changed), so zooming into a large N shows the real samples.
    """

    def __init__(self, ax, fs, noisy, clean, interactive=False):
        self.ax = ax
        self.fs = fs
        self.series = []
        if noisy is not None:
            self.series.append((noisy, "noisy (FFT input)", "0.55", 0.7, 2))
        if clean is not None:
            self.series.append((clean, "clean", "C0", 1.2, 3))
        self.artists = []
        self.cid = None
        self._in_callback = False
        self.n = max((len(y) for y, *_ in self.series), default=0)
        ax.clear()
        ax.set_title("Time domain")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("amplitude")
        ax.grid(alpha=0.3)
        if self.n == 0:
            ax.text(0.5, 0.5, "no time-domain data", ha="center", va="center", transform=ax.transAxes)
            return
        ax.set_xlim(0.0, (self.n - 1) / fs if self.n > 1 else 1.0 / fs)  # also disables x autoscale
        if interactive:
            self.cid = ax.callbacks.connect("xlim_changed", self._on_xlim)
        self.draw()

    def draw(self):
        ax = self.ax
        for a in self.artists:
            a.remove()
        self.artists = []
        old_legend = ax.get_legend()
        if old_legend is not None:
            old_legend.remove()
        x0, x1 = ax.get_xlim()
        i0 = max(0, int(math.floor(x0 * self.fs)))
        i1 = min(self.n, int(math.ceil(x1 * self.fs)) + 1)
        if i1 <= i0:
            return
        count = i1 - i0
        lows, highs = [], []
        for y_full, label, color, lw, z in self.series:
            y = y_full[i0:min(i1, len(y_full))]
            if len(y) == 0:
                continue
            if count <= LINE_LIMIT:
                t = np.arange(i0, i0 + len(y)) / self.fs
                (line,) = ax.plot(t, y, color=color, lw=lw, zorder=z, label=label)
                self.artists.append(line)
                lows.append(float(y.min()))
                highs.append(float(y.max()))
            else:
                centers, lo, hi = reduce_minmax(y)
                band = ax.fill_between((i0 + centers) / self.fs, lo, hi, color=color, alpha=0.5,
                                       lw=0, zorder=z, label=label + " (min/max)")
                self.artists.append(band)
                lows.append(float(np.nanmin(lo)))
                highs.append(float(np.nanmax(hi)))
        if not lows:
            return
        lo, hi = min(lows), max(highs)
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        ax.set_ylim(lo - pad, hi + pad)
        ax.legend(loc="upper right", fontsize="small")

    def _on_xlim(self, _ax):
        if self._in_callback:
            return
        self._in_callback = True
        try:
            self.draw()
        finally:
            self._in_callback = False

    def close(self):
        if self.cid is not None:
            self.ax.callbacks.disconnect(self.cid)
            self.cid = None


def draw_time(ax, fs, noisy, clean, interactive=False):
    return TimeSeriesPlot(ax, fs, noisy, clean, interactive)


def place_marks(ax, marks):
    """Vertical lines at the configured frequencies; labels staggered over four heights."""
    for j, (f, label) in enumerate(sorted(marks)):
        ax.axvline(f, ls="--", color="C3", alpha=0.6, lw=0.8)
        ax.annotate(f"{label} {f:g} Hz", (f, 0.98 - 0.08 * (j % 4)), xycoords=("data", "axes fraction"),
                    xytext=(3, 0), textcoords="offset points", va="top", color="C3", fontsize="small",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))


def draw_spectrum(ax_amp, ax_phase, fs, n, bins, amp, phase, db, marks):
    ax_amp.clear()
    ax_amp.grid(alpha=0.3)
    freqs = bins * fs / n
    if db:
        top = 20 * math.log10(max(amp.max(), 1e-300))
        vals = 20 * np.log10(np.maximum(amp, 1e-300))
        vals = np.maximum(vals, top - DB_RANGE)
        x, y = reduce_max(vals)
        ax_amp.set_ylabel("dB")
        title = "Spectrum, magnitude [dB]"
    else:
        x, y = reduce_max(amp)
        ax_amp.set_ylabel("amplitude")
        title = "Spectrum, linear amplitude"
    ax_amp.plot(np.interp(x, np.arange(len(freqs)), freqs), y, color="C0", lw=0.8)
    ax_amp.set_title(title)
    place_marks(ax_amp, marks)
    if ax_phase is not None:
        ax_phase.clear()
        ax_phase.grid(alpha=0.3)
        # phase of noise-only bins is clutter: keep bins well above the noise floor
        thr = PHASE_THRESHOLD * float(np.median(amp))
        idx = np.nonzero(amp > thr)[0]
        if len(idx) > MAX_POINTS:
            idx = idx[:: -(-len(idx) // MAX_POINTS)]
        if len(idx):
            ax_phase.plot(freqs[idx], phase[idx], "o", ms=2.5, color="C1")
        else:
            ax_phase.text(0.5, 0.5, f"no bins above {PHASE_THRESHOLD:g}x median amplitude",
                          ha="center", va="center", transform=ax_phase.transAxes)
        ax_phase.set_ylim(-math.pi * 1.05, math.pi * 1.05)
        ax_phase.set_ylabel(f"phase [rad]\nonly amp > {PHASE_THRESHOLD:g}x median")
        for f, _ in marks:
            ax_phase.axvline(f, ls="--", color="C3", alpha=0.6, lw=0.8)
    last = ax_phase if ax_phase is not None else ax_amp
    last.set_xlabel("frequency [Hz]")


def timing_text(meta):
    t = meta.get("timing")
    if not t:
        return "no timing data"
    prefix = f"[{meta['label']}] " if meta.get("label") else ""
    return (f"{prefix}backend {meta.get('backend', '?')}: median {t.get('median_ms', 0):.4g} ms "
            f"(min {t.get('min_ms', 0):.4g}, max {t.get('max_ms', 0):.4g}, "
            f"repeat {t.get('repeat', '?')}, warmup {t.get('warmup', '?')})")


def render_run(fig, run, noisy, clean, db=False):
    """Three stacked panels: time, amplitude, phase. Used by the headless mode."""
    fig.clear()
    ax_t, ax_a, ax_p = fig.subplots(3, 1, gridspec_kw={"height_ratios": [1, 1.3, 0.8]})
    draw_time(ax_t, run.fs, noisy, clean)
    spec = run.output_spectrum()
    if spec is None:
        ax_a.text(0.5, 0.5, "no output.bin in this run", ha="center", va="center", transform=ax_a.transAxes)
        ax_p.set_axis_off()
    else:
        bins, X, _ = spec
        amp, ph = amplitudes(bins, X, run.n)
        draw_spectrum(ax_a, ax_p, run.fs, run.n, bins, amp, ph, db, run.configured_frequencies())
    fig.suptitle(f"{run.path.name}   N={run.n}  fs={run.fs:g} Hz   {timing_text(run.meta)}", fontsize="small")
    fig.tight_layout()


# ---------------------------------------------------------------- headless

def headless(args):
    exe = find_fftapp(args.fftapp)
    run = RunDir(args.run)
    noisy, clean, note = load_time(run, exe)
    fig = Figure(figsize=(10, 9), dpi=110)
    FigureCanvasAgg(fig)
    render_run(fig, run, noisy, clean, db=args.db)
    fig.savefig(args.save)
    print(f"wrote {args.save} ({note})")
    return 0


# ---------------------------------------------------------------- GUI

def label_to_dirname(label):
    """Same mapping as fftapp: characters other than [A-Za-z0-9._-] become '_'."""
    d = "".join(c if (c.isascii() and c.isalnum()) or c in "._-" else "_" for c in label)
    return "_" if d in (".", "..") else d


def run_name(meta, fallback):
    """Display name of a run: its label, else the given fallback (e.g. the directory name)."""
    return meta.get("label") or fallback


def next_free_dir(path):
    """Same scheme as fftapp for labeled runs: path, else path_2, path_3, ..."""
    k, cand = 2, path
    while cand.exists():
        cand = path.with_name(f"{path.name}_{k}")
        k += 1
    return cand


def unique_dir(base, stem):
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    cand = base / f"{stem}_{ts}"
    k = 2
    while cand.exists():
        cand = base / f"{stem}_{ts}_{k}"
        k += 1
    return cand


def config_from_file(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a JSON object")
    unknown = set(data) - TOP_KEYS
    if unknown:
        raise ValueError(f"unknown key(s) in config: {', '.join(sorted(unknown))}")
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    cfg.update(data)  # a "components" list replaces the default list
    for i, c in enumerate(cfg["components"], 1):
        t = c.get("type")
        if t not in COMPONENT_KEYS:
            raise ValueError(f"component {i}: unknown type {t!r}")
        bad = set(c) - {"type"} - set(COMPONENT_KEYS[t])
        if bad:
            raise ValueError(f"component {i} ({t}): unknown key(s) {', '.join(sorted(bad))}")
    if "noise" in data:
        bad = set(data["noise"]) - {"type", "sigma"}
        if bad:
            raise ValueError(f"noise: unknown key(s) {', '.join(sorted(bad))}")
    return cfg


def gui(args):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox

    try:
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        interactive_ok = True
    except ImportError as exc:  # matplotlib's Tk canvas imports PIL.ImageTk
        interactive_ok = False
        print(f"fftviz: interactive plots unavailable ({exc}); showing static images. "
              "Install python3-pil.imagetk for the zoom/pan toolbar.", file=sys.stderr)

    class StaticView:
        """Interactive figure without PIL.ImageTk: the figure is rendered to PNG at the canvas size
        and drawn on a tk.Canvas, so pixels map 1:1 to figure coordinates. Pan and Zoom (box) are
        left-drag modes, the mouse wheel zooms around the cursor, Reset returns to the limits of
        the last plot (recorded by new_plot), Save exports the current view."""

        DPI = 100
        INTERVAL = 0.05  # seconds between renders while dragging or wheeling

        def __init__(self, parent, fig, log):
            self.fig = fig
            self.log = log
            self.jobs = {}
            self.home = []
            self.drag = None
            self.rect = None
            self.photo = None
            self.last_size = None
            self.last_render = 0.0
            self.frame = tk.Frame(parent)
            self.frame.pack(fill="both", expand=True)
            bar = tk.Frame(self.frame)
            bar.pack(side="top", fill="x")
            self.mode = tk.StringVar(value="pan")
            for text in ("Pan", "Zoom"):
                tk.Radiobutton(bar, text=text, value=text.lower(), variable=self.mode,
                               indicatoron=False, width=6).pack(side="left", padx=(0, 2))
            tk.Button(bar, text="Reset", width=6, command=self.reset).pack(side="left", padx=2)
            tk.Button(bar, text="Save\u2026", width=6, command=self.save).pack(side="left", padx=2)
            self.status = tk.Label(bar, anchor="w")
            self.status.pack(side="left", fill="x", expand=True, padx=8)
            self.canvas = tk.Canvas(self.frame, bg="white", highlightthickness=0, width=800, height=450)
            self.canvas.pack(side="top", fill="both", expand=True)
            self.item = self.canvas.create_image(0, 0, anchor="nw")
            c = self.canvas
            c.bind("<Configure>", lambda e: self._later("resize", 150, self.render))
            c.bind("<ButtonPress-1>", self._press)
            c.bind("<B1-Motion>", self._drag)
            c.bind("<ButtonRelease-1>", self._release)
            c.bind("<Motion>", self._hover)
            c.bind("<Button-4>", lambda e: self._wheel(e, 0.8))
            c.bind("<Button-5>", lambda e: self._wheel(e, 1.25))
            c.bind("<MouseWheel>", lambda e: self._wheel(e, 0.8 if e.delta > 0 else 1.25))

        # coordinates: tk pixels have their origin top-left, display coordinates bottom-left
        def _axes_at(self, x, y):
            for ax in self.fig.axes:
                if ax.bbox.contains(x, self.fig.bbox.height - y):
                    return ax
            return None

        def _data(self, ax, x, y):
            return ax.transData.inverted().transform((x, self.fig.bbox.height - y))

        @staticmethod
        def _axis(ax, axis):
            return ax.xaxis if axis == "x" else ax.yaxis

        def _lim(self, ax, axis):
            return ax.get_xlim() if axis == "x" else ax.get_ylim()

        def _set(self, ax, axis, lo, hi):
            (ax.set_xlim if axis == "x" else ax.set_ylim)(lo, hi)

        # interaction
        def _press(self, e):
            ax = self._axes_at(e.x, e.y)
            if ax is None:
                return
            self.drag = {"ax": ax, "x0": e.x, "y0": e.y, "mode": self.mode.get(),
                         "xlim": ax.get_xlim(), "ylim": ax.get_ylim()}
            if self.drag["mode"] == "zoom":
                self.rect = self.canvas.create_rectangle(e.x, e.y, e.x, e.y, outline="red", dash=(3, 2))

        def _drag(self, e):
            d = self.drag
            if d is None:
                return
            if d["mode"] == "zoom":
                self.canvas.coords(self.rect, d["x0"], d["y0"], e.x, e.y)  # no re-render while dragging
                return
            ax = d["ax"]
            moves = (("x", e.x - d["x0"], ax.bbox.width), ("y", d["y0"] - e.y, ax.bbox.height))
            for axis, dpx, span in moves:
                tr = self._axis(ax, axis).get_transform()
                lo, hi = tr.transform(d["xlim"] if axis == "x" else d["ylim"])
                shift = -dpx * (hi - lo) / span  # dragging right/up moves the data right/up
                new = tr.inverted().transform([lo + shift, hi + shift])
                self._set(ax, axis, new[0], new[1])
            self._maybe_render()

        def _release(self, e):
            d, self.drag = self.drag, None
            self._cancel("render")
            if d is None:
                return
            if d["mode"] == "zoom":
                self.canvas.delete(self.rect)
                self.rect = None
                if abs(e.x - d["x0"]) >= 4 and abs(e.y - d["y0"]) >= 4:
                    ax = d["ax"]
                    xa, ya = self._data(ax, d["x0"], d["y0"])
                    xb, yb = self._data(ax, e.x, e.y)
                    self._set(ax, "x", *sorted((xa, xb)))
                    self._set(ax, "y", *sorted((ya, yb)))
            self.render()

        def _wheel(self, e, factor):
            ax = self._axes_at(e.x, e.y)
            if ax is None:
                return
            cx, cy = self._data(ax, e.x, e.y)
            new_limits = []
            for axis, c in (("x", cx), ("y", cy)):  # both from the limits before any change
                tr = self._axis(ax, axis).get_transform()
                lo, hi = tr.transform(self._lim(ax, axis))
                center = float(tr.transform([c])[0])
                new_limits.append((axis, tr.inverted().transform(
                    [center + (lo - center) * factor, center + (hi - center) * factor])))
            for axis, new in new_limits:
                self._set(ax, axis, new[0], new[1])
            self._maybe_render()

        def _hover(self, e):
            ax = self._axes_at(e.x, e.y)
            if ax is None:
                self.status.configure(text="")
                return
            x, y = self._data(ax, e.x, e.y)
            self.status.configure(text=f"x = {x:.6g}    y = {y:.6g}")

        # rendering
        def _later(self, name, ms, fn):
            self._cancel(name)
            self.jobs[name] = self.canvas.after(ms, lambda: (self.jobs.pop(name, None), fn()))

        def _cancel(self, name):
            job = self.jobs.pop(name, None)
            if job is not None:
                self.canvas.after_cancel(job)

        def _maybe_render(self):
            if time.monotonic() - self.last_render >= self.INTERVAL:
                self.render()
            else:
                self._later("render", 50, self.render)

        def render(self):
            w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
            if w < 20 or h < 20:  # not mapped yet; <Configure> renders later
                return
            self.fig.set_dpi(self.DPI)
            self.fig.set_size_inches(w / self.DPI, h / self.DPI)
            if (w, h) != self.last_size:
                self.fig.tight_layout()
                self.last_size = (w, h)
            buf = io.BytesIO()
            FigureCanvasAgg(self.fig)
            self.fig.savefig(buf, format="png", dpi=self.DPI)
            self.photo = tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))
            self.canvas.itemconfigure(self.item, image=self.photo)
            self.last_render = time.monotonic()

        def refresh(self):
            self.render()

        def new_plot(self):
            """Call after a plot was (re)drawn: its limits become the Reset target."""
            self.home = [(ax, ax.get_xlim(), ax.get_ylim()) for ax in self.fig.axes]
            self.render()

        def reset(self):
            for ax, xlim, ylim in self.home:
                ax.set_xlim(xlim)
                ax.set_ylim(ylim)
            self.render()

        def save(self):
            path = filedialog.asksaveasfilename(
                defaultextension=".png", initialfile="view.png",
                filetypes=[("PNG image", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
            if not path:
                return
            try:
                self.fig.savefig(path, dpi=150)  # the current view; figure size = canvas size
            except OSError as exc:
                self.log(f"ERROR: cannot save {path}: {exc}")
                return
            self.log(f"saved view to {path}")

    class TkView:
        """matplotlib's own Tk canvas (needs PIL.ImageTk); the zoom/pan toolbar is optional."""

        def __init__(self, parent, fig):
            self.fig = fig
            self.canvas = FigureCanvasTkAgg(fig, master=parent)
            try:
                toolbar = NavigationToolbar2Tk(self.canvas, parent, pack_toolbar=False)
                toolbar.update()
                toolbar.pack(side="bottom", fill="x")
            except Exception as exc:
                print(f"fftviz: zoom/pan toolbar unavailable ({exc}); "
                      "install python3-pil.imagetk for the zoom/pan toolbar.", file=sys.stderr)
            self.canvas.get_tk_widget().pack(side="top", fill="both", expand=True)

        def refresh(self):
            self.canvas.draw_idle()

        def new_plot(self):
            self.refresh()

    def make_view(parent, fig, log):
        return TkView(parent, fig) if interactive_ok else StaticView(parent, fig, log)

    exe = find_fftapp(args.fftapp)
    backends = list_backends(exe)

    class ComponentRow:
        def __init__(self, parent, comp, on_remove):
            self.frame = ttk.Frame(parent)
            self.type_var = tk.StringVar(value=comp.get("type", "sine"))
            ttk.Combobox(self.frame, width=8, state="readonly", values=list(COMPONENT_KEYS),
                         textvariable=self.type_var).grid(row=0, column=0, padx=(0, 4))
            self.fields = {}
            for col, key in enumerate(("amplitude", "frequency", "phase", "f0", "f1", "position"), start=1):
                box = ttk.Frame(self.frame)
                ttk.Label(box, text=key).pack(side="left")
                var = tk.StringVar(value=str(comp.get(key, FIELD_DEFAULTS[key])))
                entry = ttk.Entry(box, width=7, textvariable=var)
                entry.pack(side="left")
                self.fields[key] = (box, var)
                box.grid(row=0, column=col, padx=2)
            ttk.Button(self.frame, text="remove", width=7,
                       command=lambda: on_remove(self)).grid(row=0, column=7, padx=(6, 0))
            self.type_var.trace_add("write", lambda *_: self.relayout())
            self.relayout()

        def relayout(self):
            shown = COMPONENT_KEYS.get(self.type_var.get(), ())
            for key, (box, _) in self.fields.items():
                if key in shown:
                    box.grid()
                else:
                    box.grid_remove()

        def to_dict(self, index):
            t = self.type_var.get()
            d = {"type": t}
            for key in COMPONENT_KEYS[t]:
                text = self.fields[key][1].get().strip()
                try:
                    d[key] = int(text) if key == "position" else float(text)
                except ValueError:
                    raise ValueError(f"component {index} ({t}): {key} must be a number, got {text!r}")
            if "position" in d and d["position"] < 0:
                raise ValueError(f"component {index}: position must be >= 0")
            return d

    class Worker:
        """Runs fn in a thread; on_ok/on_err run on the Tk main thread."""

        def __init__(self, root):
            self.root = root
            self.q = queue.Queue()
            self.root.after(100, self._poll)

        def submit(self, fn, on_ok, on_err):
            def target():
                try:
                    self.q.put((True, on_ok, fn()))
                except Exception as exc:  # reported to the user, not swallowed
                    self.q.put((False, on_err, exc))
            threading.Thread(target=target, daemon=True).start()

        def _poll(self):
            try:
                while True:
                    ok, cb, value = self.q.get_nowait()
                    cb(value)
            except queue.Empty:
                pass
            self.root.after(100, self._poll)

    class App:
        def __init__(self, root):
            self.root = root
            self.worker = Worker(root)
            self.busy = 0
            self.action_buttons = []
            self.show_cache = None      # dict for the run shown in the Time/Spectrum tabs
            self.spec_cache = None      # (bins, amp, phase) for the Spectrum tab
            self.compare_data = None
            self.time_plot = None
            root.title("fftviz")
            root.geometry("1280x820")
            self._build_left()
            self._build_right()
            self.load_defaults()
            self.status = ttk.Label(root, anchor="w", relief="sunken")
            self.status.pack(side="bottom", fill="x")
            self.set_status(f"fftapp: {exe}")

        # ---- layout
        def _build_left(self):
            left = ttk.Frame(self.root, padding=8)
            left.pack(side="left", fill="y")

            sig = ttk.LabelFrame(left, text="Signal", padding=6)
            sig.pack(fill="x")
            self.log2_var = tk.IntVar(value=12)
            self.n_label = ttk.Label(sig, width=12)
            ttk.Label(sig, text="N = 2^").grid(row=0, column=0, sticky="e")
            sp = ttk.Spinbox(sig, from_=4, to=24, width=4, textvariable=self.log2_var, command=self._update_n)
            sp.grid(row=0, column=1, sticky="w")
            sp.bind("<KeyRelease>", lambda e: self._update_n())
            self.n_label.grid(row=0, column=2, sticky="w", padx=6)
            self.seed_var = tk.StringVar()
            self.fs_var = tk.StringVar()
            self.dc_var = tk.StringVar()
            self.noise_var = tk.StringVar()
            self.sigma_var = tk.StringVar()
            rows = [("seed", self.seed_var), ("sample rate [Hz]", self.fs_var), ("DC offset", self.dc_var)]
            for i, (label, var) in enumerate(rows, start=1):
                ttk.Label(sig, text=label).grid(row=i, column=0, sticky="e")
                ttk.Entry(sig, width=12, textvariable=var).grid(row=i, column=1, columnspan=2, sticky="w", pady=1)
            ttk.Label(sig, text="noise").grid(row=4, column=0, sticky="e")
            ttk.Combobox(sig, width=10, state="readonly", values=list(NOISE_TYPES),
                         textvariable=self.noise_var).grid(row=4, column=1, columnspan=2, sticky="w", pady=1)
            ttk.Label(sig, text="sigma").grid(row=5, column=0, sticky="e")
            ttk.Entry(sig, width=12, textvariable=self.sigma_var).grid(row=5, column=1, columnspan=2, sticky="w")

            comp = ttk.LabelFrame(left, text="Components", padding=6)
            comp.pack(fill="x", pady=(8, 0))
            self.rows_frame = ttk.Frame(comp)
            self.rows_frame.pack(fill="x")
            self.rows = []
            self.add_btn = ttk.Button(comp, text="+ add component", command=self.add_row)
            self.add_btn.pack(anchor="w", pady=(4, 0))

            cfgbar = ttk.Frame(left)
            cfgbar.pack(fill="x", pady=(8, 0))
            ttk.Button(cfgbar, text="Load config…", command=self.load_config).pack(side="left")
            ttk.Button(cfgbar, text="Save config…", command=self.save_config).pack(side="left", padx=4)
            ttk.Button(cfgbar, text="Defaults", command=self.load_defaults).pack(side="left")

            run = ttk.LabelFrame(left, text="fftapp", padding=6)
            run.pack(fill="x", pady=(8, 0))
            self.backend_var = tk.StringVar(value=backends[0] if backends else "")
            ttk.Label(run, text="backend").grid(row=0, column=0, sticky="e")
            ttk.Combobox(run, width=14, state="readonly", values=backends,
                         textvariable=self.backend_var).grid(row=0, column=1, sticky="w")
            # Generated input datasets and FFT results live in separate folders.
            self.data_base_var = tk.StringVar(value=str(default_root("FFT_DATA_DIR", "data")))
            self.out_base_var = tk.StringVar(value=str(default_root("FFT_RUNS_DIR", "runs")))
            self.input_var = tk.StringVar()
            self.run_label_var = tk.StringVar()
            rows = (("data dir", self.data_base_var, "Generate writes datasets here"),
                    ("input dir", self.input_var, "dataset used by Run FFT"),
                    ("runs dir", self.out_base_var, "Run FFT writes results here"),
                    ("run label", self.run_label_var, None))
            for r, (text, var, _hint) in enumerate(rows, start=1):
                ttk.Label(run, text=text).grid(row=r, column=0, sticky="e")
                ttk.Entry(run, width=24, textvariable=var).grid(row=r, column=1, sticky="w")
                if text != "run label":
                    ttk.Button(run, text="…", width=3,
                               command=lambda v=var: self._pick_dir(v)).grid(row=r, column=2, padx=2)
            gen = ttk.Button(run, text="Generate", command=self.do_generate)
            gen.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(8, 0))
            fft = ttk.Button(run, text="Run FFT", command=self.do_run)
            fft.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(4, 0))
            self.action_buttons += [gen, fft, self.add_btn]

        def _build_right(self):
            right = ttk.Frame(self.root, padding=8)
            right.pack(side="left", fill="both", expand=True)

            bar = ttk.Frame(right)
            bar.pack(fill="x")
            self.show_var = tk.StringVar()
            ttk.Label(bar, text="show run:").pack(side="left")
            ttk.Entry(bar, width=50, textvariable=self.show_var).pack(side="left", padx=4, fill="x", expand=True)
            ttk.Button(bar, text="…", width=3, command=lambda: self._pick_dir(self.show_var)).pack(side="left")
            btn = ttk.Button(bar, text="Refresh", command=self.refresh_show)
            btn.pack(side="left", padx=4)
            self.action_buttons.append(btn)

            self.nb = ttk.Notebook(right)
            self.nb.pack(fill="both", expand=True, pady=(6, 0))
            self.time_tab = ttk.Frame(self.nb)
            self.spec_tab = ttk.Frame(self.nb)
            self.cmp_tab = ttk.Frame(self.nb)
            self.nb.add(self.time_tab, text="Time domain")
            self.nb.add(self.spec_tab, text="Spectrum")
            self.nb.add(self.cmp_tab, text="Compare")

            self.time_fig = Figure(figsize=(8, 4.5), dpi=100)
            self.time_ax = self.time_fig.add_subplot(111)
            self._embed(self.time_tab, self.time_fig)

            sbar = ttk.Frame(self.spec_tab)
            sbar.pack(fill="x")
            self.db_var = tk.BooleanVar(value=False)
            ttk.Radiobutton(sbar, text="linear", value=False, variable=self.db_var,
                            command=self.redraw_spectrum).pack(side="left")
            ttk.Radiobutton(sbar, text="dB", value=True, variable=self.db_var,
                            command=self.redraw_spectrum).pack(side="left")
            self.timing_label = ttk.Label(sbar, text="")
            self.timing_label.pack(side="left", padx=12)
            self.spec_fig = Figure(figsize=(8, 4.5), dpi=100)
            self.spec_canvas_frame = ttk.Frame(self.spec_tab)
            self.spec_canvas_frame.pack(fill="both", expand=True)
            self._embed(self.spec_canvas_frame, self.spec_fig)

            self._build_compare(self.cmp_tab)

            logf = ttk.LabelFrame(right, text="log", padding=4)
            logf.pack(fill="x", pady=(6, 0))
            self.log = tk.Text(logf, height=7, state="disabled", wrap="word")
            sc = ttk.Scrollbar(logf, command=self.log.yview)
            self.log.configure(yscrollcommand=sc.set)
            self.log.pack(side="left", fill="both", expand=True)
            sc.pack(side="right", fill="y")

        def _embed(self, parent, fig):
            view = make_view(parent, fig, self.log_line)
            setattr(fig, "_view", view)
            return view

        def _build_compare(self, tab):
            top = ttk.Frame(tab, padding=4)
            top.pack(fill="x")
            self.cmp_a = tk.StringVar()
            self.cmp_b = tk.StringVar()
            for row, (label, var) in enumerate((("A (baseline)", self.cmp_a), ("B (new)", self.cmp_b))):
                ttk.Label(top, text=label).grid(row=row, column=0, sticky="e")
                ttk.Entry(top, width=50, textvariable=var).grid(row=row, column=1, sticky="ew", padx=4)
                ttk.Button(top, text="…", width=3, command=lambda v=var: self._pick_dir(v)).grid(row=row, column=2)
                ttk.Button(top, text="use shown", command=lambda v=var: v.set(self.show_var.get())).grid(
                    row=row, column=3, padx=4)
            btn = ttk.Button(top, text="Compare", command=self.do_compare)
            btn.grid(row=0, column=4, rowspan=2, padx=8, sticky="ns")
            self.action_buttons.append(btn)
            self.allow_sampled = tk.BooleanVar(value=False)
            ttk.Checkbutton(top, text="allow sampled (approximate)", variable=self.allow_sampled).grid(
                row=2, column=1, sticky="w", padx=4, pady=(4, 0))
            top.columnconfigure(1, weight=1)
            self.cmp_note = ttk.Label(tab, text="", foreground="red", font=("TkDefaultFont", 10, "bold"),
                                      wraplength=900, justify="left")
            self.cmp_note.pack(fill="x", padx=6, pady=(4, 0))
            self.cmp_text = ttk.Label(tab, text="", justify="left", anchor="w", font=("TkFixedFont",))
            self.cmp_text.pack(fill="x", padx=6)
            self.cmp_fig = Figure(figsize=(8, 4.5), dpi=100)
            self.cmp_frame = ttk.Frame(tab)
            self.cmp_frame.pack(fill="both", expand=True)
            self._embed(self.cmp_frame, self.cmp_fig)

        # ---- helpers
        def set_status(self, text):
            self.status.configure(text=text)

        def log_line(self, text):
            stamp = dt.datetime.now().strftime("%H:%M:%S")
            self.log.configure(state="normal")
            self.log.insert("end", f"[{stamp}] {text}\n")
            self.log.see("end")
            self.log.configure(state="disabled")

        def _set_busy(self, on):
            self.busy += 1 if on else -1
            state = "disabled" if self.busy > 0 else "normal"
            for b in self.action_buttons:
                b.configure(state=state)
            self.set_status("working…" if self.busy > 0 else "ready")

        def _pick_dir(self, var):
            import getpass
            base = Path(f"/work/scratch/kurse/kurs00107/{getpass.getuser()}")
            d = filedialog.askdirectory(initialdir=str(base if base.is_dir() else Path.cwd()))
            if d:
                var.set(d)


        def _update_n(self):
            try:
                self.n_label.configure(text=f"= {2 ** int(self.log2_var.get())}")
            except (tk.TclError, ValueError):
                self.n_label.configure(text="")

        def _error(self, exc):
            self.log_line(f"ERROR: {exc}")
            messagebox.showerror("fftviz", str(exc))

        def _fail(self, exc):
            """Error from a worker job (the job was counted as busy)."""
            self._set_busy(False)
            self._error(exc)

        def _start(self, fn, on_ok, label):
            self._set_busy(True)
            self.log_line(label)

            def done(value):
                self._set_busy(False)
                on_ok(value)

            self.worker.submit(fn, done, self._fail)

        # ---- parameter panel
        def add_row(self, comp=None):
            comp = comp or {"type": "sine", "amplitude": 1.0, "frequency": 50.0, "phase": 0.0}
            row = ComponentRow(self.rows_frame, comp, self.remove_row)
            row.frame.pack(fill="x", pady=1)
            self.rows.append(row)

        def remove_row(self, row):
            row.frame.destroy()
            self.rows.remove(row)

        def apply_config(self, cfg):
            self.log2_var.set(int(cfg["n"]).bit_length() - 1)
            self._update_n()
            self.seed_var.set(str(cfg["seed"]))
            self.fs_var.set(str(cfg["sample_rate"]))
            self.dc_var.set(str(cfg["dc_offset"]))
            noise = cfg.get("noise", {})
            self.noise_var.set(noise.get("type", "gaussian"))
            self.sigma_var.set(str(noise.get("sigma", 0.0)))
            for row in list(self.rows):
                self.remove_row(row)
            for c in cfg["components"]:
                self.add_row(c)

        def collect_config(self):
            try:
                n = 2 ** int(self.log2_var.get())
                seed = int(self.seed_var.get())
                fs = float(self.fs_var.get())
                dc = float(self.dc_var.get())
                sigma = float(self.sigma_var.get())
            except (ValueError, tk.TclError) as exc:
                raise ValueError(f"invalid number in the parameter panel: {exc}")
            if fs <= 0:
                raise ValueError("sample rate must be positive")
            if sigma < 0:
                raise ValueError("sigma must not be negative")
            noise_type = self.noise_var.get()
            if noise_type not in NOISE_TYPES:
                raise ValueError("choose a noise type")
            comps = [row.to_dict(i) for i, row in enumerate(self.rows, 1)]
            return {"n": n, "seed": seed, "sample_rate": fs, "dc_offset": dc, "components": comps,
                    "noise": {"type": noise_type, "sigma": sigma}}

        def load_defaults(self):
            self.apply_config(copy.deepcopy(DEFAULT_CONFIG))

        def load_config(self):
            path = filedialog.askopenfilename(filetypes=[("JSON", "*.json"), ("all", "*")])
            if not path:
                return
            try:
                cfg = config_from_file(path)
                self.apply_config(cfg)
                self.log_line(f"loaded {path}")
            except (OSError, ValueError, KeyError) as exc:
                self._error(f"cannot load {path}: {exc}")

        def save_config(self):
            path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON", "*.json")])
            if not path:
                return
            try:
                cfg = self.collect_config()
                Path(path).write_text(json.dumps(cfg, indent=2) + "\n")
                self.log_line(f"saved {path}")
            except (OSError, ValueError) as exc:
                self._error(f"cannot save {path}: {exc}")

        # ---- actions
        def do_generate(self):
            try:
                cfg = self.collect_config()
                base = Path(self.data_base_var.get()).expanduser()
                base.mkdir(parents=True, exist_ok=True)
                out = unique_dir(base, "gui")
            except (OSError, ValueError) as exc:
                return self._error(str(exc))
            fd, tmp_name = tempfile.mkstemp(prefix="fftviz_", suffix=".json")
            with os.fdopen(fd, "w") as fh:
                json.dump(cfg, fh)

            def fn():
                try:
                    call_fftapp(exe, ["generate", "--config", tmp_name, "--out", str(out)])
                finally:
                    os.unlink(tmp_name)
                return out

            def ok(path):
                self.input_var.set(str(path))
                self.show_var.set(str(path))
                self.log_line(f"generated {path}")
                self.refresh_show()

            self._start(fn, ok, f"generate N={cfg['n']} seed={cfg['seed']} -> {out}")

        def do_run(self):
            inp = self.input_var.get().strip()
            backend = self.backend_var.get()
            label = self.run_label_var.get().strip()
            if not inp:
                return self._error("set the input dir (or Generate first)")
            if not backend:
                return self._error("no backend available")
            try:
                base = Path(self.out_base_var.get()).expanduser()
                base.mkdir(parents=True, exist_ok=True)
                out = next_free_dir(base / label_to_dirname(label)) if label else unique_dir(base, f"run_{backend}")
            except OSError as exc:
                return self._error(str(exc))

            def fn():
                args = ["run", "--backend", backend, "--input", inp, "--out", str(out)]
                if label:
                    args += ["--label", label]
                call_fftapp(exe, args)
                return out

            def ok(path):
                self.show_var.set(str(path))
                self.log_line(f"run finished: {path}")
                self.refresh_show()

            self._start(fn, ok, f"run backend={backend} label={label or '-'} input={inp} -> {out}")

        def refresh_show(self):
            path = self.show_var.get().strip()
            if not path:
                return self._error("set a run dir to show")

            def fn():
                run = RunDir(path)
                noisy, clean, note = load_time(run, exe)
                return {"run": run, "noisy": noisy, "clean": clean, "note": note,
                        "spec": run.output_spectrum()}

            def ok(data):
                self.show_cache = data
                run = data["run"]
                self.log_line(f"showing {path} ({data['note']})")
                if self.time_plot is not None:
                    self.time_plot.close()
                self.time_plot = draw_time(self.time_ax, run.fs, data["noisy"], data["clean"], interactive=True)
                self.time_fig._view.new_plot()
                self.redraw_spectrum()

            self._start(fn, ok, f"load {path}")

        def redraw_spectrum(self):
            fig = self.spec_fig
            fig.clear()
            d = self.show_cache
            if d is None:
                self.spec_fig._view.refresh()
                return
            run = d["run"]
            ax_a, ax_p = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.3, 1]})
            if d["spec"] is None:
                ax_a.text(0.5, 0.5, "no output.bin in this run (generate-only or --no-output)",
                          ha="center", va="center", transform=ax_a.transAxes)
                ax_p.set_axis_off()
            else:
                bins, X, _ = d["spec"]
                amp, ph = amplitudes(bins, X, run.n)
                draw_spectrum(ax_a, ax_p, run.fs, run.n, bins, amp, ph, self.db_var.get(),
                              run.configured_frequencies())
            fig.tight_layout()
            self.timing_label.configure(text=timing_text(run.meta))
            fig._view.new_plot()

        def do_compare(self):
            a, b = self.cmp_a.get().strip(), self.cmp_b.get().strip()
            if not a or not b:
                return self._error("set both run dirs A and B")

            allow_sampled = self.allow_sampled.get()  # read on the Tk thread, not in the worker

            def fn():
                args = ["compare", a, b, "--report", "json"]
                if allow_sampled:
                    args.append("--allow-sampled")
                proc = run_fftapp(exe, args)
                # 0 equal, 1 different: both print a report. 2 prints one only if incomparable.
                try:
                    report = json.loads(proc.stdout)
                except json.JSONDecodeError:
                    raise FFTAppError(args, proc.returncode, proc.stdout, proc.stderr)
                specs = []
                for d in (a, b):
                    run = RunDir(d)
                    specs.append((run, run.output_spectrum()))
                return {"report": report, "a": specs[0], "b": specs[1]}

            self._start(fn, self._show_compare, f"compare {a} vs {b}")

        def _show_compare(self, data):
            rep = data["report"]
            m = rep.get("metrics", {})
            tol = rep.get("tolerance", {})
            names = []
            for side, key in (("A", "a"), ("B", "b")):
                info = rep.get(key) or {}
                path = (self.cmp_a if key == "a" else self.cmp_b).get().strip()
                name = info.get("label") or Path(path).name
                med = info.get("median_ms")
                names.append(f"{side}: {name}   backend={info.get('backend') or '-'}"
                             + (f"   median {med:.4g} ms" if med else ""))
            lines = names + [f"status: {rep.get('status')}   reason: {rep.get('reason')}",
                     f"max |a-b| = {m.get('max_abs_error')} at bin {m.get('max_abs_error_bin')}   "
                     f"rel L2 = {m.get('rel_l2_error')}   max err / max|b| = {m.get('max_error_rel_to_max')}   "
                     f"bitwise mismatches = {m.get('bitwise_mismatches')}",
                     f"tolerance: mode={tol.get('mode')} rtol={tol.get('rtol')} atol={tol.get('atol')}"]
            approx = bool(tol.get("approximate")) or "APPROXIMATE" in str(rep.get("reason", ""))
            if approx:
                note = ("APPROXIMATE: sampled outputs (--output-sample). Only the stored bins were compared; "
                        "this is not a verdict on the full spectrum.")
            elif rep.get("status") == "incomparable":
                note = f"INCOMPARABLE: {rep.get('reason')}"
            else:
                note = ""
            self.cmp_note.configure(text=note)
            s = rep.get("speedup_b_over_a")
            if s:
                lines.append(f"speedup: B is {s:.3f}x as fast as A (median A / median B)")
            else:
                lines.append("speedup: timing missing in one of the runs")
            self.cmp_text.configure(text="\n".join(lines))
            self.log_line(f"compare: {rep.get('status')}")
            self.draw_compare(data)

        def draw_compare(self, data):
            fig = self.cmp_fig
            fig.clear()
            ax_o, ax_d = fig.subplots(2, 1, gridspec_kw={"height_ratios": [1.2, 1]})
            (run_a, spec_a), (run_b, spec_b) = data["a"], data["b"]
            if spec_a is None or spec_b is None:
                ax_o.text(0.5, 0.5, "both runs need an output.bin to compare spectra",
                          ha="center", va="center", transform=ax_o.transAxes)
                fig.tight_layout()
                fig._view.new_plot()
                return
            n = run_a.n
            fs = run_a.fs
            amp_a, _ = amplitudes(spec_a[0], spec_a[1], n)
            amp_b, _ = amplitudes(spec_b[0], spec_b[1], run_b.n)
            name_a = run_name(run_a.meta, "A")
            name_b = run_name(run_b.meta, "B")
            ax_o.plot(spec_a[0] * fs / n, amp_a, lw=0.8, color="C0", label=f"A: {name_a}")
            ax_o.plot(spec_b[0] * fs / run_b.n, amp_b, lw=0.8, color="C1", ls="--", label=f"B: {name_b}")
            ax_o.set_title("Spectra overlay (amplitude)")
            ax_o.set_ylabel("amplitude")
            ax_o.legend(fontsize="small")
            ax_o.grid(alpha=0.3)
            # |a-b| on the bins both runs contain
            sa, sb = spec_a[2], spec_b[2]
            step = np.lcm(sa, sb)
            if run_a.n != run_b.n:
                ax_d.text(0.5, 0.5, "different N: |a-b| per bin not defined", ha="center",
                          va="center", transform=ax_d.transAxes)
            else:
                common = np.arange(0, n // 2 + 1, step)
                ia, ib = common // sa, common // sb
                ok = (ia < len(spec_a[1])) & (ib < len(spec_b[1]))
                common, ia, ib = common[ok], ia[ok], ib[ok]
                diff = np.abs(spec_a[1][ia] - spec_b[1][ib])
                ax_d.semilogy(common * fs / n, np.maximum(diff, 1e-300), lw=0.8, color="C3")
                ax_d.set_title(f"|A - B| per bin ({len(common)} common bins)")
                ax_d.set_ylabel("|A - B|")
                ax_d.set_xlabel("frequency [Hz]")
                ax_d.grid(alpha=0.3)
            fig.tight_layout()
            fig._view.new_plot()

    root = tk.Tk()
    App(root)
    root.mainloop()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="PP_FFT viewer: GUI, or --run/--save for a headless PNG")
    p.add_argument("--run", metavar="DIR", help="run directory to plot (headless with --save)")
    p.add_argument("--save", metavar="PNG", help="write the run plot to this file and exit")
    p.add_argument("--db", action="store_true", help="headless: spectrum in dB")
    p.add_argument("--fftapp", metavar="PATH", help="fftapp binary (default: build/fftapp, then PATH)")
    args = p.parse_args(argv)
    try:
        if args.run or args.save:
            if not (args.run and args.save):
                p.error("--run and --save go together")
            return headless(args)
        return gui(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"fftviz: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
