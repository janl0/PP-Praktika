#!/usr/bin/env python3
"""perfplot: browse and compare the runtimes stored in the run directories (runs/).

x axis: threads, y axis: time. One curve per backend, for one input configuration (N, seed).

  perfplot.py                                  Tk window (N/seed dropdowns, backend checkboxes, statistic)
  perfplot.py --list                           what is in runs/ (configurations x backends x threads)
  perfplot.py --n 2^20 --backends radix2_omp recursive_omp --save plot.png    PNG, no window
  perfplot.py --n 2^20 --seed 42 --text        plot in the terminal

Threads come from "threads" in meta.json (new runs). For older runs the fallback is
OMP_NUM_THREADS, then the logical CPU count for *_omp backends, otherwise 1.
Runs with the same backend, N, seed and threads are pooled: the curve shows the chosen statistic
over all their repetitions, and the band shows min..max.
"""
import argparse
import re
import statistics
import os
import sys
from collections import defaultdict
from pathlib import Path

import json

REPO = Path(__file__).resolve().parent.parent

def default_root(env_var, name):
    """Same default as fftapp: $FFT_RUNS_DIR/$FFT_DATA_DIR, else /work/scratch/kurse/kurs00107/<user>/<name>."""
    import getpass
    return Path(os.environ.get(env_var) or f"/work/scratch/kurse/kurs00107/{getpass.getuser()}/{name}")
STATS = ("median", "min", "mean", "max")
MARKERS = "osD^vP*Xh<>"  # matplotlib markers
TEXT_MARKERS = "o+x*#@%&"  # terminal markers, one per backend (also tells curves apart without color)


def parse_n(s):
    """'1048576' or '2^20' -> int."""
    base, sep, exp = s.partition("^")
    return int(base) ** int(exp) if sep else int(s)


def fmt_n(n):
    return f"2^{n.bit_length() - 1}" if n > 0 and n & (n - 1) == 0 else str(n)


def threads_of(meta):
    if isinstance(meta.get("threads"), int):
        return meta["threads"]
    sysinfo = meta.get("system", {})
    env = sysinfo.get("openmp", {}).get("OMP_NUM_THREADS")
    if env:
        try:
            return int(str(env).split(",")[0])
        except ValueError:
            pass
    if meta["backend"].endswith("_omp"):
        return int(sysinfo.get("logical_cpus", 1))
    return 1


def load_runs(root):
    """{(n, seed): {backend: {threads: [times_ms...]}}}; unreadable run dirs are skipped."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    skipped = 0
    for f in sorted(Path(root).glob("*/meta.json")):
        try:
            m = json.loads(f.read_text())
            times = m["timing"]["times_ms"]
            key = (int(m["signal"]["n"]), int(m["signal"].get("seed", 0)))
            data[key][m["backend"]][threads_of(m)].extend(times)
        except (OSError, ValueError, KeyError, TypeError):
            skipped += 1
    if skipped:
        print(f"warning: skipped {skipped} unreadable run(s) in {root}", file=sys.stderr)
    return data


def stat_of(times, name):
    return {"median": statistics.median, "min": min, "mean": statistics.fmean, "max": max}[name](times)


def series(by_threads, stat):
    """Sorted [(threads, value, min, max)] for one backend."""
    return [(t, stat_of(v, stat), min(v), max(v)) for t, v in sorted(by_threads.items())]


# ---------------------------------------------------------------- listing / text plot

def print_list(data):
    for (n, seed) in sorted(data):
        print(f"N={fmt_n(n)} ({n})  seed={seed}")
        for b in sorted(data[(n, seed)]):
            th = data[(n, seed)][b]
            print(f"    {b:<22} threads: " + ", ".join(f"{t} (x{len(v)})" for t, v in sorted(th.items())))


def text_plot(title, curves, stat, width=72, height=20):
    """Braille plot with plotille 
    plus a table of the values. curves: {backend: [(threads, value_ms, lo, hi)]}."""
    try:
        import plotille
    except ImportError:
        sys.exit("error: --text needs the 'plotille' package (pip install plotille)")
    tvals = sorted({t for c in curves.values() for t, _, _, _ in c})
    if not tvals:
        return "no data"
    fig = plotille.Figure()
    fig.width, fig.height = width, height
    fig.color_mode = "names"
    fig.x_label = "threads"
    fig.y_label = f"{stat} [ms]"
    # tick labels are shown as integers
    fig.x_ticks_fkt = lambda a, b: f"{a:.0f}"
    fig.y_ticks_fkt = lambda a, b: f"{a:.0f}"
    allx = list(tvals)
    ally = [v for c in curves.values() for _, v, _, _ in c]
    pad = lambda lo, hi: (lo - 0.5, hi + 0.5) if hi == lo else (lo - 0.03 * (hi - lo), hi + 0.03 * (hi - lo))
    fig.set_x_limits(*pad(min(allx), max(allx)))
    fig.set_y_limits(0.0, max(ally) * 1.05)
    colors = ["cyan", "yellow", "green", "magenta", "red", "blue", "white"]
    for i, b in enumerate(sorted(curves)):
        xs = [t for t, _, _, _ in curves[b]]
        ys = [v for _, v, _, _ in curves[b]]
        color = colors[i % len(colors)]
        fig.plot(xs, ys, label=b, lc=color, marker=TEXT_MARKERS[i % len(TEXT_MARKERS)])
    out = [title, fig.show(legend=True), ""]
    out.append(f"{'backend':<22}" + "".join(f"{t:>12}" for t in tvals) + "   [ms]")
    for b in sorted(curves):
        d = {t: v for t, v, _, _ in curves[b]}
        out.append(f"{b:<22}" + "".join(f"{d[t]:>12.4g}" if t in d else f"{'-':>12}" for t in tvals))
    return "\n".join(out)


# ---------------------------------------------------------------- matplotlib plot

def draw(ax, cfg, selected, data, stat, errband):
    from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator
    ax.clear()
    n, seed = cfg
    curves = {b: series(data[cfg][b], stat) for b in selected if b in data[cfg]}
    scale, u = 1.0, "ms"  # integer tick labels, so the unit stays fixed
    for i, (b, c) in enumerate(sorted(curves.items())):
        t = [p[0] for p in c]
        v = [p[1] * scale for p in c]
        line, = ax.plot(t, v, marker=MARKERS[i % len(MARKERS)], label=b)
        if errband and any(p[2] != p[3] for p in c):
            ax.fill_between(t, [p[2] * scale for p in c], [p[3] * scale for p in c],
                            color=line.get_color(), alpha=0.15, linewidth=0)
    ax.set_xlabel("threads")
    ax.set_ylabel(f"{stat} time [{u}]")
    ax.set_title(f"N = {fmt_n(n)}, seed = {seed}")
    ths = sorted({p[0] for c in curves.values() for p in c})
    if ths and len(ths) <= 24:
        ax.set_xticks(ths)
        ax.set_xticklabels([str(t) for t in ths])
        ax.xaxis.set_minor_locator(NullLocator())
    int_fmt = FuncFormatter(lambda v, _: f"{v:.0f}")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_formatter(int_fmt)
    if not (ths and len(ths) <= 24):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.xaxis.set_major_formatter(int_fmt)
    ax.grid(True, alpha=0.3)
    if curves:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no data for this selection", ha="center", va="center", transform=ax.transAxes)


class StaticView:
    """Interactive figure without PIL.ImageTk: the figure is rendered to PNG at the canvas size and
    shown on a tk.Canvas, so pixels map 1:1 to figure coordinates. Left drag pans or zooms a box
    (mode buttons), the mouse wheel zooms around the cursor, Reset returns to the full view.
    Same approach as fftviz."""

    DPI = 100

    def __init__(self, parent, fig):
        import tkinter as tk
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        self.tk, self.fig = tk, fig
        FigureCanvasAgg(fig)
        self.home = []
        self.drag = self.rect = self.photo = self.job = None
        self.last_size = None
        bar = tk.Frame(parent)
        bar.pack(side="top", fill="x")
        self.mode = tk.StringVar(value="pan")
        for text in ("Pan", "Zoom"):
            tk.Radiobutton(bar, text=text, value=text.lower(), variable=self.mode,
                           indicatoron=False, width=6).pack(side="left", padx=(0, 2))
        tk.Button(bar, text="Reset view", command=self.reset).pack(side="left", padx=2)
        self.hint = tk.Label(bar, anchor="w", text="wheel: zoom")
        self.hint.pack(side="left", fill="x", expand=True, padx=8)
        self.canvas = c = tk.Canvas(parent, bg="white", highlightthickness=0, width=700, height=450)
        c.pack(side="top", fill="both", expand=True)
        self.item = c.create_image(0, 0, anchor="nw")
        c.bind("<Configure>", lambda e: self._later(150))
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._drag)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Motion>", self._hover)
        c.bind("<Button-4>", lambda e: self._wheel(e, 0.8))
        c.bind("<Button-5>", lambda e: self._wheel(e, 1.25))
        c.bind("<MouseWheel>", lambda e: self._wheel(e, 0.8 if e.delta > 0 else 1.25))

    def _axes_at(self, x, y):
        for ax in self.fig.axes:
            if ax.bbox.contains(x, self.fig.bbox.height - y):
                return ax
        return None

    def _data(self, ax, x, y):
        return ax.transData.inverted().transform((x, self.fig.bbox.height - y))

    @staticmethod
    def _set_view(ax, axis, tr, lo, hi):
        new = tr.inverted().transform([lo, hi])  # lo/hi are in transformed space
        (ax.set_xlim if axis == "x" else ax.set_ylim)(*new)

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
            self.canvas.coords(self.rect, d["x0"], d["y0"], e.x, e.y)
            return
        ax = d["ax"]
        for axis, dpx, span in (("x", e.x - d["x0"], ax.bbox.width), ("y", d["y0"] - e.y, ax.bbox.height)):
            tr = (ax.xaxis if axis == "x" else ax.yaxis).get_transform()
            lo, hi = tr.transform(d["xlim"] if axis == "x" else d["ylim"])
            shift = -dpx * (hi - lo) / span
            self._set_view(ax, axis, tr, lo + shift, hi + shift)
        self._later(30)

    def _release(self, e):
        d, self.drag = self.drag, None
        if d is None:
            return
        if d["mode"] == "zoom":
            self.canvas.delete(self.rect)
            self.rect = None
            if abs(e.x - d["x0"]) >= 4 and abs(e.y - d["y0"]) >= 4:
                ax = d["ax"]
                xa, ya = self._data(ax, d["x0"], d["y0"])
                xb, yb = self._data(ax, e.x, e.y)
                ax.set_xlim(*sorted((xa, xb)))
                ax.set_ylim(*sorted((ya, yb)))
        self.render()

    def _wheel(self, e, factor):
        ax = self._axes_at(e.x, e.y)
        if ax is None:
            return
        cx, cy = self._data(ax, e.x, e.y)
        todo = []
        for axis, c in (("x", cx), ("y", cy)):
            a = ax.xaxis if axis == "x" else ax.yaxis
            tr = a.get_transform()
            lo, hi = tr.transform(ax.get_xlim() if axis == "x" else ax.get_ylim())
            mid = float(tr.transform([c])[0])
            todo.append((axis, tr, mid + (lo - mid) * factor, mid + (hi - mid) * factor))
        for axis, tr, lo, hi in todo:
            self._set_view(ax, axis, tr, lo, hi)
        self._later(30)

    def _hover(self, e):
        ax = self._axes_at(e.x, e.y)
        if ax is None:
            self.hint.configure(text="wheel: zoom")
        else:
            x, y = self._data(ax, e.x, e.y)
            self.hint.configure(text=f"threads = {x:.4g}    y = {y:.5g}")

    def _later(self, ms):
        if self.job is None:
            self.job = self.canvas.after(ms, self.render)

    def render(self):
        import base64
        import io
        if self.job is not None:
            self.canvas.after_cancel(self.job)
            self.job = None
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 20 or h < 20:
            return
        self.fig.set_dpi(self.DPI)
        self.fig.set_size_inches(w / self.DPI, h / self.DPI)
        if (w, h) != self.last_size:
            self.fig.tight_layout()
            self.last_size = (w, h)
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=self.DPI)
        self.photo = self.tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))
        self.canvas.itemconfigure(self.item, image=self.photo)

    def new_plot(self):
        """Call after the axes were redrawn: their limits become the Reset target."""
        self.home = [(ax, ax.get_xlim(), ax.get_ylim()) for ax in self.fig.axes]
        self.render()

    def reset(self):
        for ax, xlim, ylim in self.home:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        self.render()


def interactive(data, root, args):
    """Tk window: selectors on the left, matplotlib canvas on the right."""
    import tkinter as tk
    from tkinter import filedialog, ttk
    from matplotlib.figure import Figure

    win = tk.Tk()
    win.title(f"perfplot - {root}")
    win.geometry("1150x680")
    ttk.Style().theme_use("clam" if "clam" in ttk.Style().theme_names() else ttk.Style().theme_use())

    ns = sorted({n for n, _ in data})
    ns_labels = [f"{fmt_n(n)}  ({n})" for n in ns]

    def seeds_for(n):
        return sorted(s for m, s in data if m == n)

    n0 = args.n if args.n in ns else ns[0]
    seeds0 = seeds_for(n0)
    seed0 = args.seed if args.seed in seeds0 else seeds0[0]

    v_n = tk.StringVar(value=ns_labels[ns.index(n0)])
    v_seed = tk.StringVar(value=str(seed0))
    v_stat = tk.StringVar(value=args.stat)
    v_band = tk.BooleanVar(value=not args.no_band)
    backend_vars = {}

    side = ttk.Frame(win, padding=10)
    side.pack(side=tk.LEFT, fill=tk.Y)
    main = ttk.Frame(win)
    main.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

    box = ttk.LabelFrame(side, text="Input configuration", padding=8)
    box.pack(fill=tk.X)
    ttk.Label(box, text="N").grid(row=0, column=0, sticky="w")
    cb_n = ttk.Combobox(box, textvariable=v_n, values=ns_labels, state="readonly", width=18)
    cb_n.grid(row=0, column=1, sticky="ew", pady=2, padx=(6, 0))
    ttk.Label(box, text="Seed").grid(row=1, column=0, sticky="w")
    cb_seed = ttk.Combobox(box, textvariable=v_seed, values=[str(x) for x in seeds0], state="readonly", width=18)
    cb_seed.grid(row=1, column=1, sticky="ew", pady=2, padx=(6, 0))
    box.columnconfigure(1, weight=1)

    bk = ttk.LabelFrame(side, text="Backends", padding=8)
    bk.pack(fill=tk.X, pady=8)
    bk_inner = ttk.Frame(bk)
    bk_inner.pack(fill=tk.X)
    row = ttk.Frame(bk)
    row.pack(fill=tk.X, pady=(6, 0))

    st = ttk.LabelFrame(side, text="Statistic", padding=8)
    st.pack(fill=tk.X)
    for name in STATS:
        ttk.Radiobutton(st, text=name, value=name, variable=v_stat, command=lambda: refresh()).pack(anchor="w")

    op = ttk.LabelFrame(side, text="Display", padding=8)
    op.pack(fill=tk.X, pady=8)
    ttk.Checkbutton(op, text="Min-max band", variable=v_band, command=lambda: refresh()).pack(anchor="w")

    fig = Figure(figsize=(8, 5.5), tight_layout=True)
    ax = fig.add_subplot(111)
    try:  # matplotlib's own Tk canvas + toolbar (pan, zoom, home, save); needs PIL.ImageTk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        canvas = FigureCanvasTkAgg(fig, master=main)
        toolbar = NavigationToolbar2Tk(canvas, main, pack_toolbar=False)
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        class View:
            @staticmethod
            def new_plot():
                toolbar.update()  # forget the zoom history: the new plot is the home view
                canvas.draw_idle()
        view = View
    except ImportError:  # no PIL.ImageTk: own pan/zoom implementation
        view = StaticView(main, fig)

    status = tk.StringVar()
    ttk.Label(side, textvariable=status, wraplength=230, foreground="#555").pack(side=tk.BOTTOM, anchor="w")

    def cfg():
        return ns[ns_labels.index(v_n.get())], int(v_seed.get())

    def selected():
        return [b for b, v in backend_vars.items() if v.get()]

    def rebuild_backends():
        """Backends of the current configuration; keep the earlier choice where possible."""
        have = sorted(data[cfg()])
        old = {b for b, v in backend_vars.items() if v.get()}
        first = not backend_vars
        for w in bk_inner.winfo_children():
            w.destroy()
        backend_vars.clear()
        chosen = (set(args.backends) if args.backends else set(have)) if first else (old & set(have)) or set(have)
        for b in have:
            v = tk.BooleanVar(value=b in chosen)
            backend_vars[b] = v
            ttk.Checkbutton(bk_inner, text=b, variable=v, command=refresh).pack(anchor="w")

    def set_all(on):
        for v in backend_vars.values():
            v.set(on)
        refresh()

    ttk.Button(row, text="All", width=6, command=lambda: set_all(True)).pack(side=tk.LEFT)
    ttk.Button(row, text="None", width=6, command=lambda: set_all(False)).pack(side=tk.LEFT, padx=4)

    def refresh():
        c = cfg()
        draw(ax, c, selected(), data, v_stat.get(), v_band.get())
        view.new_plot()
        runs = sum(len(t) for b in data[c].values() for t in b.values())
        status.set(f"{len(data[c])} backends, {runs} measurements")

    def on_n(_=None):
        seeds = seeds_for(ns[ns_labels.index(v_n.get())])
        cb_seed.configure(values=[str(x) for x in seeds])
        if v_seed.get() not in [str(x) for x in seeds]:
            v_seed.set(str(seeds[0]))
        on_seed()

    def on_seed(_=None):
        rebuild_backends()
        refresh()

    def reload():
        cur = cfg()[0]
        data.clear()
        data.update(load_runs(root))
        if not data:
            status.set("no runs found")
            return
        ns[:] = sorted({n for n, _ in data})
        ns_labels[:] = [f"{fmt_n(n)}  ({n})" for n in ns]
        cb_n.configure(values=ns_labels)
        v_n.set(ns_labels[ns.index(cur)] if cur in ns else ns_labels[0])
        on_n()

    def save():
        f = filedialog.asksaveasfilename(defaultextension=".png", initialfile="perfplot.png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if f:
            fig.savefig(f, dpi=args.dpi)
            status.set(f"saved {f}")

    cb_n.bind("<<ComboboxSelected>>", on_n)
    cb_seed.bind("<<ComboboxSelected>>", on_seed)
    act = ttk.Frame(side)
    act.pack(fill=tk.X, pady=4)
    ttk.Button(act, text="Reload runs", command=reload).pack(side=tk.LEFT)
    ttk.Button(act, text="Save plot...", command=save).pack(side=tk.LEFT, padx=4)

    rebuild_backends()
    refresh()
    win.mainloop()


def save_png(path, cfg, backends, data, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    draw(ax, cfg, backends, data, args.stat, not args.no_band)
    fig.tight_layout()
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=default_root("FFT_RUNS_DIR", "runs"), help="directory with the run directories (default: /work/scratch/kurse/kurs00107/$USER/runs)")
    ap.add_argument("--n", type=parse_n, help="input size N (e.g. 1048576 or 2^20)")
    ap.add_argument("--seed", type=int, help="input seed (needed only if several seeds exist for N)")
    ap.add_argument("--backends", nargs="+", metavar="B", help="backends to compare (default: all with data)")
    ap.add_argument("--stat", choices=STATS, default="median", help="statistic over the repetitions (default: median)")
    ap.add_argument("--no-band", action="store_true", help="do not draw the min..max band")
    ap.add_argument("--list", action="store_true", help="list the available configurations and exit")
    ap.add_argument("--save", type=Path, metavar="FILE", help="write the plot to FILE (png/pdf/svg), no window")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--text", action="store_true", help="plot in the terminal")
    args = ap.parse_args()

    if not args.runs.is_dir():
        sys.exit(f"error: {args.runs} is not a directory")
    data = load_runs(args.runs)
    if not data:
        sys.exit(f"error: no runs with timing data in {args.runs}")
    if args.list:
        print_list(data)
        return

    batch = args.save or args.text
    if not batch:
        interactive(data, args.runs, args)
        return

    # non-interactive: resolve the configuration
    if args.n is None:
        ap.error("--n is required with --save/--text (see --list)")
    cands = [c for c in data if c[0] == args.n and (args.seed is None or c[1] == args.seed)]
    if not cands:
        sys.exit(f"error: no runs for N={fmt_n(args.n)}" + (f", seed={args.seed}" if args.seed is not None else "")
                 + " (see --list)")
    if len(cands) > 1:
        sys.exit("error: several seeds for this N, choose one with --seed: " + ", ".join(str(c[1]) for c in sorted(cands)))
    cfg = cands[0]
    have = sorted(data[cfg])
    sel = args.backends or have
    missing = [b for b in sel if b not in data[cfg]]
    if missing:
        sys.exit(f"error: no data for {', '.join(missing)} at N={fmt_n(cfg[0])}, seed={cfg[1]}; available: {', '.join(have)}")
    if args.save:
        save_png(args.save, cfg, sel, data, args)
        print(f"wrote {args.save}")
    if args.text:
        curves = {b: series(data[cfg][b], args.stat) for b in sel}
        print(text_plot(f"N = {fmt_n(cfg[0])}, seed = {cfg[1]}", curves, args.stat))


if __name__ == "__main__":
    main()
