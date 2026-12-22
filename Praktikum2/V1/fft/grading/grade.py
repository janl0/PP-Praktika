#!/usr/bin/env python3
"""Grading tests for the FFT backends.

Two parts (both driven by a JSON config, default: grading/grade_config.json):

 1. correctness: every registered backend (OpenMP ones at several thread counts) is run on
    the same input as the reference backend (dft) and compared with 'fftapp compare'.
 2. speedup: for every rule (backend x threads x log2n) the OpenMP backend is timed against its
    serial baseline (1 thread) and has to reach the rule's min_speedup. The results of both
    runs also have to agree, a fast wrong answer does not count.

Config (all keys optional, see grade_config.json):
  fftapp, seed, env                  binary, input seed, extra environment (e.g. OMP_PROC_BIND)
  correctness.reference              reference backend (default "dft")
  correctness.log2n / threads        sizes and (for *_omp backends) thread counts
  correctness.rtol                   tolerance for 'fftapp compare' (null = its default)
  correctness.backends               "*" or a list of backends to check
  speedup.repeat / warmup / stat     timed repetitions, warm-up runs, "median_ms" | "min_ms" | "mean_ms"
  speedup.retries                    a cell below its threshold is measured again up to this many
                                     times; the best speedup counts (noisy machines)
  speedup.points                     list of {"threads", "log2n"}: the points at which speed is measured
                                     (too small inputs or thread counts give meaningless speedups)
  speedup.rules                      list of {"backend", "threads", "log2n", "min_speedup", "baseline"}.
                                     A rule with both threads and log2n measures exactly their
                                     combinations; otherwise it uses speedup.points (restricted to
                                     its threads or log2n list, if given):
        backend    name, list of names, or "*" (every registered *_omp backend)
        threads    list of thread counts           log2n   list of sizes (N = 2^log2n)
        min_speedup  required t_serial / t_omp (0 or null: only reported)
        baseline   serial backend to compare with (default: the name without "_omp")
      A later rule overrides an earlier one for the same (backend, threads, log2n).

Usage:  grading/grade.py [--config FILE] [--only correctness|speedup] [--backends a b ...]
                        [--report out.json] [--strict] [--keep] [--verbose]
Exit code: 0 all checks passed, 1 at least one failed (or skipped with --strict), 2 setup error.
Thread counts above the CPUs available to the process are skipped (cannot be judged).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = Path(__file__).resolve().parent / "grade_config.json"

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"


class SetupError(Exception):
    pass


class Grader:
    def __init__(self, cfg, args):
        self.cfg = cfg
        self.args = args
        fftapp = Path(args.fftapp or cfg.get("fftapp", "build/fftapp"))
        self.fftapp = fftapp if fftapp.is_absolute() else ROOT / fftapp
        if not self.fftapp.exists():
            raise SetupError(f"{self.fftapp} not found (build first: cmake --build build)")
        self.seed = cfg.get("seed", 42)
        self.env = dict(os.environ)
        self.env.update({k: str(v) for k, v in cfg.get("env", {}).items()})
        self.cpus = len(os.sched_getaffinity(0))
        self.tmp = Path(tempfile.mkdtemp(prefix="fftgrade_"))
        self.counter = 0
        self.results = []  # dicts: part, status, backend, threads, log2n, detail, ...
        self.backends = self._list_backends()

    # ------------------------------------------------------------------ helpers
    def _list_backends(self):
        r = subprocess.run([str(self.fftapp), "--list-backends"], capture_output=True, text=True)
        if r.returncode != 0:
            raise SetupError("fftapp --list-backends failed: " + r.stderr.strip())
        return r.stdout.split()

    def cleanup(self):
        if self.args.keep:
            print(f"kept run directories in {self.tmp}")
        else:
            shutil.rmtree(self.tmp, ignore_errors=True)

    def record(self, part, status, backend, threads, log2n, detail, **extra):
        r = dict(part=part, status=status, backend=backend, threads=threads, log2n=log2n, detail=detail, **extra)
        self.results.append(r)
        print(f"{status:4}  {part:11} {backend:24} T={threads:<3} N=2^{log2n:<2} {detail}", flush=True)

    def run(self, backend, log2n, threads, repeat=1, warmup=0):
        """Runs fftapp, returns (run dir, meta.json dict)."""
        self.counter += 1
        out = self.tmp / f"{self.counter:04d}_{backend}_n{log2n}_t{threads}"
        cmd = [str(self.fftapp), "run", "--backend", backend, "--log2n", str(log2n), "--seed", str(self.seed),
               "--repeat", str(repeat), "--warmup", str(warmup), "--peaks", "1", "--force", "--out", str(out)]
        env = dict(self.env, OMP_NUM_THREADS=str(threads))
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"{backend} N=2^{log2n} T={threads}: " + (r.stderr.strip() or r.stdout.strip()).splitlines()[-1])
        meta = json.loads((out / "meta.json").read_text())
        if meta.get("threads") not in (None, threads):
            raise RuntimeError(f"{backend}: requested {threads} threads, the run used {meta['threads']}")
        return out, meta

    def compare(self, a, b, rtol):
        cmd = [str(self.fftapp), "compare", str(a), str(b)]
        if rtol is not None:
            cmd += ["--rtol", str(rtol)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        lines = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()]
        keep = [l for l in lines if l.startswith(("DIFFERENT", "relative L2", "error", "NOT COMPARABLE"))]
        return r.returncode, " | ".join(keep or lines[-2:])

    def usable(self, threads):
        return threads <= self.cpus

    # ------------------------------------------------------------------ correctness
    def correctness(self):
        c = self.cfg.get("correctness", {})
        ref = c.get("reference", "dft")
        if ref not in self.backends:
            raise SetupError(f"reference backend '{ref}' is not registered")
        names = c.get("backends", "*")
        names = [b for b in self.backends if b != ref] if names == "*" else list(names)
        if self.args.backends:
            names = [b for b in names if b in self.args.backends]
        sizes = c.get("log2n", [1, 2, 3, 5, 8, 10, 12, 13, 14])
        thread_list = c.get("threads", [1, 2, 4])
        rtol = c.get("rtol")
        print(f"== correctness against '{ref}' (seed {self.seed}) ==")
        for l in sizes:
            try:
                ref_dir, _ = self.run(ref, l, 1)
            except RuntimeError as e:
                self.record("correctness", FAIL, ref, 1, l, f"reference failed: {e}")
                continue
            for b in names:
                for t in (thread_list if b.endswith("_omp") else [1]):
                    if not self.usable(t):
                        self.record("correctness", SKIP, b, t, l, f"only {self.cpus} CPUs available")
                        continue
                    try:
                        d, _ = self.run(b, l, t)
                        rc, text = self.compare(ref_dir, d, rtol)
                    except RuntimeError as e:
                        self.record("correctness", FAIL, b, t, l, str(e))
                        continue
                    if rc == 0:
                        self.record("correctness", PASS, b, t, l, "")
                    else:
                        self.record("correctness", FAIL, b, t, l, text)
                    if not self.args.keep:
                        shutil.rmtree(d, ignore_errors=True)
            if not self.args.keep:
                shutil.rmtree(ref_dir, ignore_errors=True)

    # ------------------------------------------------------------------ speedup
    def cells(self):
        """Expands the rules into {(backend, threads, log2n): (min_speedup, baseline)}.

        A rule with both "threads" and "log2n" measures all their combinations. Otherwise it uses
        the points of speedup.points, restricted to its "threads" / "log2n" list if it has one."""
        sp = self.cfg.get("speedup", {})
        points = [(p["threads"], p["log2n"]) for p in sp.get("points", [])]
        omp = [b for b in self.backends if b.endswith("_omp")]
        cells = {}
        for rule in sp.get("rules", []):
            bs = rule.get("backend", "*")
            bs = omp if bs == "*" else [bs] if isinstance(bs, str) else list(bs)
            if "threads" in rule and "log2n" in rule:
                pts = [(t, l) for t in rule["threads"] for l in rule["log2n"]]
            elif points:
                pts = [(t, l) for t, l in points
                       if t in rule.get("threads", [t]) and l in rule.get("log2n", [l])]
            else:
                raise SetupError("a speedup rule needs 'threads' and 'log2n' or speedup.points must be given")
            for b in bs:
                for t, l in pts:
                    cells[(b, t, l)] = (rule.get("min_speedup"), rule.get("baseline"))
        return cells

    def speedup(self):
        s = self.cfg.get("speedup", {})
        repeat, warmup = s.get("repeat", 5), s.get("warmup", 1)
        stat, retries = s.get("stat", "median_ms"), s.get("retries", 2)
        cells = self.cells()
        if self.args.backends:
            cells = {k: v for k, v in cells.items() if k[0] in self.args.backends}
        print(f"== speedup (stat {stat}, {repeat} repetitions + {warmup} warm-up, up to {retries} retries; "
              f"{self.cpus} CPUs available) ==")
        rtol = self.cfg.get("correctness", {}).get("rtol")
        # one group per (baseline, log2n): the serial run is done once and its output kept
        groups = {}
        for (b, t, l), (thr, base) in cells.items():
            base = base or (b[: -len("_omp")] if b.endswith("_omp") else b)
            groups.setdefault((base, l), []).append((b, t, thr))
        for (base, l), members in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            todo = []
            for b, t, thr in sorted(members, key=lambda m: (m[0], m[1])):
                if b not in self.backends or base not in self.backends:
                    self.record("speedup", FAIL, b, t, l, f"backend '{b}' or baseline '{base}' is not registered")
                elif not self.usable(t):
                    self.record("speedup", SKIP, b, t, l, f"only {self.cpus} CPUs available")
                else:
                    todo.append((b, t, thr))
            if not todo:
                continue
            try:
                base_dir, base_meta = self.run(base, l, 1, repeat, warmup)
            except RuntimeError as e:
                for b, t, _ in todo:
                    self.record("speedup", FAIL, b, t, l, f"baseline failed: {e}")
                continue
            t_base = base_meta["timing"][stat]
            for b, t, thr in todo:
                self.one_cell(b, t, l, thr, base, base_dir, t_base, repeat, warmup, stat, retries, rtol)
            if not self.args.keep:
                shutil.rmtree(base_dir, ignore_errors=True)

    def one_cell(self, b, t, l, thr, base, base_dir, t_base, repeat, warmup, stat, retries, rtol):
        best = None  # (speedup, t_par)
        for attempt in range(1 + retries):
            try:
                d, meta = self.run(b, l, t, repeat, warmup)
            except RuntimeError as e:
                self.record("speedup", FAIL, b, t, l, str(e))
                return
            if attempt == 0:  # the result has to be right; check once
                rc, text = self.compare(base_dir, d, rtol)
                if not self.args.keep:
                    shutil.rmtree(d, ignore_errors=True)
                if rc != 0:
                    self.record("speedup", FAIL, b, t, l, f"result differs from {base}: {text}")
                    return
            t_par = meta["timing"][stat]
            sp = t_base / t_par
            if best is None or sp > best[0]:
                best = (sp, t_par)
            if not thr or best[0] >= thr:
                break
        sp, t_par = best
        need = f" (required {thr:g}x)" if thr else " (no threshold)"
        detail = f"{sp:.2f}x{need}  {base} {t_base:.3f} ms, {b} {t_par:.3f} ms"
        self.record("speedup", PASS if (not thr or sp >= thr) else FAIL, b, t, l, detail,
                    speedup=sp, required=thr, t_base_ms=t_base, t_par_ms=t_par)

    # ------------------------------------------------------------------ summary
    def summary(self):
        n = {s: sum(r["status"] == s for r in self.results) for s in (PASS, FAIL, SKIP)}
        print(f"\n{n[PASS]} passed, {n[FAIL]} failed, {n[SKIP]} skipped")
        for r in self.results:
            if r["status"] == FAIL:
                print(f"  FAIL {r['part']} {r['backend']} T={r['threads']} N=2^{r['log2n']}: {r['detail']}")
        if self.args.report:
            Path(self.args.report).write_text(json.dumps(
                {"cpus": self.cpus, "seed": self.seed, "summary": n, "results": self.results}, indent=1))
            print(f"report written to {self.args.report}")
        return 1 if n[FAIL] or (self.args.strict and n[SKIP]) else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--fftapp", help="path to the fftapp binary (overrides the config)")
    ap.add_argument("--only", choices=["correctness", "speedup"])
    ap.add_argument("--backends", nargs="+", help="restrict both parts to these backends")
    ap.add_argument("--report", help="write the results as JSON")
    ap.add_argument("--strict", action="store_true", help="skipped checks count as failures")
    ap.add_argument("--keep", action="store_true", help="keep the run directories")
    args = ap.parse_args()
    try:
        cfg = json.loads(args.config.read_text())
        g = Grader(cfg, args)
    except (OSError, json.JSONDecodeError, SetupError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    try:
        if args.only != "speedup":
            g.correctness()
        if args.only != "correctness":
            g.speedup()
    except (SetupError, KeyError) as e:
        print(f"error: {e!r}", file=sys.stderr)
        return 2
    finally:
        g.cleanup()
    return g.summary()


if __name__ == "__main__":
    sys.exit(main())
