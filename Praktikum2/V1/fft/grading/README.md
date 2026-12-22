# Grading

Build first (from the repository root):

```sh
cmake -S . -B build && cmake --build build -j && ctest --test-dir build
```

## Grading script

`grading/grade.py` checks correctness (every backend against the reference `dft`) and speedup
(every `*_omp` backend against its serial baseline at the configured points). Exit code:
0 = all passed, 1 = something failed, 2 = setup error. Run it on a compute node: speedups on
the shared login node are meaningless, and the correctness part alone takes minutes there.

```sh
python3 grading/grade.py                                  # both parts, grading/grade_config.json
python3 grading/grade.py --only speedup --backends radix2_omp recursive_omp
python3 grading/grade.py --config grading/grade_config_ltb.json --report grade.json
```

## Config (JSON)

```json
"speedup": {
  "repeat": 3, "warmup": 1, "stat": "median_ms", "retries": 2,
  "points": [{"threads": 4, "log2n": 22}, {"threads": 8, "log2n": 24}],
  "rules": [{"backend": "radix2_omp", "min_speedup": 1.2},
            {"backend": "radix2_omp", "threads": [8], "min_speedup": 3.0}]
}
```

- `points`: where speed is measured; a rule applies to all points, or only to its own
  `threads` / `log2n` lists. A rule with both lists measures exactly those combinations.
- `min_speedup` = required `t_serial / t_omp` (0/null: report only). A later rule overrides an
  earlier one; `"backend": "*"` means every `*_omp` backend; `baseline` overrides the serial backend.
- Cells needing more threads than available CPUs are skipped (`--strict`: counted as failures).
- `env` sets extra environment variables (e.g. `OMP_PROC_BIND`) for all runs.

`grade_config_ltb.json` holds thresholds calibrated on the gold-standard solution
(N = 2^25, 4 to 64 threads, measured speedup x 0.75). Thresholds depend on the hardware: recalibrate
on the grading machine.
