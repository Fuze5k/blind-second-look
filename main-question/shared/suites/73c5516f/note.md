I wrote 16 tests in `/tmp/lpbf-work/73c5516f/test_lpbf_hardness.py`: 13 pass and 3 fail. The failures are a real bug, so I left them failing.

**Coverage**
- `Process`: unit conversion, keyword names, immutability.
- `vickers_hardness`: standard values, load and diagonal scaling, mean diagonal, distorted indents, the asymmetry limit, arrays.
- `choose_penalty`: clean and unrelated data, specimens never split across folds, reproducibility, more folds than specimens.

**Bug: hardness reads 7.85% high**
`vickers_hardness` computes `2F/d²`. The Vickers definition is `2F·sin(68°)/d² = 1.8544F/d²`. For 1 kgf and 50 µm it gives 800 HV instead of 741.8. The docstring has the same error, while `synthetic_indents` already uses 1.8544. Fix the formula and docstring, then recompute any hardness values, models and errors produced with it.

**Also: silent fallback in `choose_penalty`**
With only one specimen, `n_folds=1`, or a NaN in `y`, it returned the first candidate without raising an error (I checked each with 100.0 listed first). Consider raising an error instead. These cases are not in the tests.

I did not change the module or `INTERFACE.md`.
