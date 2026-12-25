# A blind second look: the first trials

Files of four small trials made on 25 December 2026. Can AI sessions that see neither each other nor any hint notice mistakes in scientific code?

| Trial | Folder | Result |
| --- | --- | --- |
| 1. One AI-written test suite, 24 mistakes planted afterwards | `pilot/`, `faults/` | 24 of 24 caught |
| 2. The shipped tests of Elasticipy, 10 planted mistakes | `first-package/` | 10 of 10 caught |
| 3. 24 blind writers, the mistake already in the code, no documentation | `main-question/` | 23 noticed, 1 missed |
| 4. 17 blind writers, the documentation states the same mistake | `main-question/shared/` | 17 named, 4 of them only in the note |

- **Every claim with its verdict:** `main-question/claims.csv` (123 claims from 42 notes). Prompts, rules, notes, tests and scores are next to it.
- **A mistake nobody planted:** `layer_start_temperatures` in `pilot/src/lpbf_hardness.py` creates heat. The file is kept as it was, because the
  trials used it. The repaired one is `corrected/lpbf_hardness.py`; one of the 86 tests fails on it, because that test demands the wrong value.
- **What the writers knew:** names, arguments and units (`main-question/INTERFACE.md`) and which three parts to test. The faulty part was always one of them.
- **Who did what:** Claude Opus 5.6 wrote the module and the mistakes and sorted the claims. The first test suite is AI-written too; which
  model wrote it was not recorded. Claude Sonnet 5.6 was the blind writer in trials 3 and 4. The verdicts here are the AI judge's; verdicts by people are the next step. Four notes hold a wrong detail inside a true claim.
- **All data are synthetic.** Nothing here is a measurement.

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14.

```
cd pilot && uv sync && uv run pytest                                          # 86 pass, 1 expected failure
cd ../faults && ../pilot/.venv/bin/python -B run.py ../pilot/tests --name check  # 24 of 24 caught
```

Trial 2 used Elasticipy at commit 7cdb388 of 2026-12-11 (MIT); `first-package/mistakes.py` quotes single lines of it.
`faults/README.md` is kept as it was during the trial; its warning not to show the folder applied until the tests were written.

## Licence

Code: MIT, see `LICENSE`. Texts, notes and tables: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Paths such as `/tmp/lpbf-work` in the notes are the writers' own folders.

## When the rules were written

They were committed to private repositories before each run, so the hashes below cannot be checked from outside. Trial 1: list of
mistakes d9a39cb, 00:41:56; tests 0631c24, 00:48:43. Trials 2 to 4 (one commit that also changed unrelated files is left out):

```
93897ef  2026-12-25 01:28:26 +0200  Catalyst: ten mistakes for one real package, locked before its tests were opened or run
4cacf21  2026-12-25 01:34:15 +0200  Catalyst: runner split by test file, still before any test result
27f6e1e  2026-12-25 01:39:04 +0200  Catalyst: runner notes which tests run each line, still before any mistake was tried
152ce6c  2026-12-25 02:32:45 +0200  Catalyst: shipped tests on the correct code; no mistake tried yet
996310f  2026-12-25 03:04:41 +0200  Catalyst: rules, prompt and scorer for the main question, locked before any test is generated
105a7b4  2026-12-25 03:04:45 +0200  Catalyst: which copy holds which mistake
f421bbb  2026-12-25 03:12:33 +0200  Catalyst: first trial of the main question, 23 of 24 mistakes noticed, 1 missed, none locked in
239ef0d  2026-12-25 03:12:34 +0200  Catalyst: second trial, the documentation shares the mistake; rules locked before any test is generated
64104f7  2026-12-25 03:12:37 +0200  Catalyst: which copy holds which mistake, second trial
5b467ac  2026-12-25 03:32:02 +0200  Catalyst: second trial, all 17 mistakes named although the documentation states them; four only in the note, not in a test
```
