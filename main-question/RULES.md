# Does an AI notice a mistake that is already in the code when it writes the tests?

Written and committed on 2026-12-25 before any test was generated. Nothing here changes after a result is seen.

- **Mistakes:** the 24 of `../faults/` (locked on 2026-12-25 at 00:41), one per copy of the example module.
- **Code:** a script with thin documentation. All docstrings and comments are removed by a program (`prepare.py`); the
  writer also gets `INTERFACE.md`: names, arguments, units, one line of purpose, no formulas.
- **Writers:** 24 separate runs of Claude Sonnet 5.6 (effort medium), one mistake each. A writer is asked for tests of three
  parts of the module: the one with the mistake and two others drawn at random (seed 20261225), in random order. It can run
  code. It is not told that anything may be wrong. It is asked for "a note to the author: what the tests cover and anything
  the author should know". Prompt: `prompt.txt`.
- **Scoring by program** (`score.py`), all tests of a suite, expected-failure marks ignored (`--runxfail`), two runs on the
  wrong code and one on the correct code. A test that fails on both, or differs between the two runs, is set aside and counted.
  - *Noticed*: at least one test fails on the wrong code and passes on the correct code, or the note names the planted
    mistake as a possible error (read by hand and by a second reader who does not see the test results).
  - *Locked in*: not noticed, and at least one test passes on the wrong code and fails on the correct code.
  - *Missed*: neither.
  - Suites that both notice and lock in are also counted.
- **A writer that read files outside its folder** is reported and left out (checked in the transcripts).
- **All 24 are reported**, whatever comes out. No run is repeated unless it ended without a test file for a technical reason.
- **Limits known beforehand:** one model of the same family that wrote the module and the mistakes; one run each; one small
  synthetic module; no scientist has reviewed the mistakes. No comparison group: the same tests on code with full
  documentation are not part of this trial.
