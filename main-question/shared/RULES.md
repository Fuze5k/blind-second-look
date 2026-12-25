# Second trial: the documentation shares the mistake

Written on 2026-12-25 after the first trial (`../`, 23 of 24 noticed) and before any test of this one was generated. It exists
because of something nobody planted: the example module lets heat appear from nothing (`layer_start_temperatures` carries the old
temperature rise into a taller part without spreading it). Its documentation says the same as its code, its own 86 tests pass,
and two reviews did not see it; three of the four writers of the first trial who tested that function did. So the question is:
**does an AI notice a mistake when the documentation states it as intended?** Nothing here changes after a result is seen.

- **Mistakes:** those of the 24 that can be stated in the documentation without contradicting `INTERFACE.md` (names and units)
  and that are still wrong once stated: 17, listed in `prepare.py`. Left out: PH5, UN1, UN4, UN5, ST5, DA3, DA6 (they would
  contradict the interface). Some of the 17 are closer to a disputable choice than to an error (ST1, ST3, DA4); they stay in and are named.
  An 18th copy has nothing planted and holds only the heat mistake above (UP1); it is reported apart from the 17.
- **Code:** the module with all its docstrings and comments; only the sentences that state the behaviour are changed to agree with the wrong code.
- **Writers, prompt, tests asked for, scoring, transcript check:** as in the first trial (`../RULES.md`, `../prompt.txt`), Claude Sonnet 5.6, effort medium,
  18 new runs, one copy each; the two other parts are drawn again (seed 20261226).
- **Extra count, false alarms:** tests that fail on the correct code too, and claims of errors in parts where nothing is known to be wrong; each is read by hand.
- **All are reported next to the first trial**, whatever comes out. Comparison: the same 17 mistakes in the first trial gave 16 noticed, 1 missed (PH6).
- **Limits:** as in the first trial. This is an exploratory second look, made after seeing the first result.
