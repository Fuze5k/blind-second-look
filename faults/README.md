# Planted faults for the pilot

**Do not show this folder to anyone, person or model, who writes tests for `pilot/`.** That includes
`physics-check/`, which holds worked answers for the clean code.

24 faults a domain scientist would recognise, planted one at a time in `pilot/src/lpbf_hardness.py`:

| class | faults |
| --- | --- |
| physics | 8 |
| units | 5 |
| statistics | 5 |
| data handling | 6 |

- `faults.json`: the list. For each fault: what a scientist would say is wrong, the sentence in the
  documentation it breaks, what kind of check would notice it, and the proof values.
- `patches/`: one patch per fault.
- `prove.py`: shows that each patch applies, breaks documented behaviour, leaves the documentation as it
  is, and changes a stated result on a stated input by at least 1 %. Writes `proof.csv`.
- `run.py`: runs a test folder against every fault. Its rules are at the top of the file.
- `LOCK.txt`: sha256 of the list, the patches, the proof script and the pilot code and README. Made before
  any test for the pilot existed. `run.py` refuses to run if anything in it has changed.

```
../pilot/.venv/bin/python -B prove.py
../pilot/.venv/bin/python -B run.py PATH/TO/tests --name some-suite    # writes results/some-suite.md and .csv
shasum -a 256 -c LOCK.txt
```

## What to say when reporting results

- The faults, the module and this runner were written by an AI assistant (Claude Opus 5.6, December 2026).
  No domain scientist has reviewed the list yet. If a review rejects a fault, leave the list as it is,
  report the result with and without that fault, and give the reason.
- If the tests are also written by a Claude model, the faults and the tests share an author family.
- One small module and 24 hand-picked faults make a pilot, not an estimate for research code in general.
- A test that only compares outputs with stored outputs catches nearly everything without knowing what is
  right. Look for such tests and count them apart.
- `proof.csv` shows how far each fault moves the final error report of the example study. Several do not move
  it at all.
