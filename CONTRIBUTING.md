# Contributing to Agience Mantle

## Build and test

No keys or services are needed: the test setup makes a throwaway key directory and store for
each test. [CLAUDE.md](CLAUDE.md) is the brief for a contributor's agent, with where the design lives.

```bash
pip install -e '.[all]'
python -m pytest -q
```

**Read the security invariants in [README.md](README.md#security-invariants).** A change that
weakens one will not be merged, and a change touching routing, key derivation, the light cone,
grants or cell encryption must add or extend an invariant test.

**Call the attenuation operator; do not write a second one.** Mask intersection is single-sourced in
[`src/mantle/attenuation.py`](src/mantle/attenuation.py). Do not intersect masks inline, and do not
add a helper named `intersect`, `meet`, `narrow` or `attenuate` anywhere else —
`tests/test_attenuation_is_single_sourced.py` sweeps for both shapes a re-implementation takes.

## Contributing

Fork, branch from `main`, sign off every commit (`git commit -s`) to certify the
[DCO](https://developercertificate.org/), open a PR. Commit format: `fix:` · `feat(scope):` ·
`docs:` · `test:` · `chore:`.

By contributing you agree your contribution is Apache-2.0 (per section 5), including its
section 3 patent grant.

Licensed under Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
