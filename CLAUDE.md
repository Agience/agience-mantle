# Agent brief: agience-mantle

Read this before changing anything here. [CONTRIBUTING.md](CONTRIBUTING.md) is the same guide for
people.

## What this repository is

Mantle is a context manager: a node that keeps a person's artifacts, the grants on them and their
search index in one SQLite file and a content store, and serves them over an HTTP API and MCP
(`/mcp`). [README.md](README.md) says how to run a node; [docs/](docs/README.md) explains the
concepts, the API, grants, events and deployment.

## Run the tests

No keys, accounts or services are needed: the test setup makes a throwaway key directory and store
for each test.

```bash
python -m venv .venv && . .venv/bin/activate    # Windows: py -m venv .venv; .venv\Scripts\activate
pip install -e '.[all]'
python -m pytest -q
```

`pytest` reads `tests/`, the declared test path. A handful of tests read a sibling Agience
repository beside this one; they skip when it is not there. To run one file:
`python -m pytest -q tests/test_attenuation_is_single_sourced.py`.

## Where the design lives

The specification is in [agience-pharos](https://github.com/Agience/agience-pharos):

- `design/architecture.md` and `design/components.md`: what each part of Agience is for.
- `design/ownership-from-containment.md`: who may read and write what.
- `design/local-first-shard.md` and `features/peering-a-local-shard-with-a-hosted-shard.md`: a node
  on a person's own machine, and how two nodes stay in line.
- `design/retrieval.md`: search.
- `design/version-storage.md`: how versions are kept.

A change that disagrees with the design changes the design document in the same pull request, or
says why the design is wrong.

## Rules for a change

- A fix comes with a test that fails before it and passes after.
- Keep the [security invariants](README.md#security-invariants). A change to routing, key
  derivation, grants or encryption adds or extends an invariant test.
- Prefer removing or generalizing the code that failed over adding a special case for one input.
- Call `src/mantle/attenuation.py` for mask intersection; never write a second one.
- Docstrings and comments say what the code does now, not how it got there.
- Plain language and short sentences, in code, docs and commit messages.
- No secrets, keys, tokens, email addresses, host names or personal data in code, tests, fixtures
  or logs. Tests use generated keys and made-up names.
- Sign off each commit (`git commit -s`) for the [DCO](https://developercertificate.org/).
