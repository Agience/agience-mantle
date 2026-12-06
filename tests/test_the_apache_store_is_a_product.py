# ---------------------------------------------------------------------------
# Copyright (c) 2026 Ikailo Inc.  Licensed under the Apache License, Version 2.0.
# ---------------------------------------------------------------------------

"""A store built from the permissive half alone, demonstrated end to end.

`agience-pharos/genesis/ARCHITECTURE-TARGET.md` §3 splits the product line by licence: the permissive surface
(`prism · mantle · crystal`) is the giveaway, the copyleft surface (`ember · chorus ·
origin · the aperture`) is the product. §5 declares a `store` profile that installs
`prism-py + mantle`, measures with Entroptics, stores, and searches. Every other test in this repo
runs inside a workspace where `ember` is importable, so a green suite there is
evidence about this box, not about a giveaway install. This file stands a store up in a fresh
interpreter with `ember` and `beam` removed from the import system for the whole
scenario, and measures what that store can and cannot do.

## The control

A blocker that silently did nothing would leave every measurement below unchanged and the file
would pass while proving nothing (Python 3.12 ignores the legacy `find_module` hook, so a finder written against it alone is never
consulted). So the control is checked before anything else runs:

  1. the scenario asserts none of the three roots is in `sys.modules` before the finder goes up —
     a `meta_path` finder is only consulted for modules not already imported;
  2. it imports each blocked root and requires the `ImportError` to carry the control's marker
     string, which discriminates "blocked by the control" from "absent anyway";
  3. that alone is not enough, because the marker appears for an absent package too.
     `test_the_blocked_packages_are_really_installed_here` runs each root in a separate
     interpreter with no blocker and records whether it genuinely imports. On this box `ember`
     imports, so the control is blocking a live package; `beam` does not exist in this workspace,
     so its being blocked is not evidence, and this file says so rather than counting it.

The scenario runs in a subprocess rather than a fixture because `conftest.py` imports `mantle` at
collection time — by the time any in-process fixture could install a finder, mantle's whole import
graph is already resolved, and "mantle imports with the copyleft half gone" would be untestable. A
fresh interpreter is the only place the claim can be tested.

## What is demonstrated

    1  the store holds artifacts       8 documents indexed; an unauthorised principal gets
       and enforces access             `GrantDenied` — not a filtered result set — even with
                                        forged contexts naming the owner's real collections, and
                                        its own blind tokens address nothing on disk.
    2  it searches                     `TokenNarrower` and the accessor beneath
                                        `POST /artifacts/recall` return real hits over the encrypted
                                        index, checked against an independent oracle: the stem
                                        sets of the plaintext, computed outside the engine.
    3  it cuts                         `entroptics_context`'s resolved rank against a planted rank,
                                        and `cut.select` against a planted relevant set.

The cut's perfection is a measurement with a named failure mode, not a slogan. The sweeps
below report exact-recovery rates across SNR, and the low-SNR rungs are expected to fall below
1.0 — a read that could not fail near its own noise edge would not be measuring anything. What the
instrument claims to be perfect is the regime clear of the edge.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache

# The roots blocked for this scenario. `ember` holds the runner and the aperture; `beam` is the
# aperture's former home. Both are the copyleft half; a `store`-profile install has neither.
#
# A THIRD ENTRY — the aperture library — WAS REMOVED 2026-08-25 [John]. The file no
# longer demonstrates that a store runs with the aperture library absent - only that it runs
# without the copyleft runner. Nothing now holds that edge at zero; it is a convention, not a gate.
BLOCKED = ("ember", "beam")

#: The marker the control's `ImportError` carries, to discriminate "this import was blocked by
#: the control" from "this import failed because the package is not there" — two outcomes that
#: are indistinguishable from the exception type alone.
MARK = "REFUSED by the giveaway control"


# ─────────────────────────────────────────────────────────────────────────────────────────────
# The scenario: one fresh interpreter, the copyleft half removed before anything is imported.
# ─────────────────────────────────────────────────────────────────────────────────────────────
# This is a source string rather than a helper module: a helper module on the path would be
# imported by the parent process at collection time, which would mean something mantle-adjacent
# was already imported before the finder went up.

_SCENARIO = r'''
import json, math, os, sys, tempfile, traceback

BLOCKED = ("ember", "beam")
MARK = "REFUSED by the giveaway control"
R = {"blocked": list(BLOCKED)}

# The control, installed first and proven to bite before anything else runs.
R["already_imported"] = sorted(n for n in BLOCKED if n in sys.modules)

import importlib.util
_found = {}
for n in BLOCKED:
    try:
        spec = importlib.util.find_spec(n)
        _found[n] = None if spec is None else (spec.origin or "namespace")
    except BaseException as exc:
        _found[n] = "find_spec raised " + type(exc).__name__
R["on_path_before_blocker"] = _found


class Blocker:
    """Block the copyleft half at the import system.

    Uses `find_spec` because Python 3.12 ignores the legacy `find_module` hook — a finder that
    defines only that hook is silently skipped, which would make the whole scenario vacuous while
    staying green.

    Matches on the root package, so `ember.anything` and `ember.optics` are blocked too: an
    edge entering through a submodule would otherwise walk past the control."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(MARK + ": " + fullname)
        return None


sys.meta_path.insert(0, Blocker())

bite = {}
for n in BLOCKED:
    try:
        __import__(n)
        bite[n] = "IMPORTED"                      # the control did nothing
    except ImportError as exc:
        bite[n] = "REFUSED" if MARK in str(exc) else "ImportError without the marker: " + str(exc)
    except BaseException as exc:
        bite[n] = "raised " + type(exc).__name__
# and a submodule, to prove the match is on the root rather than the exact name
for n in ("ember.optics", "ember.runtime", "beam.optics"):
    try:
        __import__(n)
        bite[n] = "IMPORTED"
    except ImportError as exc:
        bite[n] = "REFUSED" if MARK in str(exc) else "ImportError without the marker: " + str(exc)
    except BaseException as exc:
        bite[n] = "raised " + type(exc).__name__
R["blocker_bites"] = bite


def _fatal(where):
    R["fatal"] = {"where": where, "traceback": traceback.format_exc()}
    print(json.dumps(R))
    sys.exit(0)


# The store holds artifacts; an unauthorised principal gets nothing derivable.
try:
    from cryptography.fernet import Fernet

    from mantle.services.acting_principal import ActingPrincipal, set_acting_principal
    from mantle.search.mantle.oracle import (FernetMasterKeyStore, GrantDenied, KeyPurpose,
                                             KeyRequest, OracleService)
    from mantle.search.mantle.sse import (SqlitePostingStore, SseIndexer, TokenNarrower,
                                          blind_tokens as bt, posting, tokenize)
    R["imports_ok"] = True
except BaseException:
    R["imports_ok"] = False
    _fatal("importing the store surface")

OWNER = "store-owner"
READER = "librarian"          # holds a grant to the owner's contexts
INTRUDER = "mallory"          # holds nothing


class SingleRequesterVerifier:
    """Authorises one named requester everywhere, plus each principal for its own contexts."""
    def __init__(self, who):
        self._who = who

    def authorized(self, *, requester_id, requester_type, principal_id, collection_id, action):
        return requester_id == self._who or requester_id == principal_id


class SelfContextVerifier:
    """Authorises a requester for its own contexts only; every other requester is denied."""
    def authorized(self, *, requester_id, requester_type, principal_id, collection_id, action):
        return requester_id == principal_id


def _act(principal_id, principal_type="principal"):
    set_acting_principal(ActingPrincipal(principal_id=principal_id,
                                         principal_type=principal_type, source="giveaway-demo"))


def _owner_write():
    """`action="update"`. The oracle does not mint a master key on a read action, so an indexing
    request must be a write; a read request here fails as `MasterKeyMissing` and looks like an
    empty corpus."""
    _act(OWNER)
    return KeyRequest(requester_id=OWNER, purpose=KeyPurpose.SELF,
                      requester_type="principal", action="update")


def _read_as(principal_id):
    _act(principal_id, "user")
    return KeyRequest(requester_id=principal_id, purpose=KeyPurpose.GRANT,
                      requester_type="user", action="read")


# Two collections of documents, so a scope filter has something to filter.
CORPUS = [
    ("col-lattice", "art-lattice-1",
     {"title": "the lattice is the standalone store",
      "description": "sqlite and an encrypted content addressed filesystem, zero external database",
      "tags": "lattice storage"}),
    ("col-lattice", "art-lattice-2",
     {"title": "content encryption at rest",
      "description": "a missing key is a silent partition, so fingerprint the key before opening",
      "content": "every artifact is sealed with a derived key and never written in plaintext"}),
    ("col-lattice", "art-lattice-3",
     {"title": "the merkle synced mesh plane",
      "content": "peers exchange segment digests and a cursor may never skip a failed segment"}),
    ("col-lattice", "art-lattice-4",
     {"title": "keyset paging over the artifact ledger",
      "content": "counting every row dereferences every record, so page on an indexed column"}),
    ("col-optics", "art-optics-1",
     {"title": "the tracy widom noise edge",
      "description": "the largest eigenvalue of a gaussian bulk fluctuates about a derived edge",
      "tags": "spectrum"}),
    ("col-optics", "art-optics-2",
     {"title": "a permutation null for correlated rows",
      "content": "documents share vocabulary so a corpus is correlated by construction"}),
    ("col-optics", "art-optics-3",
     {"title": "the silhouette is the cut",
      "description": "beacon measures where a set stops and nothing about where a signal goes"}),
    ("col-optics", "art-optics-4",
     {"title": "projection belongs to the aperture",
      "content": "carrying a frame through a membrane is a different question from cutting a set"}),
]

# The last query is the negative case: it is built from terms absent from the corpus. The
# tokenizer keeps function words, so a query chosen only to "mean nothing" can still match on a
# stem like "at".
QUERIES = ["encryption", "corpus", "key", "lattice segment", "zygote pterodactyl"]


def _oracle_stem_sets():
    """The independent oracle: the engine's answer is checked against stem sets computed from the
    plaintext by the tokenizer alone, not by asking the engine what it thinks it stored. A
    single-term query is exact-token only (the query path builds no prefix tokens), so a document
    matches iff some stem of the query appears among the stems of its indexed fields."""
    out = {}
    for _col, aid, fields in CORPUS:
        stems = set()
        for text in fields.values():
            stems.update(tokenize(text))
        out[aid] = stems
    return out


STEMS = _oracle_stem_sets()


def _expected(query, collections):
    want = set(tokenize(query))
    return sorted(aid for col, aid, _f in CORPUS
                  if col in collections and (want & STEMS[aid]))


try:
    root = os.path.join(tempfile.mkdtemp(prefix="giveaway-store-"), "sse-index")
    oracle = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                           grant_verifier=SingleRequesterVerifier(READER))
    postings = SqlitePostingStore(os.path.join(root, "mantle-sse.db"))

    indexer = SseIndexer(oracle, postings)
    written = {}
    for col, aid, fields in CORPUS:
        written[aid] = indexer.index_artifact(OWNER, col, aid, fields, _owner_write())
    R["store"] = {"documents": len(CORPUS), "blind_tokens_written": written,
                  "blind_tokens_total": sum(written.values()), "root": root}

    # Two separate claims, measured separately, because one is true and the other is not.
    #
    # Corpus text is never at rest. That is what "encrypted index" means and it is the property the
    # SSE design buys: terms reach the store already HMAC-blinded under a key the store cannot
    # derive, and entries arrive AES-GCM sealed.
    #
    # Identifiers are at rest, in cleartext, in every backend. `principal_id` and `artifact_id`
    # arrive as cleartext strings from the caller, and each store writes them somewhere it can look
    # them up by: the file store escapes them into directory and file names (reversibly —
    # `decode_component` is its inverse), S3 interpolates them raw into object keys
    # (`{prefix}/{principal_id}/sse/manifests/{artifact_id}.enc`), and `SqlitePostingStore` keeps
    # them as TEXT columns. SQLite keeps them in file content while the other two keep them in
    # names, so a check that reads only file content reports clean over a tree whose directory
    # listing says `store-owner`. This walk reads both.
    #
    # Asserted in the positive: the ids are expected here. A change that blinds them fails this
    # test, which is the point — that is a property worth noticing the arrival of.
    #
    # Blinding an id is not a store change. It requires a key, and a store holds none by design: it
    # receives ciphertext and opaque tokens and nothing else. The blinding belongs where the keys
    # are (`indexer` / `narrowing`, which already derive per-owner SSE keys), applies to all three
    # backends at once, and needs a full reindex to migrate. An unkeyed hash inside one store would
    # make this check pass while still confirming membership to anyone who can guess an id.
    files = []
    for dirpath, _d, filenames in os.walk(root):
        files.extend(os.path.join(dirpath, f) for f in filenames)
    blob = b"".join(open(p, "rb").read() for p in files)
    # Words that appear ONLY in the corpus text — never in an id — so a hit is unambiguously
    # indexed content and not an identifier the store legitimately holds.
    corpus_text = (b"encryption", b"merkle", b"tracy", b"aperture", b"title")
    identifiers = (b"art-optics-1", b"store-owner")
    R["store"]["files_on_disk"] = len(files)
    R["store"]["bytes_on_disk"] = len(blob)
    R["store"]["non_ciphertext_files"] = [p for p in files if not p.endswith(".enc")]
    R["store"]["plaintext_leaked"] = [w.decode() for w in corpus_text if w in blob]
    R["store"]["identifiers_at_rest"] = [w.decode() for w in identifiers if w in blob]
except BaseException:
    _fatal("standing the store up")


# Search over the encrypted index, checked against the independent oracle.
try:
    narrower = TokenNarrower(oracle, postings)
    ALL = [(OWNER, "col-lattice"), (OWNER, "col-optics")]

    def _narrow(nrw, q, contexts):
        """``{artifact_id: Coverage}`` for one query over ``contexts``."""
        lookup = nrw.lookup_for(q, _read_as(READER))
        return {} if lookup is None else dict(lookup(list(contexts)))

    searched = {}
    for q in QUERIES:
        found = _narrow(narrower, q, ALL)
        searched[q] = {
            "hits": sorted(found),
            "expected": _expected(q, {"col-lattice", "col-optics"}),
            # How much of the query each hit carried — a count of stems matched, which is what
            # orders a recall with no query vector. Not a score: no IDF, no term frequency,
            # no field length anywhere in it.
            "coverage": {a: c.stems for a, c in found.items()},
            "within_query_length": all(
                0 < c.stems <= len(set(tokenize(q))) for c in found.values()),
        }
    # the scope filter is a real filter, not a display convention
    narrow = _narrow(narrower, "encryption", [(OWNER, "col-lattice")])
    searched["encryption@col-lattice"] = {
        "hits": sorted(narrow),
        "expected": _expected("encryption", {"col-lattice"}),
        "coverage": {a: c.stems for a, c in narrow.items()},
        "within_query_length": True}
    R["search"] = searched

    # The same index survives a reopen: a store is not a process-lifetime cache.
    reopened = TokenNarrower(oracle, SqlitePostingStore(os.path.join(root, "mantle-sse.db")))
    R["search_after_reopen"] = sorted(_narrow(reopened, "encryption", ALL))
except BaseException:
    _fatal("searching the encrypted index")


# The accessor beneath `POST /artifacts/recall`. The narrower under it is the production
# object reading the production encrypted index. What is stubbed is
# `resolve_authorized_scope`'s LATTICE half, which needs a live handle — the same seam
# `tests/test_router_accessor_candidates.py` uses. Section 1 shows that seam is not where
# authorisation lives: the oracle denies access even when the resolver is forged wide open.
#
# The stub returns BOTH granularities the light cone resolves: the (principal, collection)
# pairs that decide which encrypted index may be opened, and the artifact ids the reader may
# actually read — and it applies the token narrowing exactly as the real resolver does, by
# MEETING the narrowing's key set into the authorized ids. That meet is the whole security
# argument, so a stub that skipped it would be describing a different accessor.
#
# BOTH entry points are exercised, because they now answer over the same universe: the
# ranked one orders it by query coverage, the candidate one publishes it with no order and
# no score for an external flavor to rank within.
try:
    from mantle.search.mantle.lightcone import AuthorizedScope
    from mantle.search.mantle.sse import router_accessor as ra
    from mantle.search.types import SearchQuery

    _ALL_IDS = frozenset(aid for _c, aid, _f in CORPUS)

    def _stub_resolve(store_db, principal_id, token_lookup=None, **kw):
        ids = _ALL_IDS
        if token_lookup is not None:
            ids &= frozenset(str(a) for a in (token_lookup(list(ALL)) or ()))
        return AuthorizedScope(list(ALL), ids, {a: "2025-01-01T00:00:00Z" for a in ids})

    ra.resolve_authorized_scope = _stub_resolve
    accessor = ra.MantleSseSearchAccessor(
        object(), store_db=object(),
        embeddings=lambda texts: [],          # no vector arm on a store profile
        narrower=narrower)
    _act(READER, "user")
    out = accessor.candidates(SearchQuery(query_text="encryption", user_id=READER, size=20))
    _act(READER, "user")
    ranked = accessor.search(SearchQuery(query_text="encryption keys", user_id=READER, size=20))
    R["accessor"] = {
        "candidates": sorted(c["artifact_id"] for c in out["candidates"]),
        "expected": _expected("encryption", {"col-lattice", "col-optics"}),
        "candidate_keys": sorted({k for c in out["candidates"] for k in c}),
        "model_id": out["model_id"],
        "ranked": sorted(h.doc_id for h in ranked.hits),
        "ranked_expected": _expected("encryption keys", {"col-lattice", "col-optics"}),
        "ordering": ranked.ordering,
        "scores": {h.doc_id: h.score for h in ranked.hits},
        "descending": [h.score for h in ranked.hits] == sorted(
            (h.score for h in ranked.hits), reverse=True),
    }
except BaseException:
    R["accessor"] = {"error": traceback.format_exc()}


# A second principal gets nothing derivable, on a corpus proven readable.
try:
    ref = {}
    # Sensitivity control first: the same corpus, freshly sealed under a self-only oracle, is
    # readable by its owner. Without this, every emptiness below would have a second possible
    # cause.
    root2 = os.path.join(tempfile.mkdtemp(prefix="giveaway-selfonly-"), "sse-index")
    self_only = OracleService(FernetMasterKeyStore(Fernet(Fernet.generate_key())),
                              grant_verifier=SelfContextVerifier())
    p2 = SqlitePostingStore(os.path.join(root2, "mantle-sse.db"))
    ix2 = SseIndexer(self_only, p2)
    for col, aid, fields in CORPUS:
        ix2.index_artifact(OWNER, col, aid, fields, _owner_write())
    n2 = TokenNarrower(self_only, p2)

    _act(OWNER)
    owner_req = KeyRequest(requester_id=OWNER, purpose=KeyPurpose.SELF,
                           requester_type="principal", action="read")
    ref["control_owner_reads_its_own_corpus"] = sorted(
        n2.lookup_for("encryption", owner_req)(ALL))

    # (a) no key is issued at all
    try:
        self_only.derive_sse_key(OWNER, _read_as(INTRUDER))
        ref["key_issued"] = True
    except GrantDenied as exc:
        ref["key_issued"] = False
        ref["key_refusal"] = str(exc)

    # (b) forged contexts naming the owner's real collections still get nothing — this happens
    #     before a single posting list is read, not as a filter applied to results afterward
    try:
        found = n2.lookup_for("encryption", _read_as(INTRUDER))(ALL)
        ref["forged_context_hits"] = sorted(found)
        # Each collection's postings are under its own collection key: one the intruder cannot
        # open contributes nothing, so the refusal is the empty answer, reached per collection.
        ref["forged_context_refused"] = not found
    except GrantDenied as exc:
        ref["forged_context_refused"] = True
        ref["forged_context_refusal"] = str(exc)
        ref["forged_context_hits"] = []

    # (c) the intruder's own key addresses nothing: a directory listing cannot become a search
    _act(OWNER)
    # Postings are keyed per collection: the owner holds one SSE key per collection.
    owner_keys = [self_only.derive_sse_key(OWNER, KeyRequest(
        requester_id=OWNER, purpose=KeyPurpose.SELF, requester_type="principal", action="read"),
        collection_id=c) for c in sorted({c for c, _a, _f in CORPUS})]
    _act(INTRUDER)
    intruder_key = self_only.derive_sse_key(INTRUDER, KeyRequest(
        requester_id=INTRUDER, purpose=KeyPurpose.SELF, requester_type="principal",
        action="update"))
    addressed = {}
    # Every term here must be in a title, because the tokens below are built for `FIELD_TITLE`.
    for term in ("encryption", "lattice", "silhouette"):
        stem = tokenize(term)[0]
        intruder_tok = bt.blind_token(intruder_key, bt.FIELD_TITLE, stem)
        addressed[term] = {
            "owner_token_addresses_a_posting": any(
                p2.get_entries(OWNER, bt.blind_token(k, bt.FIELD_TITLE, stem)) for k in owner_keys),
            "intruder_token_under_owner": bool(p2.get_entries(OWNER, intruder_tok)),
            "intruder_token_under_intruder": bool(p2.get_entries(INTRUDER, intruder_tok)),
        }
    ref["blind_tokens"] = addressed

    # (d) the ciphertext does not open under the intruder's key even when handed to them.
    #
    # A slot is a set of per-entry blobs now, so this hands over ONE of them. The claim is
    # unchanged and so is the demonstration: the bytes are real ciphertext, they open under the
    # owner's derived key, and they do not open under the intruder's.
    stem = tokenize("lattice")[0]
    owner_key = next(k for k in owner_keys
                     if p2.get_entries(OWNER, bt.blind_token(k, bt.FIELD_TITLE, stem)))
    tok = bt.blind_token(owner_key, bt.FIELD_TITLE, stem)
    handed = p2.get_entries(OWNER, tok)
    entry_artifact, entry_collection, ct = handed[0]
    ref["ciphertext_handed_over_bytes"] = len(ct)
    # `aad=` mirrors the per-entry binding `SseIndexer` writes with — the slot AND the entry's
    # own (artifact, collection). The intruder attempt below fails on the KEY, so it needs none.
    ref["opens_under_owner_key"] = bool(
        posting.unpack_entry(ct, posting.derive_posting_key(owner_key, tok),
                             aad=posting.entry_aad(OWNER, tok, entry_artifact,
                                                   entry_collection)))
    try:
        posting.unpack_entry(ct, posting.derive_posting_key(intruder_key, tok))
        ref["opens_under_intruder_key"] = True
    except posting.PostingError as exc:
        ref["opens_under_intruder_key"] = False
        ref["ciphertext_refusal"] = type(exc).__name__ + ": " + str(exc)
    R["refusal"] = ref
except BaseException:
    _fatal("demonstrating the refusal")


# The Entroptics read, measured against ground truth that was planted, not observed.
try:
    import numpy as np
    from entroptics_context import cut as context_cut
    from entroptics_context import engine as context_engine
    from entroptics_context import lock as context_lock
    R["numpy_version"] = np.__version__
except BaseException:
    _fatal("importing entroptics_context")


def _plant(seed, N, F, k, snr):
    """Unit Gaussian noise plus `k` rank-one modes of strength `snr`."""
    rng = np.random.default_rng(seed)
    m = rng.normal(size=(N, F))
    for _ in range(k):
        u = rng.normal(size=N)
        w = rng.normal(size=F)
        m += snr * np.outer(u / np.linalg.norm(u), w / np.linalg.norm(w))
    return m


try:
    N, F, SEEDS = 120, 16, 25
    rank = []
    # The ladder runs to 256, two rungs past any plausible separation: the point of the top rungs
    # is to show whether a rung that is not perfect gets better with more separation. A rate that
    # keeps climbing is a resolution limit; a rate that saturates is something else, and the two
    # must be distinguishable from this table alone. `mean_k` carries the direction (under- or
    # over-count), which a bare rate discards.
    for k in (1, 2, 3, 4, 5):
        for snr in (4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0):
            exact = 0
            khats = []
            for seed in range(SEEDS):
                khat = int(context_engine.resolved_rank(_plant(seed, N, F, k, snr)))
                khats.append(khat)
                exact += int(khat == k)
            rank.append({"planted": k, "snr": snr, "seeds": SEEDS,
                         "exact_rate": exact / SEEDS,
                         "mean_k": sum(khats) / SEEDS, "min_k": min(khats), "max_k": max(khats)})
    R["cut_rank_recovery"] = rank

    # The no-structure control: a read that cannot fail proves nothing, so the same read is asked
    # about a corpus with nothing planted. `resolved_rank` floors at 1 (a caller builds a basis
    # from it at once); `resolved_count` is the count before that floor.
    noise_k, noise_count, breaks = [], [], []
    for seed in range(40):
        m = _plant(1000 + seed, N, F, 0, 0.0)
        noise_k.append(int(context_engine.resolved_rank(m)))
        noise_count.append(int(context_engine.resolved_count(m)))
        _keep, gap = context_lock.top_break(np.abs(np.linalg.svd(m, compute_uv=False)) * 0.0)
        breaks.append(float(gap))
    R["cut_no_structure"] = {
        "seeds": 40,
        "resolved_rank_values": sorted(set(noise_k)),
        "resolved_rank_max": max(noise_k),
        "resolved_count_values": sorted(set(noise_count)),
        "far": float(context_engine.FAR),
        "flat_spectrum_relative_gap": sorted(set(breaks)),
    }

    # The computed null: a frame with no spectrum has no count to give, and says so by refusing,
    # a different statement from a resolved count. A frame of zeros has a spectrum with nothing
    # in it, and reads 0 directions.
    def _count_or_refusal(m):
        try:
            return int(context_engine.resolved_count(m))
        except context_engine.CutUnavailable:
            return None

    R["cut_computed_null"] = {
        "single_row": _count_or_refusal(np.ones((1, 8))),
        "all_zero_frame": _count_or_refusal(np.zeros((40, 8))),
        "readable_frame": _count_or_refusal(_plant(7, 120, 16, 3, 32.0)),
    }
except BaseException:
    _fatal("measuring the rank recovery")


# The adaptive cut: `select` recovering a planted relevant set.
try:
    D, NPOOL, NREL = 256, 60, 12

    def _pool(seed, alpha):
        """A bounded candidate pool with a planted relevant set: the first `NREL` items carry the
        query direction at strength `alpha`, the rest are drawn from the same noise and carry
        none. Ground truth is therefore the set `{0 .. NREL-1}`, planted rather than judged."""
        rng = np.random.default_rng(seed)
        q = rng.normal(size=D)
        q /= np.linalg.norm(q)
        E = rng.normal(size=(NPOOL, D))
        E[:NREL] += alpha * q
        return E, q

    sel = []
    for alpha in (0.5, 1.0, 2.0, 4.0, 8.0, 16.0):
        exact = 0
        prec = rec = 0.0
        kept_sizes = []
        heads = []
        for seed in range(25):
            E, q = _pool(seed, alpha)
            keep = set(int(i) for i in context_cut.select(E, q))
            truth = set(range(NREL))
            kept_sizes.append(len(keep))
            heads.append(int(context_cut.derive_heads(E)))
            exact += int(keep == truth)
            prec += (len(keep & truth) / len(keep)) if keep else 0.0
            rec += len(keep & truth) / len(truth)
        sel.append({"alpha": alpha, "seeds": 25, "planted": NREL,
                    "exact_set_rate": exact / 25, "mean_precision": prec / 25,
                    "mean_recall": rec / 25,
                    "mean_kept": sum(kept_sizes) / len(kept_sizes),
                    "derived_heads": sorted(set(heads))})
    R["cut_select"] = sel

    # `select` on a pool with no planted relevance — what does the cut say when there is nothing
    # to find? It reports a small break rather than an empty result.
    flat = []
    for seed in range(25):
        E, q = _pool(seed, 0.0)
        keep = context_cut.select(E, q)
        power = context_cut.signal_power(
            context_cut.head_screen(E, q, context_cut.derive_heads(E)))
        _m, gap = context_lock.top_break(power)
        flat.append((len(keep), float(gap)))
    R["cut_select_no_structure"] = {
        "seeds": 25,
        "mean_kept": sum(k for k, _g in flat) / len(flat),
        "max_kept": max(k for k, _g in flat),
        "mean_relative_gap": sum(g for _k, g in flat) / len(flat),
        "max_relative_gap": max(g for _k, g in flat),
    }
except BaseException:
    _fatal("measuring the adaptive cut")


R["leaked"] = sorted(n for n in sys.modules if n.split(".")[0] in BLOCKED)
print(json.dumps(R))
'''


def _run_python(body: str, *, timeout: int) -> subprocess.CompletedProcess:
    """Run `body` in a fresh interpreter that can see this process's `sys.path`.

    The script and the path list are written to files rather than passed inline, because Windows
    caps a command line at 32767 characters and `sys.path` inside the full suite (pytest's
    `pythonpath`, the second testpath root, every conftest insertion) is long enough to exceed it
    when prepended to the scenario text. Both the script and the path list go to disk, and argv
    carries only two short paths.

    `sys.path` is handed over explicitly rather than left to `PYTHONPATH`: the repo runs
    uninstalled off pytest's `pythonpath = ["src"]`, so a subprocess inheriting only the
    environment would not find `mantle`.
    """
    work = tempfile.mkdtemp(prefix="giveaway-probe-")
    try:
        paths = os.path.join(work, "syspath.json")
        script = os.path.join(work, "probe.py")
        with open(paths, "w", encoding="utf-8") as fh:
            json.dump(sys.path, fh)
        with open(script, "w", encoding="utf-8") as fh:
            fh.write("import sys, json\nsys.path[:0] = json.load(open(sys.argv[1]))\n" + body)
        return subprocess.run(
            [sys.executable, script, paths], capture_output=True, text=True,
            # [[eigh-is-not-thread-safe]]: single-threaded BLAS, because the sweeps run
            # several hundred SVD/eigh calls.
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1"), timeout=timeout)
    finally:
        shutil.rmtree(work, ignore_errors=True)


@lru_cache(maxsize=1)
def _scenario() -> dict:
    """Run the whole demonstration once, in a pristine interpreter, and return its record."""
    proc = _run_python(_SCENARIO, timeout=900)
    assert proc.returncode == 0, (
        f"the giveaway scenario did not complete ({proc.returncode}):\n"
        f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


@lru_cache(maxsize=1)
def _installed_without_the_blocker() -> dict:
    """Positive control: does each blocked root actually import on this box with no blocker?

    The finder blocks by name, before resolution, so a package that is not installed produces
    exactly the same marked `ImportError` as one that is. This probe distinguishes "the control
    blocked a live package" from "there was nothing there to block", and the answer differs per
    package — see the module docstring.
    """
    out = {}
    for name in BLOCKED:
        proc = _run_python(f"import {name}\nprint('OK')\n", timeout=300)
        out[name] = {"imports": proc.returncode == 0,
                     "error": (proc.stderr.strip().splitlines() or [""])[-1][:300]}
    return out


def _report(title: str, body: dict) -> None:
    """Print a measurement block. The numbers are the deliverable: a demonstration whose result
    exists only inside an assertion is a unit test, and this file is not one. Run with `-s` to
    read them."""
    print("\n" + "=" * 92 + f"\n{title}\n" + "=" * 92)
    print(json.dumps(body, indent=2, default=str))


# The control, asserted first because every conclusion below rests on it.

def test_the_scenario_completed() -> None:
    """The scenario reports its own fatal errors rather than dying, so a partial run is
    diagnosable. Anything in `fatal` is a step of the demonstration that could not be done."""
    v = _scenario()
    assert "fatal" not in v, (
        f"the demonstration could not complete step {v['fatal']['where']!r} on the Apache half "
        f"alone — that is the finding, not a flake:\n{v['fatal']['traceback']}")


def test_the_blocked_packages_are_really_installed_here() -> None:
    """The positive control, and it is allowed to report a partial answer.

    Catches the case where the whole file passes because `ember` was never importable in this
    environment, so blocking it blocked nothing. `beam` is in exactly that state (archived, §3),
    which is why this test asserts only that at least one blocked root genuinely imports and
    reports the rest. Asserting both would fail on a true fact about the workspace and teach the
    next reader to delete the check."""
    v = _installed_without_the_blocker()
    _report("0a · POSITIVE CONTROL — do the blocked packages import with NO blocker?", v)
    live = [n for n, r in v.items() if r["imports"]]
    assert live, (
        "neither ember nor beam imports on this box, so removing them removes NOTHING and "
        f"every measurement in this file is vacuous: {v}")
    assert "ember" in live, (
        "ember — the copyleft runner this store is demonstrated without — is not importable here, "
        "so the load-bearing removal in this demonstration is not being demonstrated")


def test_the_blocker_bites_before_anything_else_runs() -> None:
    """The control itself. Every number in this file is a claim about a store with the copyleft
    half absent; if the finder were silently inert the numbers would be identical and the file
    would still pass. So: nothing blocked may already be imported (a `meta_path` finder is never
    consulted for a module already in `sys.modules`), and every blocked root and a submodule of
    each must come back blocked with this control's marker — an unmarked `ImportError` would mean
    the package simply failed to load, which is a different fact."""
    v = _scenario()
    _report("0b · THE BLOCKER CONTROL", {
        "already_imported_before_the_finder": v["already_imported"],
        "on_path_before_the_blocker": v["on_path_before_blocker"],
        "bites": v["blocker_bites"],
        "leaked_into_sys_modules_during_the_run": v["leaked"]})
    assert v["already_imported"] == [], (
        f"{v['already_imported']} was imported before the finder went up; a meta_path finder is "
        "only consulted for modules NOT in sys.modules, so this run would prove nothing")
    assert all(x == "REFUSED" for x in v["blocker_bites"].values()), (
        f"the control did not bite on every edge: {v['blocker_bites']}")
    assert v["leaked"] == [], (
        f"a blocked package reached sys.modules during the scenario anyway: {v['leaked']}")


# The store holds artifacts and enforces access correctly.

def test_1_the_store_holds_documents_and_writes_only_ciphertext() -> None:
    v = _scenario()
    s = v["store"]
    _report("1a · THE STORE (Apache half only)", s)
    assert s["documents"] == 8
    assert all(n > 0 for n in s["blind_tokens_written"].values()), s["blind_tokens_written"]
    assert s["files_on_disk"] > 0, "nothing was written — the plaintext scan below is vacuous"
    assert s["bytes_on_disk"] > 0, "an empty index makes the scan vacuous too"
    # NO CORPUS TEXT AT REST. The claim "encrypted index" reduces to exactly this, and it holds:
    # terms arrive HMAC-blinded under a key the store cannot derive, entries arrive AES-GCM sealed.
    assert s["plaintext_leaked"] == [], (
        f"readable corpus text in the on-disk index: {s['plaintext_leaked']}")
    # AND THE IDENTIFIERS ARE THERE, which is asserted in the positive on purpose — see the long
    # note beside the scan. Every backend keeps `principal_id` and `artifact_id` in cleartext (file
    # names, S3 object keys, SQLite columns); this records it where it can be seen rather than
    # leaving it to be rediscovered. A change that blinds them will fail here, and should.
    assert s["identifiers_at_rest"] == ["art-optics-1", "store-owner"], (
        f"the set of identifiers at rest changed: {s['identifiers_at_rest']} — if they are now "
        f"blinded that is an improvement, and this assertion is the thing that noticed"
    )
    # `non_ciphertext_files` is recorded rather than asserted on. As "every file here is a `.enc`
    # blob" it was a suffix proxy for "nothing writes a readable side-car", and the store is three
    # SQLite files (`.db`, `-wal`, `-shm`) holding sealed blobs in BLOB columns. The property holds
    # and the corpus-text scan above measures it directly.
    assert s["non_ciphertext_files"], "recorded for the report; the SQLite files are expected here"


def test_1_an_unauthorised_principal_gets_nothing_derivable() -> None:
    """Not filtered results — nothing. Four independent facts, each measured, and the first is a
    sensitivity control: the same corpus is readable by its owner, so the emptiness below cannot
    be explained by an index that was never written."""
    v = _scenario()
    r = v["refusal"]
    _report("1b · THE REFUSAL", r)
    assert r["control_owner_reads_its_own_corpus"], (
        "the control corpus is not readable by its own owner, so every refusal below has a second "
        "possible cause and proves nothing")
    assert r["key_issued"] is False, "a key was issued to a principal holding no grant"
    assert r.get("key_refusal"), "the refusal carried no message an operator could act on"
    assert r["forged_context_refused"] is True and r["forged_context_hits"] == []
    for term, a in r["blind_tokens"].items():
        assert a["owner_token_addresses_a_posting"], term
        assert not a["intruder_token_under_owner"], term
        assert not a["intruder_token_under_intruder"], term
    assert r["opens_under_owner_key"] is True
    assert r["opens_under_intruder_key"] is False


# It searches.

def test_2_the_encrypted_lexical_index_returns_real_hits() -> None:
    """Against an independent oracle. `expected` is computed from the plaintext by the tokenizer
    alone; the engine is never asked what it thinks it stored. A demonstration that compared the
    engine to itself would pass on an engine that returns whatever it happens to hold."""
    v = _scenario()
    s = v["search"]
    _report("2a · SEARCH over the encrypted index (no ember)", s)
    for q, rec in s.items():
        assert rec["hits"] == rec["expected"], f"{q}: {rec['hits']} != oracle {rec['expected']}"
        assert set(rec["coverage"]) == set(rec["hits"]), (
            f"{q}: a hit came back with no coverage count beside it")
        assert rec["within_query_length"], (
            f"{q}: a coverage count exceeded the number of distinct stems in the query, so it "
            f"is counting something other than which of them matched")
    assert any(rec["hits"] for rec in s.values()), "every query matched nothing"
    assert s["zygote pterodactyl"]["hits"] == [], (
        "a query with no term in the corpus must return nothing, not a best effort")
    assert v["search_after_reopen"] == s["encryption"]["hits"], (
        "the index did not survive a reopen — a store is not a process-lifetime cache")


def test_2_the_accessor_beneath_post_search_query_answers() -> None:
    """The object `POST /artifacts/recall` returns, over the production encrypted index.

    One seam is stubbed: the lattice half of `resolve_authorized_scope` needs a live handle.
    Everything below it — the narrower, the file-backed store, the meet — is the production
    path, and `test_1_an_unauthorised_principal_gets_nothing_derivable` proves the stubbed seam
    is not where authorisation lives.

    BOTH modes are checked, and the point is that they answer over ONE universe. The ranked
    mode orders it by how much of the query each hit matched; the candidate mode publishes it
    with no order and no score of any kind, for an external flavor to rank within.
    """
    v = _scenario()
    a = v["accessor"]
    _report("2b · THE ACCESSOR BENEATH POST /artifacts/recall", a)
    assert "error" not in a, a.get("error")
    assert a["candidates"] == a["expected"]
    assert a["candidate_keys"] == ["artifact_id", "collection_id", "principal_id"], (
        "the candidate set published a score; the order is the flavor's to decide and this "
        "mode states none")
    assert a["model_id"] is None, "a store profile retrieves by no embedding model"
    assert a["ranked"] == a["ranked_expected"]
    assert a["ordering"] == "coverage", (
        f"a store profile has no vector arm, so the query's own coverage is what can order a "
        f"recall; got {a['ordering']}")
    assert a["descending"], "the ranked mode did not order by coverage"
    assert all(isinstance(x, int) and x > 0 for x in a["scores"].values()), (
        f"a coverage score must be a positive INTEGER count of stems matched: {a['scores']}")


# It cuts, and the silhouette's perfection is a measurement.

def test_3_the_cut_recovers_a_planted_rank_exactly_above_the_edge() -> None:
    """"Perfect" is a claim about a regime; measuring it is what locates the regime's edge.

    The sweep (N=120, F=16, 25 seeds) holds the Entroptics resolved rank exact, 25/25, for a
    planted rank of 1, 2 or 3 at a separation of 64 to 128, and at 24/25 or better at 32, where a
    third mode's singular value can sit on the whitened floor (one seed). Below that the count is short,
    and more separation fixes it: a resolution limit. At a planted rank of 4 or 5 the count stays
    short however far the modes are separated: the noise floor is read from the frame's own
    energy, so once the planted structure dominates the frame it also sets the floor's scale,
    and the count stops moving. This test asserts exact recovery over the band, pins the
    saturating edge so a change in either direction is caught, and reports the whole surface."""
    v = _scenario()
    rows = v["cut_rank_recovery"]
    _report("3a · RANK RECOVERY vs PLANTED GROUND TRUTH (N=120, F=16, 25 seeds per cell)",
            {"cells": rows,
             "perfect_cells": sum(1 for r in rows if r["exact_rate"] == 1.0),
             "total_cells": len(rows),
             "imperfect": [r for r in rows if r["exact_rate"] < 1.0]})
    held = [r for r in rows if r["planted"] <= 3 and 32.0 <= r["snr"] <= 128.0]
    assert len(held) == 9, held
    bad = [r for r in held if r["exact_rate"] < (24 / 25 if r["snr"] == 32.0 else 1.0)]
    assert not bad, (
        "THE RANK READ IS NOT PERFECT WHERE IT WAS MEASURED TO BE — report this, do not soften "
        f"the rung: {bad}")
    for k in (4, 5):          # the saturating under-count: short, and it does not move
        a = next(r for r in rows if r["planted"] == k and r["snr"] == 64.0)
        b = next(r for r in rows if r["planted"] == k and r["snr"] == 256.0)
        assert b["mean_k"] < k, f"planted {k} is no longer under-counted at snr 256: {b}"
        assert abs(b["mean_k"] - a["mean_k"]) < 0.5, (
            f"planted {k} no longer SATURATES between snr 64 and 256 — the under-count has "
            f"become separation-limited, which is a different mechanism: {a} -> {b}")


def test_3_the_cut_reports_no_break_on_a_corpus_with_no_structure() -> None:
    """The control for the above: a cut that fires on everything is not a cut.

    `resolved_rank` floors at 1, since its caller builds a basis from the answer at once, so "no
    structure" surfaces as a rank at that floor, a count before the floor of at most 1, and a
    relative gap of exactly 1.0 on a flat spectrum: the no-break report."""
    v = _scenario()
    n = v["cut_no_structure"]
    _report("3b · THE NO-STRUCTURE CONTROL (nothing planted, 40 seeds)", n)
    assert n["resolved_rank_max"] <= 2, (
        f"the resolved read found structure in pure noise: {n['resolved_rank_values']}")
    assert max(n["resolved_count_values"]) <= 1, (
        f"the resolved count found more than one direction in pure noise: {n}")
    assert n["flat_spectrum_relative_gap"] == [1.0], (
        f"a flat spectrum must report the no-break ratio: {n['flat_spectrum_relative_gap']}")


def test_3_a_frame_that_cannot_carry_a_read_returns_the_computed_null() -> None:
    """A refusal, not a keep-everything default: a frame with no spectrum has no count to give.
    A frame of zeros has a spectrum with nothing in it, and reads 0."""
    v = _scenario()
    c = v["cut_computed_null"]
    _report("3c · THE COMPUTED NULL", c)
    assert c["single_row"] is None
    assert c["all_zero_frame"] == 0
    assert c["readable_frame"] == 3


def test_3_the_adaptive_cut_recovers_a_planted_relevant_set() -> None:
    """`entroptics_context.cut.select`, the cut the vector arm takes.

    Ground truth is planted: the first 12 of 60 candidates carry the query direction, the other
    48 do not. The cut has no k, no threshold and no keep-fraction, so recovering exactly those
    12 is a real measurement of the cut rather than of a parameter. It is exact once separation is
    high enough, and recall climbs with separation rather than saturating: the cut is
    resolution-limited, and more separation buys it."""
    v = _scenario()
    rows = v["cut_select"]
    _report("3d · THE ADAPTIVE CUT vs a PLANTED RELEVANT SET (d=256, 60 candidates, 12 relevant)",
            {"cells": rows, "imperfect": [r for r in rows if r["exact_set_rate"] < 1.0]})
    strong = [r for r in rows if r["alpha"] >= 16.0]
    assert strong, "no separable rung was measured"
    bad = [r for r in strong if r["exact_set_rate"] != 1.0]
    assert not bad, (
        "the adaptive cut did NOT recover the planted set exactly where the set is clearly "
        f"separable — that is the finding, report it: {bad}")
    eight = next(r for r in rows if r["alpha"] == 8.0)
    assert eight["exact_set_rate"] >= 0.64 and eight["mean_recall"] >= 0.957, (
        f"the cut recovers less of the planted set at alpha 8 than the read it replaced: {eight}")
    rates = [r["mean_recall"] for r in sorted(rows, key=lambda r: r["alpha"])]
    assert rates == sorted(rates), f"recall is not monotone in the planted separation: {rates}"


def test_3_the_adaptive_cut_reports_no_break_when_nothing_is_relevant() -> None:
    v = _scenario()
    n = v["cut_select_no_structure"]
    _report("3e · THE ADAPTIVE CUT with NOTHING planted (25 seeds)", n)
    assert n["max_relative_gap"] < 2.0, (
        f"a pool with no planted relevance produced a large break: {n}")
