# OpenBLAS sizes its thread pool once, at library load. `mantle/__init__.py` sets this
# environment variable, and every test module here that uses numpy imports mantle first,
# so the pin is already in effect by the time numpy loads. Setting it again at the top of
# this file keeps that guarantee independent of import order elsewhere in the suite.
import os as _os
import time as _time

_os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# The authority ledger sends every change to reach to Origin, and `ORIGIN_URI` always has a value,
# so an app started by a test would otherwise send them to whatever answers there. A test that is
# about the ledger installs it itself (`tests/test_reach_changes_go_to_origin.py`).
_os.environ.setdefault("MANTLE_AUTHORITY_LEDGER", "off")
# The operator's shell may export a real mail sender (`EMAIL_PROVIDER=gmail`, its address and
# credentials). None of it reaches this run or a process it starts; a send that still selects a real
# provider raises (`email_service.refuse_a_real_provider_under_test`).
for _name in ("EMAIL_PROVIDER", "PLATFORM_EMAIL_ADDRESS", "GMAIL_OAUTH_CLIENT_ID",
              "GMAIL_OAUTH_CLIENT_SECRET", "GMAIL_OAUTH_REFRESH_TOKEN"):
    _os.environ.pop(_name, None)
_os.environ.pop("MANTLE_SERVER_LOCK", None)
_os.environ.pop("MANTLE_SERVER_LOCK_PARENT", None)
del _os

import itertools
import uuid

import sys

import pytest
from typing import AsyncGenerator
from httpx import AsyncClient
from httpx._transports.asgi import ASGITransport

import bcrypt as _bcrypt
import mantle.config as _cfg
from mantle.entities.person import Person
from mantle.services.bootstrap_types import (
    ALL_PLATFORM_COLLECTION_SLUGS,
    AUTHORITY_ARTIFACT_SLUG,
    HOST_ARTIFACT_SLUG,
    AGENCY_ARTIFACT_SLUG,
    AGENT_ARTIFACT_SLUG_PREFIX,
    PLATFORM_AGENT_SLUGS,
)
from mantle.services.platform_topology import register_id
from mantle.services.dependencies import (
    get_auth,
    get_person,
    get_end_user_claims,
    AuthContext,
)
from mantle.services.dependencies import get_store_db
from mantle.main import app
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Fast crypto: reduce bcrypt cost and PBKDF2 iterations so tests don't spend
# seconds on real key-stretching.  Applied before any test module imports.
# ---------------------------------------------------------------------------
_orig_gensalt = _bcrypt.gensalt
_bcrypt.gensalt = lambda rounds=4, prefix=b"2b": _orig_gensalt(rounds=4, prefix=prefix)
_cfg.PASSWORD_PBKDF2_ITERS = 1000

#: Names the per-test keyset directories under `_test_keys_base`. A counter rather than a random
#: name so the entries stay short and strictly increasing.
_keyset_seq = itertools.count()

_TEST_PLATFORM_IDS: dict[str, str] = {}

def _ensure_platform_registry():
    """Populate the platform topology registry with stable test UUIDs."""
    if not _TEST_PLATFORM_IDS:
        for slug in ALL_PLATFORM_COLLECTION_SLUGS:
            _TEST_PLATFORM_IDS[slug] = str(uuid.uuid4())
        for slug in [AUTHORITY_ARTIFACT_SLUG, HOST_ARTIFACT_SLUG, AGENCY_ARTIFACT_SLUG]:
            _TEST_PLATFORM_IDS[slug] = str(uuid.uuid4())
        for agent_slug in PLATFORM_AGENT_SLUGS:
            _TEST_PLATFORM_IDS[f"{AGENT_ARTIFACT_SLUG_PREFIX}{agent_slug}"] = str(uuid.uuid4())
    for slug, uid in _TEST_PLATFORM_IDS.items():
        register_id(slug, uid)

@pytest.fixture(autouse=True)
def _seed_platform_registry():
    """Ensure platform topology registry is populated before every test."""
    _ensure_platform_registry()


@pytest.fixture(autouse=True)
def _no_core_left_open():
    """Each test starts with no core open and leaves none: a core one test opens at the shared path
    would otherwise take the grant mirror's writes (`core.grants`) in the tests after it."""
    from mantle.core import router as core_router
    held = core_router._core
    yield
    core_router._core = held


@pytest.fixture(autouse=True)
def _no_body_held_back():
    """Each test reads bodies with nothing held back from an earlier one (`doc_boundary._unopened`):
    a store one test could not open is not the store the next test reads."""
    from mantle.db import doc_boundary
    doc_boundary._unopened.clear()


@pytest.fixture(autouse=True)
def _no_inbox_made_unasked(monkeypatch):
    """The core makes a person's Inbox on their first request (`core.router.with_inbox`). Tests of
    anything else list exactly what they made, so it is off here; the test of the Inbox itself
    turns it back on."""
    from mantle.core import router as core_router
    monkeypatch.setattr(core_router, "with_inbox", lambda core, person: None)


@pytest.fixture(autouse=True)
def _reset_acting_principal():
    """Clear the acting-principal contextvar around every test.

    Key issuance requires an authenticated acting principal (see
    ``services.acting_principal``). Tests declare one by building a KeyRequest via
    ``tests.helpers``, which sets the contextvar — and pytest runs tests in one
    thread, so without this reset that identity would persist into the NEXT test.

    That would be quietly corrosive: a test asserting a refusal could pass or fail
    depending on which test ran before it, and the fail-closed default — no
    principal means no key — would stop being what a fresh test actually starts
    from. Reset on the way in and out so neither ordering nor a raising test can
    leave an identity behind.
    """
    from mantle.services.acting_principal import _acting

    token = _acting.set(None)
    try:
        yield
    finally:
        _acting.reset(token)


@pytest.fixture(autouse=True, scope="session")
def _init_test_encryption_key():
    """Initialize the platform KEK with a test value, so the key oracle and the
    encrypted platform settings both have one in tests."""
    from cryptography.fernet import Fernet
    import prism.trust.key_manager as _km
    _km._encryption_key = Fernet.generate_key().decode()


@pytest.fixture(autouse=True, scope="session")
def _init_test_jwt_keys():
    """
    Generate an in-memory RSA key pair so create_jwt_token / verify_token work
    in tests without key files on disk.  Mirrors what the init container does at
    runtime so tests never need to call init_jwt_keys directly.
    """
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.hazmat.primitives import serialization
    import prism.trust.key_manager as _km

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    _km._private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()
    _km._public_key_pem = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    _km._key_id = "test"


@pytest.fixture(autouse=True, scope="session")
def _a_server_lock_of_this_test_process():
    """Each test process holds its own server lock: an app a test starts takes it for the life of
    the process, and parallel workers beside one default store would refuse each other's start.
    Only this process's lookup moves; a store a test starts in a subprocess keeps its lock beside
    its own lattice. A test about the lock passes its path or sets `MANTLE_SERVER_LOCK_PATH`."""
    import os
    import tempfile

    from mantle.services import server_lock

    beside_the_lattice = server_lock.default_path
    mine = os.path.join(tempfile.gettempdir(), "mantle-test-%d.server.lock" % os.getpid())

    def default_path() -> str:
        if (os.getenv(server_lock.PATH_SETTING) or "").strip():
            return beside_the_lattice()
        return mine

    server_lock.default_path = default_path
    yield
    server_lock.default_path = beside_the_lattice


@pytest.fixture(scope="session")
def _test_trust_keys():
    """Generate origin/mantle/peer keypairs once per test session (expensive)."""
    from cryptography.hazmat.primitives.asymmetric import rsa
    return {
        name: rsa.generate_private_key(public_exponent=65537, key_size=2048)
        for name in ("origin", "mantle", "peer")
    }


@pytest.fixture(scope="session")
def _test_keys_base(tmp_path_factory):
    """A CLEAN parent directory for the per-test ``KEYS_DIR`` below.

    The keyset directory itself stays per-test — same isolation as before, nothing is shared —
    but it is created HERE rather than in the system temp directory, and this is a performance
    fix worth ~500x on Windows.

    ``tempfile.mkdtemp`` puts its directory in ``%TEMP%``, and the fixture below never removed
    it, so every suite run leaked one directory per test (~3000) into a directory shared with
    every other program on the machine. On NTFS the cost of creating an entry grows with the
    number of entries already present — 8.3 short-name generation has to scan for a free alias
    among same-prefixed siblings — so the leak made the NEXT run slower, and the run after that
    slower again. Measured on this machine once the leak had accumulated: ``mkdtemp`` in
    ``%TEMP%`` cost 0.345s and the first ``write_text`` into the result another 0.158s, against
    0.0007s for the same call in an empty parent.

    ``tmp_path_factory`` is pytest's own base, which pytest reaps (it keeps the last three
    sessions), and the fixture below removes each keyset on teardown, so this parent holds about
    one entry at a time and entry creation stays flat for the life of the suite.
    """
    return tmp_path_factory.mktemp("keysets")


@pytest.fixture(autouse=True)
def _install_test_service_identity_and_authority(_test_trust_keys, _test_keys_base):
    """Phase C: install in-memory service identity (`mantle`) + authority manifest
    before every test. Function-scoped because individual test files
    (test_service_identity, test_authority_trust) reset module state to
    exercise their own setup paths — this fixture restores the canonical
    test identity afterwards.
    """
    import base64
    from prism.trust import service_identity, authority_trust

    def _b64url(b: bytes) -> str:
        return base64.urlsafe_b64encode(b).rstrip(b"=").decode()

    def _public_jwk(public_key, kid: str) -> dict:
        nums = public_key.public_numbers()
        n = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
        e = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
        return {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
                "n": _b64url(n), "e": _b64url(e)}

    keys = _test_trust_keys

    service_identity.reset_service_identity_for_tests()
    service_identity._loaded = service_identity.ServiceIdentity(
        name="mantle", kid="mantle-1", private_key=keys["mantle"]
    )

    authority_trust.reset_authority_manifest_for_tests()
    raw = {
        "artifact_id": "test-authority",
        "content_type": "application/vnd.agience.authority+json",
        "schema_version": 1,
        "issuer": "https://platform.test",
        "trust_anchors": {
            name: {"uri": f"http://{name}:8080",
                   "jwks": {"keys": [_public_jwk(keys[name].public_key(), f"{name}-1")]}}
            for name in ("origin", "mantle", "peer")
        },
        "bootstrap_token_hash": None,
    }
    authority_trust._manifest = authority_trust.AuthorityManifest(
        issuer=raw["issuer"],
        trust_anchors=raw["trust_anchors"],
        bootstrap_token_hash=raw["bootstrap_token_hash"],
        artifact_id=raw["artifact_id"],
        raw=raw,
    )

    # Mantle's token verification is decoupled from the trust library — its
    # OidcVerifier reads the authority manifest FILE itself. Write the same test
    # manifest to a temp KEYS_DIR so the verifier resolves the test anchors, and
    # reset the verifier singleton so it reloads them.
    import json as _json
    import os as _os
    import shutil as _shutil
    from pathlib import Path as _P
    # A fresh, empty directory per test — unchanged in kind from the `mkdtemp` this replaces —
    # but parented on `_test_keys_base` and removed again below, so it costs milliseconds and
    # leaves nothing behind. The name is a short counter rather than a random hex string because
    # both stay unique here and the short one gives NTFS nothing to disambiguate.
    keys_dir = _test_keys_base / str(next(_keyset_seq))
    keys_dir.mkdir()
    keys_dir = str(keys_dir)
    _os.environ["KEYS_DIR"] = keys_dir
    (_P(keys_dir) / "authority.manifest.json").write_text(_json.dumps(raw))
    # Mantle's outbound signer (services.peer_signing) reads its OWN key + instance
    # namespace from the keyset files — write the test ones so signing works.
    from cryptography.hazmat.primitives import serialization as _ser
    (_P(keys_dir) / "mantle.private.pem").write_text(
        keys["mantle"].private_bytes(
            _ser.Encoding.PEM, _ser.PrivateFormat.TraditionalOpenSSL, _ser.NoEncryption()).decode())
    (_P(keys_dir) / "mantle.private.pem").chmod(0o600)   # the server refuses a readable key
    (_P(keys_dir) / "instance.uuid").write_text("11111111-1111-4111-8111-111111111111")
    try:
        from mantle.services.oidc import reset_oidc_verifier
        reset_oidc_verifier()
        import mantle.services.peer_signing as _ps
        _ps._priv_pem = None
    except Exception:
        pass
    yield
    # Removed so the parent stays empty and entry creation stays O(1) — see `_test_keys_base`.
    # `ignore_errors` because a test may still hold an open handle to a file in here, and on
    # Windows that refuses the unlink; a directory left behind costs the next run nothing more
    # than the one entry it occupies.
    _shutil.rmtree(keys_dir, ignore_errors=True)

@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

@pytest.fixture(autouse=True)
def override_dependencies():
    def _unified_auth():
        return AuthContext(
            principal_id="user-123",
            principal_type="user",
            user_id="user-123",
        )

    def _person():
        return Person(
            id="user-123",
            email="test@example.com",
            name="Test User",
            picture="https://example.com/avatar.png",
        )

    def _user_claims():
        return {"sub": "user-123", "client_id": "agience-frontend"}

    def _store_db():
        yield MagicMock()

    app.dependency_overrides[get_auth] = _unified_auth
    app.dependency_overrides[get_person] = _person
    app.dependency_overrides[get_end_user_claims] = _user_claims
    app.dependency_overrides[get_store_db] = _store_db
    # Each test's store is new, so no account is made in it yet (`account_made`).
    from mantle.services.seed_provisioning import user_provisioning
    user_provisioning._made.clear()

    yield
    app.dependency_overrides.clear()

#: The platform types whose context is configuration, as Crystal's definitions declare them.
READABLE_TYPES = {ct: {"content_type": ct, "readable_context": True} for ct in (
    "application/vnd.agience.issuer+json",
    "application/vnd.agience.anchor+json",
    "application/vnd.agience.crosswalk+json",
    "application/vnd.agience.subscription+json",
)}

#: The types whose artifacts release a secret, each naming the persona that uses it, as the
#: personas publish them.
SECRET_CARD_TYPES = {ct: {"content_type": ct, "secrets_used_by": persona} for ct, persona in (
    ("application/vnd.agience.llm-connection+json", "lumen"),
    ("application/vnd.agience.authorizer+json", "iris"),
    ("application/vnd.agience.mcp-server+json", "iris"),
)}


@pytest.fixture(autouse=True)
def _no_published_types():
    """A test starts with only the platform types above published, so every other type reads
    the default offer."""
    from mantle.services import type_offers
    type_offers.set_definitions({**READABLE_TYPES, **SECRET_CARD_TYPES})
    yield
    type_offers.set_definitions({})


@pytest.fixture(autouse=True)
def _reset_indexed_geometry():
    """A test starts from a store that has never been indexed under any AnchorSet.

    `anchors.store` records the fingerprint of the set a cell write happens under, and refuses a
    later set that names a different space. One deployment has one coordinate system, so that
    record is durable by design — but the suite swaps toy AnchorSets of different widths through
    one session lattice, which is a sequence no deployment performs. Clearing the record around
    each test keeps the gate answering about the test in front of it.
    """
    def _clear():
        try:
            from mantle.db import identity_backend as identity_store
            from mantle.search.anchors.store import _GEOMETRY_KEY
            from mantle.services.dependencies import get_store_db
            db_gen = get_store_db()
            db = next(db_gen)
            try:
                identity_store.delete_platform_setting(db, _GEOMETRY_KEY)
            finally:
                try:
                    next(db_gen)
                except StopIteration:
                    pass
        except Exception:
            pass
    _clear()
    yield
    _clear()


# ---------------------------------------------------------------------------
# Standalone-Mantle collection guards
#
# Mantle is a pure database layer. Two classes of inherited tests don't apply to
# the standalone build; rather than edit or delete each file, they are quarantined
# here so the suite stays collectable and green, with the reason documented in one
# place.
#
# (1) dead machinery — tests importing modules that no longer exist in this package.
#     They error on import and cannot pass in Mantle; the gateway (agience-prism-py)
#     owns and tests that behavior now (agience-prism-py/tests).
#
# (2) seed/type tree — tests that load `package/seeds` or `package/types`, which
#     belong to the application/Origin and are absent from standalone Mantle.
#     Skipped when the tree is absent; they run unchanged if it is mounted.
# ---------------------------------------------------------------------------
from pathlib import Path as _Path  # noqa: E402

# `collect_ignore` hides a file from collection entirely: an ignored file is
# reported as neither run nor skipped, so an entry whose stated reason stops
# holding goes unnoticed until something checks it directly.
# `test_collect_ignore_entries_are_honest` enforces that every entry here is
# genuinely uncollectable rather than merely inconvenient.
collect_ignore: list = []

#: Entries expected to be uncollectable (import-time dead). Anything else in
#: `collect_ignore` must be justified as collect-but-fail, and nothing may be
#: ignored while passing — see the enforcing test.
_IGNORE_UNCOLLECTABLE: set = set()

# The seeds/types package tree is split across repos: seeds live at
# `agience-observe/package/seeds`; types live at `agience-crystal/src/crystal/types`, with
# a vendored copy at `agience-chorus/src/astra/web/vendor/package/types`.
# `_package_root` is the one place that resolves both locations, so the gate here
# and the tests below it agree on where the tree lives.
#
#     MANTLE_PACKAGE_ROOT=<workspace>/agience-observe/package python -m pytest -q tests
#
# points the gate at the observe package tree. Because that root holds seeds but not
# types, the seed-dependent tests run and the type-dependent ones still skip —
# reviving the type-dependent tests needs `_package_root` to resolve a second,
# separate root for `types/`.
from ._package_root import have_tree as _have_tree  # noqa: E402
from ._package_root import package_root as _package_root  # noqa: E402

_PKG_ROOT = _package_root()
_TREE_DEPENDENT = {
    "test_seed_exporter.py",
    "test_seed_platform_tree.py",
    "test_types_service.py",
    "test_user_provisioning.py",
    "test_seed_drift.py",                      # asserts seed files match manifest/persona lists
}

#: A roster of bare filenames matched against `item.fspath.name`, so a renamed file drops out of the
#: gate without anything failing — the marker simply stops being applied, and on a machine with the
#: tree mounted nothing looks different at all. Checked here, at collection, where a stale name is
#: an immediate loud error rather than a skip that quietly stops happening.
_TREE_DEPENDENT_MISSING = sorted(
    name for name in _TREE_DEPENDENT if not (_Path(__file__).parent / name).is_file()
)
assert not _TREE_DEPENDENT_MISSING, (
    "_TREE_DEPENDENT names test files that are not in tests/: %r — the skip gate silently stops "
    "covering a file it names by hand, so retarget the entry rather than deleting it."
    % _TREE_DEPENDENT_MISSING
)


# (3) The `/artifacts/{id}/op/{op}` dispatch route lives in the gateway
#     (agience-prism-py), not in Mantle. `db/test_op_dispatch_route_is_gone.py`
#     asserts the route stays absent from Mantle's own routes.


def pytest_collection_modifyitems(config, items):
    """Quarantine inherited tests that don't apply to standalone Mantle."""
    # (2) Seed/type-tree tests — only when that tree isn't present.
    # `_package_root.have_tree` is the one place that answers this, so the gate
    # and the tree-dependent tests always agree on whether the tree is mounted.
    if _have_tree():
        return
    skip = pytest.mark.skip(
        reason="requires a package root holding BOTH seeds/ and types/ — the tree is SPLIT: "
               "seeds at agience-observe/package/seeds, types at agience-crystal/src/crystal/types. "
               "NOT in agience-origin. See the note above."
    )
    for item in items:
        if _Path(str(item.fspath)).name in _TREE_DEPENDENT:
            item.add_marker(skip)


# ── the source-race re-verify ────────────────────────────────────────────────────────────────────
# 42 test files in this suite `ast.parse` source off disk, 4 of them across into sibling repos,
# and seven interactive sessions edit this workspace while a 6-9 minute run is in flight. Four full
# runs gave failure sets of 2 / 4 / 0 / 9, largely disjoint, all passing in isolation; two were
# traced to the minute to another session rewriting the exact file being parsed.
#
# Re-verify, not retry: a failed test is rerun once, and only
# when a source file was written while that test ran. When the tree is quiet nothing is rerun, so a
# genuinely flaky test still fails and stays visible — which is the whole difference between this
# and a blanket retry, and the reason a retry in a gate is a thing to add deliberately.
#
# Both outcomes are reported at the end of the run: a rescue is a line with a number attached, so
# the question *"is this race worth more effort"* becomes measurable instead of anecdotal.
from . import source_race as _race  # noqa: E402


def pytest_sessionstart(session):
    _race.mark_suite_start()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """Owns the protocol, it does not wrap it — and the difference is the whole mechanism.

    The wrapper version ran the protocol, saw the failure, reran, and logged the passing reports.
    The run still ended `1 failed, 1 passed` and exited 1: by the time a wrapper resumes, the
    first failure has already been reported, and nothing can un-report it. The rescue printed and
    changed nothing — a mechanism that announces a result it did not produce.

    Running both attempts with `log=False` and reporting only the outcome that stands is what makes
    the rescue real. `logstart`/`logfinish` are emitted by hand because taking over the protocol
    means taking over the whole of it.
    """
    from _pytest.runner import runtestprotocol

    item.ihook.pytest_runtest_logstart(nodeid=item.nodeid, location=item.location)
    fds_before = _fds.count() if _FDS_WATCHED else 0
    started = _time.time()
    reports = runtestprotocol(item, nextitem=nextitem, log=False)

    if any(r.failed for r in reports):
        moved = _race.the_tree_moved_during(started)
        if moved:
            # The tree moved while this test ran, so its failure may be a parse of a file that was
            # being rewritten. Ask once more, against what is on disk now.
            second = runtestprotocol(item, nextitem=nextitem, log=False)
            if any(r.failed for r in second):
                _race.CONFIRMED.append((item.nodeid, len(moved)))
            else:
                _race.RESCUES.append((item.nodeid, len(moved)))
            reports = second

    if _FDS_WATCHED:
        _fds.record(item.nodeid, fds_before, _fds.count())
    for r in reports:
        item.ihook.pytest_runtest_logreport(report=r)
    item.ihook.pytest_runtest_logfinish(nodeid=item.nodeid, location=item.location)
    return True


# ── background mints end with their test ─────────────────────────────────────────────────────────
# Creating a collection mints its key on a background thread (`content_crypto.mint_holder_key`).
# Left running past its test, that thread reads a store the test has already let go of, and a
# SQLite statement on a released store can take the whole worker down with a segfault rather than
# fail one test (xdist: "worker 'gw0' crashed"). So every test's mints are joined right after its
# body, before its fixtures are torn down.
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    yield
    # A test may stand a fake in for the module; only the real one has mints to wait for.
    wait = getattr(sys.modules.get("mantle.services.content_crypto"), "wait_minted", None)
    if callable(wait):
        wait(30.0)


# ── the open-descriptor check ────────────────────────────────────────────────────────────────────
# A test that leaves a store, a log or a socket open runs its process towards the descriptor limit,
# and the tests at the tail then fail with "Too many open files". `fd_watch` counts the descriptors
# around each test and fails the process that ends past its baseline, naming the tests that grew.
from . import fd_watch as _fds  # noqa: E402

_FDS_WATCHED = _fds.available()


@pytest.fixture(autouse=True)
def _no_descriptor_leaks():
    """Fails the test at whose end its process first holds more than `fd_watch.LIMIT` open
    descriptors past its baseline, once per process, so the report is written before the process
    reaches its descriptor limit and every later test with it."""
    yield
    if _FDS_WATCHED:
        report = _fds.verdict(_OPENED)
        if report:
            pytest.fail(report, pytrace=False)


def _track_opened(cls):
    """Record every instance of `cls` in `_OPENED`, so the test that opened it can close it."""
    init = cls.__init__

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        _OPENED.add(self)

    cls.__init__ = __init__


import functools  # noqa: E402
import weakref  # noqa: E402

from mantle.db.seq import LatticeConn as _LatticeConn  # noqa: E402
from mantle.search.mantle.sse.sqlite_stores import SqlitePostingStore as _PostingStore  # noqa: E402

#: Every live store file: a lattice store or a local search index. Weak, so a dropped store leaves.
_OPENED: "weakref.WeakSet" = weakref.WeakSet()
_track_opened(_LatticeConn)
_track_opened(_PostingStore)


@pytest.fixture(autouse=True)
def _close_the_stores_a_test_opened(_no_descriptor_leaks):
    """Close every live store file that holds a connection, in every thread, when a test ends.

    Fixtures open a store on a temporary path and drop it, but a store keeps one connection per
    thread and the server's worker threads outlive the test, so the connections stay open until the
    process ends. A store an earlier test built can also be reopened by a later one through a cache
    that still holds it, so the check covers every live store, not only those built in this test.
    Closing is safe for a store something still holds: its next use opens a new connection.

    It asks for `_no_descriptor_leaks` so that it closes before the count is taken: pytest orders
    autouse fixtures by name, not by where they are defined. All of a file's connections have to
    close for its descriptors to go: while one connection to a file is open, SQLite keeps the
    descriptors of the closed ones, because closing them would drop the open one's locks."""
    yield
    for store in list(_OPENED):
        if str(getattr(store, "path", "")).startswith(":memory:"):
            continue
        if len(store._opened):
            store.close()


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    """The number that decides whether this is worth keeping. Silence here would make a rescue
    indistinguishable from a test that simply passed, which is the failure mode of every retry."""
    if _race.RESCUES:
        terminalreporter.write_sep("-", "source-race re-verify")
        for nodeid, n in _race.RESCUES:
            terminalreporter.write_line(
                "RESCUED  %s — failed, %d source file(s) changed while it ran, passed on re-verify"
                % (nodeid, n))
    if _race.CONFIRMED:
        terminalreporter.write_sep("-", "source-race re-verify (failed twice)")
        for nodeid, n in _race.CONFIRMED:
            terminalreporter.write_line(
                "CONFIRMED  %s — %d source file(s) changed while it ran, and it failed again"
                % (nodeid, n))




@pytest.fixture(autouse=True)
def _content_tier_for_unit_tests(request, monkeypatch):
    """A working content store for the artifact write path, so a write with content can store it.

    Artifact bytes live in the CAS: `workspace_service._store_content_in_s3` puts them there and
    returns the `cas/<sha256>` address, and `db/doc_boundary` keeps the body out of the document
    and hydrates it back on read. A create or update carrying content therefore needs a content
    store and an acting principal to seal the envelope for — which unit tests built on MagicMock
    do not have. Before this, the failure was swallowed and the bytes stayed inline, so those
    tests passed over a write that silently did nothing.

    Patched at the artifact write path rather than at `content_service`. Patching the service
    globally reaches every test that exercises the real content routes — the upload path, the
    deferred mirror record, the tier itself — and replaces the thing under test. This substitutes
    only the step the artifact write makes, and addresses the bytes exactly as the real one does
    so an assertion on the ref sees a genuine content address.

    Tests that exercise `_store_content_in_s3` itself opt out with
    ``@pytest.mark.real_content_store``.
    """
    if request.node.get_closest_marker("real_content_store"):
        return
    import hashlib

    from mantle.services import workspace_service

    def _addressed(artifact_id, content, context_str, owner_id=None, collection_id=None,
                   creator_id=None):
        key = workspace_service._safe_content_key(
            _loads_or_empty(context_str), artifact_id)
        ref = ("cas/" + hashlib.sha256(content.encode("utf-8")).hexdigest()) if owner_id else None
        return key, content, ref

    def _loads_or_empty(raw):
        import json as _json
        try:
            parsed = _json.loads(raw) if raw else {}
            return parsed if isinstance(parsed, dict) else {}
        except (TypeError, ValueError):
            return {}

    monkeypatch.setattr(workspace_service, "_store_content_in_s3", _addressed)


@pytest.fixture
def content_keys(monkeypatch):
    """A deterministic content master key per principal, so a test can write sealed fields without
    standing up the key oracle and its grant ledger (`real_node` does the same for a whole node).

    Opt-in, never autouse: a production path that writes with no acting principal must still fail
    closed in every test that does not ask for this. 2026-10-29, sealing everything: a fixture that
    creates a named collection needs a key, which a title-only seal never asked it for.
    """
    import hashlib

    from mantle.services import content_crypto
    real_encrypt, real_decrypt = content_crypto.encrypt_content, content_crypto.decrypt_content

    def _provider(principal_id: str) -> bytes:
        return hashlib.sha256(("master:" + principal_id).encode("utf-8")).digest()

    monkeypatch.setattr(content_crypto, "encrypt_content",
                        lambda pid, pt, **kw: real_encrypt(pid, pt, master_key_provider=_provider, **kw))
    monkeypatch.setattr(content_crypto, "decrypt_content",
                        lambda pid, blob, **kw: real_decrypt(pid, blob, master_key_provider=_provider, **kw))


@pytest.fixture(autouse=True)
def _no_authority_ledger_leaks():
    """The journal's authority is process state; one a test installs ends with that test."""
    from mantle.db import reach_journal

    yield
    reach_journal.uninstall()


from mantle.db import backend as _backend  # noqa: E402

#: The names `db.backend` defines itself; every other name it hands through to `db.lattice_api`.
_BACKEND_OWN = frozenset(vars(_backend))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """A delegated `db.backend` name a test patches ends with that test.

    `monkeypatch.setattr(backend, name, ...)` on a name `backend` hands through to `lattice_api`
    saves what the delegation returned and, on undo, writes it into `backend` itself: from then on
    `backend` keeps that value, a stand-in included, and no longer follows `lattice_api`. Dropping
    every such name after all fixtures are torn down restores the delegation."""
    yield
    for name in set(vars(_backend)) - _BACKEND_OWN:
        delattr(_backend, name)


@pytest.fixture(autouse=True)
def _restore_reloaded_modules():
    """Put `mantle.config`, `mantle.main` and the browse page back exactly as they were before the
    test. Tests reload them under a controlled environment, and `monkeypatch` restores the
    environment but not the modules built from it.

    A module left reloaded breaks later tests on the same worker: a new `mantle.main` builds a new
    `app` that the `client` fixture never calls, and a new `mantle.config` carries the issuer of the
    test's environment, so a token minted at import time fails its audience check. A second reload
    would build yet another set of objects, so the namespaces are snapshotted and restored, which
    keeps every object's identity."""
    import mantle.main as main
    import mantle.ui.browse_page as bp
    saved = {m: dict(m.__dict__) for m in (_cfg, main, bp)}
    yield
    for m, ns in saved.items():
        m.__dict__.clear()
        m.__dict__.update(ns)
