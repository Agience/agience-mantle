"""The Mantle ASGI application — the whole HTTP surface of the lattice, in one FastAPI app.

Mantle is the database layer: an encrypted-by-default artifact store where authorization *is*
the encryption. This module owns the process, not the domain. It boots key material and the
store, mounts the routers, installs the middleware, and serves the handful of routes that
belong to the service itself rather than to any router — `/`, `/auth/callback`, `/status`,
`/version`, `/.well-known/oauth-protected-resource`, and `/docs` + `/openapi.json`, which are
always served because the schema is the API's contract and every route behind it enforces its
own authorization.

Lifespan — the order is the contract
------------------------------------
Each step needs what the step before it produced, which is why they are numbered in the source
and why none of them may be reordered casually.

``load_env``
    Mantle's own ``.env``, defaults only: the environment already set wins.
Phase 0 — key material
    ``init_encryption_key`` / ``init_nonce_secret`` from the trust floor,
    then ``peer_signing.init()``. Fatal on failure: nothing below can run without keys.
Phase 1.5 — bootstrap settings
    ``config.load_bootstrap_settings()`` reads what the key files carry, then the edge S3
    clients are rebuilt from it.
Phase 2 — the store, then settings
    ``init_store()`` opens the lattice; platform settings load out of it and are injected back
    into ``config`` as a provider, so the settings surface is complete before any request. Edge
    clients are rebuilt a second time against the DB-supplied ``CONTENT_URI`` and the content
    bucket is ensured; the log level is reapplied from the DB value.
Phase 3 — setup
    Origin owns the setup wizard and its token (``KEYS_DIR/setup.token``); Mantle leaves both
    alone. A single-host install shares one ``KEYS_DIR``, and Origin needs the token until setup
    completes.
Phase 4 — platform identity, trust, workers
    Platform singleton ids are pre-resolved (fatal on failure); trusted-issuer artifacts are
    seeded and loaded into the token verifier (non-fatal — the authority manifest is the
    fallback); the index worker starts; the event bus is given the loop, its durable log and any
    configured back-plane, and refuses a multi-worker boot without one; the issuer watcher and background search initialization are launched as tasks.

Shutdown reverses it: the watcher and search tasks are cancelled, the index worker drains,
and search shuts down. Boot is the only path into Phase 4 — Origin owns the setup
wizard, so there is no post-setup callback that re-enters it here.

Registration
------------
Everything below the ``lifespan`` definition is wiring, in source order: the ``FastAPI`` app,
then the ``HTTPException`` and unhandled-exception handlers (which also attach the RFC 9728
``WWW-Authenticate`` challenge to every 401), CORS, security headers, the per-client rate
limiter, and then the routers — ``artifacts``, ``events``,
``grants``, ``system``, ``mcp``, and, added 2026-08-23, ``oci`` (``/v2``) and ``git`` (``/git``).
Those seven are the whole mounted surface; ``tests/test_every_router_is_mounted.py`` holds it that
way, and ``tests/test_route_reshape.py`` pins the paths.

The last two are the **sovereign code plane**: the node serving what it runs. ``/v2`` is an OCI
registry over the CAS the store already is — "the registry IS the lattice", read-only and by digest,
which is what ``deploy/release.sh`` stage 4 ingests into. ``/git`` serves the INSTRUMENTS (prism,
crystal, mantle) read-only over smart HTTP, and is **off unless ``MANTLE_GIT_ROOT`` is set**.
Neither offers a write surface; push and image upload are separate acts with their own
authorization, and each router says so where a route would otherwise have been.
"""

import os

# No `sys.path` manipulation here, and that is the point of the next paragraph.
# Launched as `PYTHONPATH=<src> uvicorn mantle.main:app`. Every import in this package is
# package-qualified (`mantle.routers`, `mantle.services`), so there is exactly one path by which
# any module resolves — with both `<src>` and `<src>/mantle` on the path, the same module would
# import as two distinct objects, and `except SomeError` would silently stop matching across the
# seam because the two classes are not the same class. The wheel and the running service are the
# same artifact.
from datetime import datetime, timezone
import asyncio
import hashlib
import ipaddress
import json
import logging
import time
from collections import OrderedDict, deque  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

from fastapi import FastAPI, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from starlette.requests import HTTPConnection  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse  # noqa: E402

from mantle.db.backend import init_store, check_store_health  # noqa: E402  (lattice-backed store)
from mantle.events import event_backplane
from mantle.search.init_search import init_search, reindex_in_background, shutdown_search  # noqa: E402
from mantle.search.ingest.index_queue import start_worker as start_index_worker, stop_worker as stop_index_worker  # noqa: E402
from mantle.routers.artifacts_router import router as artifacts_router  # noqa: E402
from mantle.routers.events_router import router as events_router  # noqa: E402
from mantle.routers.grants_router import router as grants_router  # noqa: E402
from mantle.routers.held_reach_router import router as held_reach_router  # noqa: E402
from mantle.routers.system_router import router as system_router  # noqa: E402
from mantle.routers.type_definitions_router import router as type_definitions_router  # noqa: E402
from mantle.routers.operator_definitions_router import router as operator_definitions_router  # noqa: E402
from mantle.routers.mcp_router import mcp_router  # noqa: E402
from mantle.routers.credentials_router import router as credentials_router  # noqa: E402
from mantle.routers.device_seal_router import router as device_seal_router  # noqa: E402
from mantle.routers.custody_router import router as custody_router  # noqa: E402
from mantle.routers.push_router import router as push_router  # noqa: E402
from mantle.routers.home_enrol_router import plane_router as home_plane_router  # noqa: E402
from mantle.routers.home_enrol_router import router as home_enrol_router  # noqa: E402
from mantle.routers.oci_router import router as oci_router  # noqa: E402
from mantle.routers.git_router import router as git_router  # noqa: E402
from mantle.core.router import router as core_router  # noqa: E402
# beacon_router, internal_personas_router, and stream_router are not mounted here — they are not
# database-layer surface; they belong to Agience/Origin or the persona services.
# events_router is the outbound data-change stream (WS /events).
from mantle.ui import browse_page as _browse_page  # noqa: E402
from mantle import config  # noqa: E402
from mantle.system.logging_utils import build_log_config, configure_logging  # noqa: E402

# ----------------------------
# Logging setup — uses hardcoded defaults until config loads from the database in Phase 2 below.
# ----------------------------
debug_level_map = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
# Apply the shared logging config in-process so timestamps land on uvicorn's
# own startup + access lines regardless of the --log-config CLI flag.
configure_logging()
logger = logging.getLogger("agience.api")

logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("httpcore").setLevel(logging.ERROR)


# No access-log filter for the MCP surface: `routers/mcp_router` speaks JSON-RPC over
# Streamable HTTP directly, so no SDK logger (`mcp.server.*`) exists in this process to filter.
# `/events` is a WebSocket — one accept line per connection, not a per-message log.
logging.getLogger("urllib3").setLevel(logging.ERROR)
logging.getLogger("httpx._client").setLevel(logging.ERROR)

# ----------------------------
# Build Info
# ----------------------------
BUILD_INFO_PATH = os.getenv("BUILD_INFO_PATH", "/app/build_info.json")

def _parse_components(raw: str) -> dict:
    """`"a=sha,b=sha"` -> `{"a": "sha", "b": "sha"}`. Never raises.

    A build ARG is a string, so the revision set arrives flat and is widened here — once, in the one
    place that reads the stamp. Malformed pairs are DROPPED rather than guessed at: a component this
    node cannot name a revision for must be absent from the attestation, because a wrong sha is
    worse than a missing one. An unstamped older image yields `{}`, which the source offer reports
    as "this build did not say" rather than as "there is nothing in it".
    """
    out = {}
    for pair in (raw or "").split(","):
        pair = pair.strip()
        if not pair or "=" not in pair:
            continue
        name, _, rev = pair.partition("=")
        name, rev = name.strip(), rev.strip()
        if name and rev:
            out[name] = rev
    return out


def _installed_version() -> str:
    """The version pip recorded for this distribution, or "" when it is not installed.

    A release installs Mantle from its wheel into a slot, with no `build_info.json` beside it, so
    this is what `/version` names there, as Origin's does. 2026-10-29: production Mantle answered
    `{"version": ""}` after 2026.10.14, and the platform check could not tell which build it ran."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("agience-mantle")
    except PackageNotFoundError:
        return ""


def _build_stamp() -> dict:
    """The commit and build time the release wrote into the wheel (setup.py), or {} for a build
    that carries none."""
    try:
        stamp = json.loads(Path(__file__).with_name("_build_info.json").read_text(encoding="utf-8"))
    except Exception:
        return {}
    return stamp if isinstance(stamp, dict) else {}


def _load_build_info():
    stamp = _build_stamp()
    info = None
    for candidate in [BUILD_INFO_PATH, str(Path(__file__).resolve().parent.parent / "build_info.json")]:
        try:
            info = json.loads(Path(candidate).read_text(encoding="utf-8"))
        except Exception:
            continue
        info["components"] = _parse_components(info.get("components") or "")
        break
    if info is None:
        info = {"version": _installed_version(), "build_time": "", "components": {}}
    for key in ("commit", "build_time"):
        if not info.get(key) and stamp.get(key):
            info[key] = str(stamp[key])
    return info

BUILD_INFO = _load_build_info()

def _run_phase4_search_sync(*, is_post_setup: bool = False) -> None:
    """Run search init + index-worker startup.

    No index-creation step and no security provisioning: the encrypted MANTLE + SSE indexes
    bootstrap lazily on first commit. The only lifecycle work here is starting the async index
    queue's worker.
    """
    init_search()
    try:
        start_index_worker()
    except Exception as e:
        logger.error("Failed to start indexing worker: %s", e)

    # Post-setup reindex: any seed content created before the indexer
    # came online needs a one-shot pass through the encrypted indexes.
    if is_post_setup:
        logger.info("Post-setup: reindexing all artifacts (background)...")
        reindex_in_background()


async def _run_phase4_search_async(*, is_post_setup: bool = False) -> None:
    """Run search initialization in background without blocking platform routes."""
    try:
        await asyncio.to_thread(_run_phase4_search_sync, is_post_setup=is_post_setup)
        logger.info("Phase 4 search initialization complete.")
    except Exception:
        logger.exception("Phase 4 search initialization failed (non-fatal).")


# Operator bootstrap and seed loading are platform concerns owned by Agience/Origin (platform
# mode), not the Mantle database layer. Mantle persists whatever the application provisions
# through its API. See .dev/features/mantle-beacon-saas-split.md.


class _StartupClock:
    """How long each phase of start-up took, logged once the node is ready to serve.

    Every phase before `yield` runs on the event loop, so a slow one delays the first answer and a
    restart is as slow as its slowest phase. The summary names the phases in the order they ran;
    a start-up slower than `SLOW_S` logs at warning, so it shows at a production log level."""

    SLOW_S = 10.0

    def __init__(self) -> None:
        import time
        self._now = time.monotonic
        self._start = self._last = self._now()
        self._phases: list[tuple[str, float]] = []

    def mark(self, phase: str) -> None:
        t = self._now()
        self._phases.append((phase, t - self._last))
        self._last = t

    def report(self) -> None:
        total = self._last - self._start
        parts = ", ".join(f"{name} {secs:.1f}s" for name, secs in self._phases)
        level = logging.WARNING if total >= self.SLOW_S else logging.INFO
        logger.log(level, "Mantle started in %.1fs: %s", total, parts)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load MANTLE's own `.env` at startup (defaults only; the environment already set wins).
    # Explicit, at startup — importing the shared `origin.config` must not pull origin's `.env`
    # into this process.
    config.load_env(Path(__file__).resolve().parent.parent)
    # No key is loaded while another user can read it (`mantle.key_files`, KEYS.md): the keys
    # directory, and the one beside the lattice where `content.key` can also live.
    from mantle import key_files
    from mantle.services.content_service import _lattice_root_and_keys
    _lattice_root, _lattice_keys = _lattice_root_and_keys()
    key_files.check_key_modes([config.keys_dir(), _lattice_keys,
                               _lattice_root / "keys"])
    # The server's lock, held for the life of this process (reviews 32 and 33): step 21's
    # rotation of charged roots' keys refuses while it is held. A server that cannot take it does
    # not start, on every plane, unless its parent holds it or MANTLE_SERVER_LOCK=shared.
    from mantle.services import server_lock
    _clock = _StartupClock()
    server_lock.take_for_server()
    _clock.mark("server lock")

    # `load_env` is `override=False`, so `.env` only fills variables the shell left unset, and
    # `AUTHORITY_ISSUER` outranks the `ORIGIN_URI` fallback. A shell that sets only `ORIGIN_URI`
    # therefore does not displace an `AUTHORITY_ISSUER` already carried in `.env` — partially
    # overriding a precedence chain produces a blend of configurations that neither side wrote.
    #
    # Logging the resolved identity happens after the rebind below, not here, and that placement
    # matters: `config.AUTHORITY_ISSUER` binds at import, and `load_env` above only mutates
    # `os.environ` — the rebind is `config.load_settings_from_db()`, ~46 lines below. Logging before
    # that rebind would report whatever the constant was at import (`http://localhost:8080` with
    # nothing set) even on a node configured through `.env`, while the node goes on to run against
    # the real issuer — worse than no log, since this is the one place an operator looks to confirm
    # which identity a node came up on, and a wrong value here sends someone hunting a `.env` that
    # was in fact loaded correctly.
    #
    # Measured: import with nothing set gives `http://localhost:8080`; setting `AUTHORITY_ISSUER`
    # afterwards does not move the constant; injecting the settings provider and calling
    # `load_settings_from_db()` moves it to the real value. See "Identity resolved" below, which sits
    # immediately after that rebind.

    # ------------------------------------------------------------------
    # Phase 0: Initialize all key material (filesystem)
    # ------------------------------------------------------------------
    try:
        from prism.trust.key_manager import (
            init_encryption_key,
            init_nonce_secret,
        )
        from mantle.services import peer_signing

        # Under a key provider other than files (`mantle.key_provider`) the two secrets are read
        # from it; with files, the trust floor reads its own `KEYS_DIR` as before.
        from mantle import key_provider
        _provider = key_provider.check_usable()
        if _provider:
            logger.info("Key material: %s", _provider)
            _kd = config.keys_dir()
            init_encryption_key(key_provider.key_ref(_kd, "encryption.key"))
            init_nonce_secret(key_provider.key_ref(_kd, "inbound_nonce.secret"))
        else:
            init_encryption_key()
            init_nonce_secret()
        # Mantle signs its own outbound peer JWTs with mantle.private.pem via its
        # self-contained signer (no shared trust library). It does NOT sign user
        # tokens — only Origin does; inbound peer JWTs are verified generically.
        peer_signing.init()
    except Exception:
        logger.exception("Key initialization failed at startup (fatal)")
        raise

    # ------------------------------------------------------------------
    # Phase 1.5: Load bootstrap settings from key files
    # ------------------------------------------------------------------
    config.load_bootstrap_settings()
    from mantle.services.content_service import reinit_edge_clients
    reinit_edge_clients()

    # ------------------------------------------------------------------
    # Phase 2: Connect to databases, load platform settings
    # ------------------------------------------------------------------
    # Initialize the lattice (creates collections/indexes) — needed early
    # because platform settings now live in the lattice.
    store_db = init_store()
    _clock.mark("store open")
    # Every thread's stack in the log when an offloaded store call stalls (services.stall_watchdog).
    from mantle.services import stall_watchdog
    stall_watchdog.start()

    # Load platform settings from the lattice into cache
    from mantle.services.platform_settings_service import settings as platform_settings
    platform_settings.load_all(store_db)

    # Rebind config module variables from DB settings. The provider is injected: the app hands its
    # settings getter down rather than the core importing the app's settings service directly.
    config.set_settings_provider(platform_settings.get)
    config.load_settings_from_db()
    _clock.mark("settings")

    # This is the one place this can be true: `load_settings_from_db` is what rebinds the config
    # module from the environment and the stored settings, so this is the first moment the node's
    # identity is actually resolved. Logged from `config.*` rather than from `os.getenv`
    # deliberately: the environment is one of the inputs, and what an operator needs is the resolved
    # answer the verifier will use — `iss` and `aud` are checked against exactly these values.
    logger.info(
        "Identity resolved: AUTHORITY_ISSUER=%s (tokens must carry this as both iss and aud) "
        "ORIGIN_URI=%s MANTLE_URI=%s",
        config.AUTHORITY_ISSUER, config.ORIGIN_URI, getattr(config, "MANTLE_URI", "<unset>"),
    )

    # Changes to reach go to Origin to be co-signed (`services.authority_ledger`): enforced under
    # threshold custody, recorded otherwise. Installed once ORIGIN_URI is resolved, just above.
    # Under threshold custody a ledger that cannot be installed is fatal: changes would be written
    # that Origin never checked.
    from mantle.db.reach_journal import installed as reach_journal_installed
    from mantle.services import authority_ledger
    # Threshold custody is claimed only by isolated production: refused here, at start, on the
    # home or development plane or wherever isolation is absent (`services.custody_plane`).
    from mantle.search.mantle.threshold_custody import custody_kind as _custody_kind
    if _custody_kind() == "threshold":
        from mantle.services import custody_plane
        custody_plane.require_isolated_production(custody_plane.keys_dir())
    try:
        authority_ledger.install()
    except Exception:
        from mantle.search.mantle.threshold_custody import custody_kind
        if custody_kind() == "threshold":
            logger.exception("authority ledger could not be installed under threshold custody")
            raise
        logger.exception("authority ledger could not be installed; changes are not co-signed")
    # A withdrawal Origin did not take (a write that failed after Origin co-signed it) is retried
    # now; while one is outstanding, changes to reach are refused under threshold custody.
    if reach_journal_installed():
        try:
            from mantle.services.dependencies import get_store_db
            authority_ledger.retry_outstanding(next(get_store_db()))
        except Exception as exc:
            from mantle.clients.origin_key_share_client import OriginUnreachable
            if isinstance(exc, OriginUnreachable):
                # A shard whose Origin is down still starts: the feed interval settles what is owed
                # once Origin answers, and its loop says so once (B-8434).
                logger.warning("authority ledger: owed confirmations and withdrawals wait for Origin, "
                               "which is unreachable (%s); settled on the feed interval", exc)
            else:
                logger.exception("authority ledger: outstanding withdrawals could not be retried")
        # The operator's revocations and resolutions at Origin reach this store within 30 s.
        authority_ledger.start_feed(lambda: next(get_store_db()))

    _clock.mark("authority ledger")

    # Re-initialize edge S3 clients now that config.CONTENT_URI is set from DB,
    # then eagerly ensure the content bucket exists.
    from mantle.services.content_service import reinit_edge_clients, ensure_content_bucket
    reinit_edge_clients()
    try:
        ensure_content_bucket()
    except Exception:
        logger.warning("Content bucket check at startup failed (non-fatal)", exc_info=True)

    _clock.mark("content bucket")

    # OAuth provider registration (the /auth/authorize authorization endpoint) lives in Origin.
    # Mantle serves /auth/callback only as the browser document below — the code exchange happens
    # client-side against Origin's token endpoint.

    # Reconfigure logging with DB-loaded log level
    log_level = (config.BACKEND_LOG_LEVEL or "info").upper()
    logging.getLogger().setLevel(debug_level_map.get(log_level, logging.INFO))

    # ------------------------------------------------------------------
    # Phase 3 — Origin owns the setup wizard and its token; Mantle just starts up. Operators
    # see setup state via Origin's /setup/status.
    # ------------------------------------------------------------------

    # store_db already initialized in Phase 2

    # Pre-resolve platform singleton IDs (in-memory cache, needed on every startup)
    try:
        from mantle.services.platform_topology import pre_resolve_platform_ids
        pre_resolve_platform_ids(store_db)
    except Exception:
        logger.exception("Platform ID pre-resolution failed at startup (fatal)")
        raise

    # The type definitions Crystal published (`PUT /type-definitions/{server}`): each type's `offer`
    # says which fields the indexer reads for its title, description and tags, and which types keep
    # their context readable. Loaded before the startup seeds write and before the index worker
    # starts, so an issuer is not sealed and nothing is indexed under the default offer of a type
    # that declares one. A failed load is tried again until it succeeds; until then the node
    # reports not ready and refuses every write that checks a type's rules (`type_offers.load_error`).
    from mantle.services import type_offers
    type_offers.load_until_loaded(store_db)

    _clock.mark("platform ids and type definitions")

    # Bootstrap-seeds the platform's own trust (manifest service anchors +
    # AUTHORITY_ISSUER as role=platform) and env AGIENCE_TRUSTED_ISSUERS (role=external)
    # into governable issuer artifacts (idempotent create-if-missing). Runs before the
    # verifier load below so the refresh picks them up, and before the event loop is
    # set so it emits no watcher events. Non-fatal — the verifier falls back to the
    # manifest for anything not seeded.
    #
    # Runs as the platform system principal: startup has no request context, and
    # issuer artifacts are written and read back through the ordinary artifact path,
    # which requires an identity to obtain a content key. The non-fatal try/except
    # means a missing system principal does not stop the process booting; the seed
    # then fails closed on its own.
    # The three startup seeds are one seed pass (`system_identity.seed_pass`): an operator's seed
    # credential, when one was handed over, serves them all and is ended and deleted after.
    from mantle.services.system_identity import seed_pass
    _seeding = seed_pass()
    _seeding.__enter__()
    try:
        from mantle.services.issuers import seed_platform_issuer_artifacts
        from mantle.services.system_identity import system_acting_context
        with system_acting_context(scope="platform.issuer-seed"):
            seed_platform_issuer_artifacts(store_db)
    except Exception:
        logger.warning("Platform issuer seed failed (non-fatal; manifest fallback)", exc_info=True)

    # Platform outbound email: the operator → authorizer → credential graph that `iris:send_email`
    # resolves. Same shape as the issuer seed above, and for the same reasons — no request context
    # at startup, artifacts written through the ordinary path, non-fatal so a failure cannot stop
    # the process booting.
    #
    # ⛔ THIS CALL DID NOT EXIST. `seed_provisioning/platform_email.py` documents itself as
    # "Idempotent, non-fatal, runs every startup" and defines `ensure_platform_email_sender`, and
    # nothing in the tree called it — not here, not in the package's `__all__`, nowhere. So the
    # graph was never created on any deployment, `IRIS_AUTHORIZER_ARTIFACT_ID` had nothing to point
    # at, and `iris:send_email` answered "No authorizer configured" with the credentials correctly
    # configured in the environment the whole time. A provisioner that is never invoked fails in
    # the one way nothing reports: it logs nothing, because it does not run.
    #
    # With it, the platform's OAuth clients, by which a person connects a source
    # (`seed_provisioning/platform_oauth`). Both write as the operator, so on a fresh node, where the
    # first admin is made after this start, the admin's platform seed runs them again
    # (`seed_provisioning/operator_seeds`).
    try:
        from mantle.services.seed_provisioning import operator_seeds
        operator_seeds.start(store_db)
    except Exception:
        logger.warning("Platform operator seeds failed (non-fatal)", exc_info=True)

    # The platform's own operators: granted artifacts, one grant per operator per account
    # (`seed_provisioning/platform_operators`). Idempotent, non-fatal, every startup.
    try:
        from mantle.services.seed_provisioning.platform_operators import ensure_platform_operators
        from mantle.services.system_identity import system_acting_context
        with system_acting_context(scope="platform.operators-seed"):
            ensure_platform_operators(store_db)
    except Exception:
        logger.warning("Platform operator provisioning failed (non-fatal)", exc_info=True)
    finally:
        _seeding.__exit__(None, None, None)
    _clock.mark("seeds")

    # Load trusted-issuer artifacts into the token verifier. The authority manifest
    # + AGIENCE_TRUSTED_ISSUERS env are the bootstrap seed; governable issuer
    # artifacts in the store are the source of truth going forward (the verifier
    # reads artifacts first, manifest fills only the gaps). Non-fatal.
    try:
        from mantle.services.oidc import get_oidc_verifier
        from mantle.services.system_identity import system_acting_context
        with system_acting_context(scope="platform.issuer-load"):
            get_oidc_verifier().refresh_from_db(store_db)
    except Exception:
        logger.warning("Trusted-issuer load at startup failed (non-fatal)", exc_info=True)

    # Start the index worker before seeding so that enqueue_index_artifact()
    # dispatches to the async queue rather than falling back to synchronous
    # per-artifact blocking. init_search() is a no-op here (no index to create); the
    # later _run_phase4_search_async task will skip re-starting an already
    # running worker (IndexQueue.start() is idempotent).
    try:
        start_index_worker()
    except Exception as e:
        logger.error("Failed to start index worker before seeding: %s", e)
    _clock.mark("issuers and index worker")

    # Mantle is a database layer — it does not seed itself. The application on
    # top (Agience/Origin) provisions platform collections, grants and type
    # definitions into Mantle over its API at bootstrap (seeds are not Mantle's
    # concern). See .dev/features/mantle-beacon-saas-split.md. The flag below is
    # retained only to decide whether a post-boot reindex is warranted.
    _platform_seeded = platform_settings.get_bool("platform.bootstrap.seeded", default=False)

    # Operator bootstrap, platform email and default-LLM provisioning are platform
    # concerns — they live in Agience/Origin (platform mode), not in the database
    # layer. Mantle authenticates by verifying issuer-signed JWTs against the
    # authority JWKS and enforces cryptographic keyed access; it does not provision
    # platform identities. See .dev/features/mantle-beacon-saas-split.md.

    # Event bus — must be set before requests are served.
    #
    # The durable log and the back-plane are both optional tiers over an in-process core, the same
    # shape the content tier uses for S3: the bus is fully functional with neither. The back-plane
    # only becomes required when more than one worker serves the app, because an in-process fanout
    # cannot reach a subscriber attached to a different process — `require_backplane_for_workers`
    # refuses that combination at boot rather than letting the change feed lose events silently.
    from mantle.events import event_bus
    event_bus.set_event_loop(asyncio.get_event_loop())
    # A loop that stops answering exits the process with every thread's stack (loop_watchdog).
    from mantle.services import loop_watchdog
    _watchdog = loop_watchdog.start(asyncio.get_event_loop())
    from mantle.events.row_feed import RowFeed
    event_bus.set_event_log(RowFeed(store_db.conn))     # the durable feed is the rows
    # Each event reaches every container above its artifact, up to the shard root.
    from mantle.events import containment
    event_bus.set_container_resolver(containment.resolver(store_db))
    event_bus.set_backplane(event_backplane.backplane_from_env())
    event_backplane.require_backplane_for_workers(
        os.getenv("MANTLE_WORKERS", "1"), event_bus.backplane())

    _clock.mark("event log")

    # The mirror drain: retry the object-store leg this node still owes for content whose upload
    # succeeded locally while the mirror was unreachable (`op.content.mirror`, recorded by
    # `routers/artifacts_router._record_mirror_pending`).
    #
    # HERE, and not in `mesh/daemon.py` or a CLI, because the work is bound to this process's
    # disk: the task names a local CAS ref, so only the node that took the upload can complete it,
    # and inside that node only a process holding the same content tier and the same configured S3
    # client can do it without resolving all of that a second time. The mesh daemon is a per-box
    # ember process that reaches operators through a wired runner mantle does not have; a CLI would
    # be a second claimant on the same pool.
    #
    # `start_mirror_drain` DECLINES on a node with no object store, so an air-gapped node creates
    # no task and schedules no wake-up. When it does start, it never polls: it sleeps until the
    # queue's own earliest `next_retry_at` and is woken by the upload path.
    from mantle.services.mirror_drain import start_mirror_drain
    try:
        start_mirror_drain(store_db)
    except Exception:
        logger.warning("Mirror drain not started (non-fatal)", exc_info=True)

    # Refresh the verifier's trust set the instant an issuer artifact changes
    # (create/update/delete), so a governed issuer edit takes effect immediately.
    # The throttled refresh-on-miss in resolve_auth is the bounded fallback.
    from mantle.services.issuers import watch_issuer_changes
    from mantle.services.system_identity import system_acting_context

    # `create_task` snapshots the current context, so creating the task inside this
    # block gives the long-lived watcher the system identity for its whole lifetime
    # — it re-reads issuer artifacts on every change event and would otherwise have
    # no principal at all. The context manager exits immediately; the task keeps the
    # snapshot it took.
    try:
        with system_acting_context(scope="platform.issuer-watch"):
            issuer_watch_task = asyncio.create_task(watch_issuer_changes())
    except Exception:
        logger.warning("Issuer watcher not started (non-fatal)", exc_info=True)
        issuer_watch_task = None

    # Trash: delete what has been in Trash longer than its retention, hourly. Each deletion runs
    # as the person who trashed the artifact (`services/trash.py`).
    try:
        from mantle.services.trash import run_purge_loop
        trash_purge_task = asyncio.create_task(run_purge_loop())
    except Exception:
        logger.warning("Trash purge not started (non-fatal)", exc_info=True)
        trash_purge_task = None

    # Retention: erase what is past its expiry, its own or its type's, hourly, through the erase a
    # delete runs (`services/retention.py`).
    try:
        from mantle.services.retention import run_expiry_loop
        retention_task = asyncio.create_task(run_expiry_loop())
    except Exception:
        logger.warning("Retention run not started (non-fatal)", exc_info=True)
        retention_task = None

    # Tombstones: remove those every reader of the store has acknowledged, hourly
    # (`services/tombstone_compaction.py`).
    try:
        from mantle.services.tombstone_compaction import run_compaction_loop
        compaction_task = asyncio.create_task(run_compaction_loop())
    except Exception:
        logger.warning("Tombstone compaction not started (non-fatal)", exc_info=True)
        compaction_task = None

    # Leases: return every claim whose lease has lapsed to its queue, every renew interval
    # (`services/work_queue.sweep`, which a claim also runs).
    try:
        from mantle.services.work_queue import run_sweep_loop
        lease_sweep_task = asyncio.create_task(run_sweep_loop())
    except Exception:
        logger.warning("Lease sweep not started (non-fatal)", exc_info=True)
        lease_sweep_task = None

    # Schedules: each minute, every schedule due fires once, as a work item on its collection's
    # queue (`services/schedules.py`).
    try:
        from mantle.services.schedules import run_schedule_loop
        schedule_task = asyncio.create_task(run_schedule_loop())
    except Exception:
        logger.warning("Schedules not started (non-fatal)", exc_info=True)
        schedule_task = None

    # Core peering: a node that opts in (its mesh id and `MANTLE_CORE_PEERING`) runs its core's
    # round on its mesh plane itself, at start, after each write and on a timer, with no mesh
    # daemon (`mesh/core_plane.serve`).
    core_peer_task = None
    try:
        from mantle.mesh import core_plane
        _core_node = core_plane.opted_in()
        if _core_node:
            core_peer_task = asyncio.create_task(core_plane.serve(store_db, _core_node))
    except Exception:
        logger.warning("Core peering not started (non-fatal)", exc_info=True)

    # A node its owner enrolled from another (`system.enrol_home`) dials that node: for each root
    # the owner reaches there, it pulls what it lacks and sends back the owner's writes made here,
    # over HTTPS on the owner's sign-in (`mesh/core_plane.serve_upstreams`). It reads its
    # registrations each round, so an enrolment made while it runs is taken up.
    upstream_task = None
    try:
        from mantle.mesh import core_plane
        upstream_task = asyncio.create_task(core_plane.serve_upstreams(store_db))
    except Exception:
        logger.warning("Upstream peering not started (non-fatal)", exc_info=True)

    # Mantle stores content_type as an opaque label and emits change events; no
    # type/operation runtime (resolution, dispatch, warming) runs here. Type
    # definitions remain ordinary artifacts in the store.

    # Search init in background (lazy bootstrap; won't block).
    # Pass is_post_setup=True when seeding just ran so reindex_in_background()
    # is triggered — seed sub-collection containers are indexed at creation time
    # but any that were skipped (e.g. S3 not ready) will be caught here.
    #
    # A full reindex-on-boot is opt-in rather than automatic: many workers issuing PutObject against
    # the same per-collection SSE manifest key contend with each other, so throughput is dominated
    # by `ClientError (OperationAborted): a conflicting conditional operation is in progress` rather
    # than by indexing work, and a pass that cannot finish between restarts restarts from zero every
    # time.
    #
    # `reindex_all_artifacts()` remains callable directly, which is what a full-index rebuild should
    # be: a decision someone makes, scheduled, once — not something a service attempts every time it
    # starts. Set MANTLE_REINDEX_ON_BOOT=1 to restore that behavior. The write contention itself is
    # unaffected by this flag.
    _reindex_on_boot = os.getenv("MANTLE_REINDEX_ON_BOOT", "").strip().lower() in ("1", "true", "yes")
    if not _reindex_on_boot and not _platform_seeded:
        logger.info(
            "Boot reindex NOT started (a full pass can take weeks under S3 write "
            "conflicts). Set MANTLE_REINDEX_ON_BOOT=1 to restore, or call reindex_all_artifacts() "
            "explicitly. Search serves whatever is already indexed.")
    search_init_task = asyncio.create_task(_run_phase4_search_async(is_post_setup=_reindex_on_boot))
    # The resolver warmed for the people who hold grants before the node takes traffic: the server
    # opens its port once this start-up ends, so the start-up holds until the warm-up is done or its
    # bound passes (services.warmup).
    from mantle.services import warmup
    try:
        await warmup.hold(warmup.start(store_db))
    except Exception:  # noqa: BLE001 — a warm-up that cannot start leaves each first search to warm itself
        logger.warning("warm-up did not start", exc_info=True)
    _clock.mark("warm-up")
    _clock.mark("background tasks")
    _clock.report()

    yield

    _watchdog.stop()
    # Cleanup on shutdown
    # May be None if the watcher failed to start (see above) — shutdown must not
    # raise AttributeError on the way out and mask the real startup failure.
    if issuer_watch_task is not None:
        issuer_watch_task.cancel()
        try:
            await issuer_watch_task
        except (asyncio.CancelledError, Exception):
            pass
    if trash_purge_task is not None:
        trash_purge_task.cancel()
        try:
            await trash_purge_task
        except (asyncio.CancelledError, Exception):
            pass
    if retention_task is not None:
        retention_task.cancel()
        try:
            await retention_task
        except (asyncio.CancelledError, Exception):
            pass
    if compaction_task is not None:
        compaction_task.cancel()
        try:
            await compaction_task
        except (asyncio.CancelledError, Exception):
            pass
    if schedule_task is not None:
        schedule_task.cancel()
        try:
            await schedule_task
        except (asyncio.CancelledError, Exception):
            pass
    if lease_sweep_task is not None:
        lease_sweep_task.cancel()
        try:
            await lease_sweep_task
        except (asyncio.CancelledError, Exception):
            pass
    for task in (core_peer_task, upstream_task):
        if task is None:
            continue
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
    search_init_task.cancel()
    try:
        await search_init_task
    except (asyncio.CancelledError, Exception):
        pass
    try:
        stop_index_worker(drain=True, timeout=5.0)
    except Exception as e:
        logger.error(f"Failed to stop indexing worker: {e}")
    try:
        # Cancelled, not drained: an in-flight mirror write holds a claim, and `settle` compares on
        # `claimed_by`, so an attempt killed mid-flight simply never settles. That row returns to
        # `pending` once its lease lapses (`work_queue.sweep`) — so nothing is lost by stopping,
        # while waiting would mean waiting on a WAN write to the store that is, by construction,
        # the one not answering.
        from mantle.services.mirror_drain import stop_mirror_drain
        await stop_mirror_drain()
    except Exception as e:
        logger.error(f"Failed to stop mirror drain: {e}")
    shutdown_search()

    # Reclaiming the write-ahead log on the way out, last, deliberately: every writer above has
    # been stopped by this point (index worker, mirror drain, search), and a
    # checkpoint cannot pass an active reader's snapshot — so this is the one moment in the
    # process's life when a TRUNCATE checkpoint can actually reset the file.
    #
    # The measurement this exists for: on a deployed node `lattice.db-wal` reached 30.4 GiB against a
    # 9.58 GiB database, and one query measured >45 s cold against 6.28 s warm. `schema.PRAGMAS`
    # sets `wal_autocheckpoint=2000`, but that only bounds growth — autocheckpoint runs passive
    # checkpoints, which reuse the WAL from its start and leave the file at its high-water mark
    # for ever. Only a TRUNCATE checkpoint resets it.
    #
    # What this adds, precisely, is not the reclaim itself: SQLite already checkpoints and deletes
    # the WAL when the last connection to a database closes, so a node that is the sole holder
    # reclaims on exit with or without this block. What it adds is the case that actually happens:
    # a deployed node's store is read by `mantle` and `ember`, so neither process's exit is the last close, the
    # automatic path never fires, and the WAL survives every restart. This block cannot fix that
    # either — with another reader holding a snapshot TRUNCATE returns busy=1 and moves nothing —
    # but it makes that visible, where it would otherwise stay missing while the file grows to
    # 30 GiB with nobody told. Verified 2026-08-25 by holding a second connection open: 470 of 470
    # pages folded, 0 bytes reclaimed, busy=1. Reclaiming it needs the readers stopped, and that is
    # `mantle-wal-checkpoint`.
    #
    # Not on the write path, and that is the decision: `agience-ember`'s `genesis.py` checkpoints
    # every N bulk batches, but ember is a one-shot ingest with no concurrent readers. Mantle's
    # `graph.add_edges` also serves single-edge request writes (`db/edge.py::add_edge` calls it
    # with a one-element list), so the same pattern here would put a blocking TRUNCATE inside live
    # request handling, where it would mostly return busy=1 anyway. Reclaiming without a restart is
    # `mantle-wal-checkpoint`, run by a human in a quiet moment.
    #
    # Fail-soft, and it must stay that way: this is the last thing a dying process does, and an
    # exception here would mask whatever actually brought it down.
    checkpoint_wal_on_shutdown()


def checkpoint_wal_on_shutdown() -> None:
    """Fold the store's write-ahead log back and reset it, once every writer has stopped; fail-soft.
    A checkpoint a reader blocks is logged as busy, and any other failure as skipped."""
    try:
        from mantle.db.backend import store_handle
        from mantle.db.schema import wal_checkpoint

        _db = store_handle().artifacts.db
        _wal = _db.path + "-wal"
        _before = os.path.getsize(_wal) if os.path.exists(_wal) else 0
        _busy, _pages, _done = wal_checkpoint(_db.conn(), "TRUNCATE")
        _after = os.path.getsize(_wal) if os.path.exists(_wal) else 0
        if _busy:
            # SQLite reports a blocked checkpoint by RETURNING busy=1, never by raising. Logging
            # this as success is exactly how a WAL grows to 30 GiB with nobody told.
            logger.warning(
                "WAL checkpoint on shutdown returned busy=1 — a reader still held a snapshot, so "
                "%d of %d log pages were folded and the file was not reset (wal %d bytes). Run "
                "`mantle-wal-checkpoint` with the readers stopped.", _done, _pages, _after)
        else:
            logger.info("WAL checkpoint on shutdown: %d pages, wal %d -> %d bytes",
                        _done, _before, _after)
    except Exception as e:
        logger.warning("WAL checkpoint on shutdown skipped: %s", e)


# ----------------------------
# Create app
# ----------------------------
# `/docs` and `/openapi.json` are always served. The schema is the API's contract, not a
# secret: every route behind it enforces its own authorization, so a reader learns the shape
# and still gets a 401. Serving it unconditionally is what makes the landing page's
# `service-doc` / `service-desc` links true on every node, and lets a client generate against
# the node it is actually talking to rather than a copy of the schema from somewhere else.
app = FastAPI(
    title="Agience API",
    # The schema's version is the release that serves it (`/version`), so a client can tell
    # which API it reads; the CHANGELOG lists what each release changed in it.
    version=BUILD_INFO.get("version") or "0.0.0+unknown",
    docs_url="/docs",
    openapi_url="/openapi.json",
    redoc_url=None,
    lifespan=lifespan,
    swagger_ui_init_oauth={
        "clientId": config.OIDC_CLIENT_ID or "agience-docs-client",
        "usePkceWithAuthorizationCodeGrant": True,
    },
)

try:
    app.router.redirect_slashes = False
except Exception:
    pass

# ----------------------------
# Error logging handlers
# ----------------------------
# The handlers log the request line and the route's ids, never the request body. A refusal must
# cost the node nothing it did not already spend: the body of a refused request is unread when
# the refusal is raised — a 401 is decided from the headers — and reading it here would make
# every refusal buffer and parse whatever the caller chose to send, an unauthenticated caller
# included. It also keeps request content (passwords, keys, tokens) out of the log by
# construction rather than by a redaction list.


_PROTECTED_RESOURCE_PATH = "/.well-known/oauth-protected-resource"


def _resource_identifier(request: Request) -> str:
    """This node's canonical public URL — what it calls itself to a client.

    `MANTLE_URI` is the declared answer and is used when set. The request URL is the fallback for
    any node where it is unset, rather than an error: a resource that could not describe itself
    because one variable was unset would be strictly less useful than one that describes itself
    from the request it just answered.

    "Declared" is `config.declared_public_uri()` — the same definition `ui/browse_page._public_base`
    reads, and deliberately not a second one. Two readings of what counts as a declared
    `MANTLE_URI` is how the `resource` a client is handed and the `redirect_uri` a human is sent
    through come to disagree about the node's own name, and only the human's failure is noticed.
    """
    declared = config.declared_public_uri()
    if declared:
        return declared
    return str(request.base_url).rstrip("/")


def _bearer_challenge(request: Request) -> str:
    """The `WWW-Authenticate` value: Bearer, pointing at this resource's metadata."""
    return f'Bearer resource_metadata="{_resource_identifier(request)}{_PROTECTED_RESOURCE_PATH}"'


@app.get(_PROTECTED_RESOURCE_PATH, include_in_schema=False)
def oauth_protected_resource(request: Request):
    """RFC 9728 protected-resource metadata — how a client learns where to authenticate.

    This is the missing half of delegation, and is why it lives here rather than in a caller. A
    client acts for a user by exchanging that user's token for an RFC 8693 delegation
    (`prism.trust.server_auth` → Origin `/internal/delegation-token`), and a caller acting on a
    caller-supplied resource id has no authority to act without one. The user's token has to come
    from somewhere, so a client needs a way to discover the authorization server; publishing this
    document makes the whole chain reachable by any standards-compliant MCP client, not only by a
    browser that was told the answer in advance.

    Public and unauthenticated by design: it is discovery metadata, and a document a client must
    already be authenticated to read cannot tell it how to authenticate. It carries no secret — the
    issuer URL, resource URL, and scope names are all things a client is about to be told by the
    redirect anyway.

    It describes, it does not decide. Nothing here grants anything, and nothing reads it back:
    verification stays with `services/oidc.py` against the issuer's own JWKS. A node that published
    a friendly issuer here would not thereby trust it.

    On a standalone node this document is the whole OAuth surface, and it names no authorization
    server. There is no `/.well-known/oauth-authorization-server`, no `/authorize`, no `/token`, and
    no dynamic client registration anywhere in this app — the endpoints named in
    `services/dependencies.oauth2_scheme` are Origin's, on another host. A standards-compliant MCP
    OAuth flow therefore CANNOT complete against a standalone Mantle, whatever this document says,
    and the supported credential is a static `Authorization: Bearer` header holding a token this
    node's manifest anchor already trusts (`mantle-token`, `scripts/dev_mint_token.py`). Publishing
    an authorization server such a node cannot serve was the defect; `config.authorization_servers`
    now requires the authority to have been DECLARED, so an unconfigured node omits the key and
    says nothing rather than pointing a client at `http://localhost:8080`.
    """
    servers = config.authorization_servers()
    doc = {
        "resource": _resource_identifier(request),
        "authorization_servers": servers,
        "bearer_methods_supported": ["header"],
    }
    scope = (getattr(config, "OIDC_SCOPE", "") or "").split()
    if scope:
        doc["scopes_supported"] = scope
    # Omitted, not empty, when this node has no issuer configured. `"authorization_servers": []`
    # is a positive claim that there is nowhere to authenticate; the absence of the key says the
    # node has not been configured to say. A client can act on the second and only despair at the
    # first.
    if not servers:
        doc.pop("authorization_servers")
    return JSONResponse(content=doc, headers={"Cache-Control": "public, max-age=300"})


from mantle.services.acting_principal import AddSealPending  # noqa: E402


@app.exception_handler(HTTPException)
async def http_exception_logger(request: Request, exc: HTTPException):
    logger.warning(
        "HTTP %s %s %s user=%s ws=%s artifact=%s detail=%r",
        exc.status_code,
        request.method,
        request.url.path,
        getattr(request.state, "user_id", None),
        request.path_params.get("workspace_id"),
        request.path_params.get("artifact_id"),
        exc.detail,
    )
    # `exc.headers` is carried through: `HTTPException(headers=…)` is part of the API, and rebuilding
    # the response without them would silently drop any header a raise site set — a `Retry-After` or
    # a `WWW-Authenticate` would simply not arrive, with the status code alone looking correct.
    headers = dict(getattr(exc, "headers", None) or {})

    # One challenge for every 401 site. RFC 9728 §5.1 / the MCP authorization spec: a protected
    # resource answers 401 with `WWW-Authenticate: Bearer resource_metadata="<url>"`, and that URL
    # is how a client discovers which authorization server to use. Attached here rather than at a
    # raise site, deliberately: `services/dependencies.py` alone raises 401 from fourteen places,
    # and adding the header at only some of them would make discoverability depend on which path
    # failed — worse than uniformly absent, because the first client to hit the wrong path
    # concludes the server is broken.
    #
    # The test for "already set" is `resource_metadata`, not the header's presence, because
    # FastAPI's own `HTTPBearer` raises 401 with a bare `WWW-Authenticate: Bearer`. Keying on the
    # header's mere presence would suppress the informative challenge on exactly the routes that
    # use the security scheme.
    if exc.status_code == 401:
        key = next((k for k in headers if k.lower() == "www-authenticate"), None)
        existing = (headers.pop(key) if key else "").strip()
        if "resource_metadata=" not in existing:
            pointer = f'resource_metadata="{_resource_identifier(request)}{_PROTECTED_RESOURCE_PATH}"'
            # Preserve any parameters already present (`error="invalid_token"` and friends) and add
            # the pointer beside them, rather than discarding what a raise site deliberately said.
            params = existing[len("Bearer"):].strip().lstrip(",").strip() if existing[:6].lower() == "bearer" else ""
            headers["WWW-Authenticate"] = f"Bearer {params}, {pointer}" if params else f"Bearer {pointer}"
        else:
            headers["WWW-Authenticate"] = existing

    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail}, headers=headers)

from mantle.db.seq import StoreBusy as _StoreBusy  # noqa: E402


@app.exception_handler(_StoreBusy)
async def store_busy(request: Request, exc: _StoreBusy):
    """A write that could not take the store's write lock in time: 503 with `Retry-After`.
    Nothing was written, so the caller may send it again."""
    logger.warning("HTTP 503 %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)},
                        headers={"Retry-After": str(exc.retry_after_s), **_cors_for(request)})


@app.exception_handler(AddSealPending)
async def add_seal_pending(request: Request, exc: AddSealPending):
    """An Add-only write that must wait for a reader's open : 503, try again
    later."""
    logger.info("HTTP 503 %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": str(exc)},
                        headers={"Retry-After": "300"})


from mantle.core.router import key_closed as _core_key_closed  # noqa: E402
from mantle.search.mantle.principal_custody import KeyClosed as _KeyClosed  # noqa: E402

app.add_exception_handler(_KeyClosed, _core_key_closed)


def _cors_for(request: Request) -> dict:
    """The CORS headers an allowed browser origin gets. The catch-all handler below answers from
    Starlette's outermost error middleware, outside the CORS middleware, so without these a server
    error reaches the web app as a CORS failure and its real status is never seen."""
    origin = request.headers.get("origin") or ""
    if origin and origin.lower() in _CORS_ORIGINS:
        return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
    return {}


#: Mantle refuses to write plaintext when it cannot seal: the collection's key is not available on
#: this node (a staging copy holds none of production's keys) or no key can be had at all.
from mantle.db.doc_boundary import ContentEncryptionError as _FieldSealRefused  # noqa: E402
from mantle.services.content_service import ContentEncryptionError as _BodySealRefused  # noqa: E402


def _refused_reach_status(exc: Exception) -> "int | None":
    """The status of a change to reach that was not written: Origin's own 4xx when it answered and
    refused (403 when it gave none), 409 when what the change depended on moved meanwhile (safe to
    run again), 503 when Origin could not be asked. None for any other error."""
    from mantle.clients.origin_key_share_client import AuthorityRefused
    from mantle.db.reach_journal import ReachChangeRefused
    from mantle.db.seq import ReachChangeConflict

    if not isinstance(exc, ReachChangeRefused):
        return None
    if isinstance(exc, ReachChangeConflict):
        return 409
    cause = exc.__cause__
    if isinstance(cause, AuthorityRefused):
        status = int(getattr(cause, "status", 0) or 0)
        return status if 400 <= status < 500 else 403
    if cause is not None:
        return 503
    return 403


@app.exception_handler(Exception)
async def unhandled_exception_logger(request: Request, exc: Exception):
    refused = _refused_reach_status(exc)
    if refused is not None:
        logger.warning("HTTP %s %s %s user=%s: %s", refused, request.method, request.url.path,
                       getattr(request.state, "user_id", None), exc)
        return JSONResponse(status_code=refused, content={"detail": str(exc)},
                            headers=_cors_for(request))
    logger.exception(
        "HTTP 500 %s %s user=%s ws=%s artifact=%s error=%s",
        request.method,
        request.url.path,
        getattr(request.state, "user_id", None),
        request.path_params.get("workspace_id"),
        request.path_params.get("artifact_id"),
        repr(exc),
    )
    if isinstance(exc, (_FieldSealRefused, _BodySealRefused)):
        return JSONResponse(status_code=503, headers=_cors_for(request), content={
            "detail": "This item can't be sealed here: its collection's key isn't available on this server."})
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"},
                        headers=_cors_for(request))

# ----------------------------
# CORS & Session
# ----------------------------
# The web app calls Mantle's own host directly (my.agience.ai no longer proxies `/api`), so
# Mantle answers cross-origin only to the origins `config.cors_origins` names: the web app's
# address, or `MANTLE_CORS_ORIGINS`. Never `*` (review 7, F1).
_CORS_ORIGINS = config.cors_origins()


class _CorsFromSetting(CORSMiddleware):
    """Reads the allowed origins at request time, so the list is the one place they live."""

    def is_allowed_origin(self, origin: str) -> bool:  # noqa: D401
        return origin.lower() in _CORS_ORIGINS



# ----------------------------
# Security headers — cheap hardening every scanner expects.
# ----------------------------
@app.middleware("http")
async def _security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    # Enforced only over HTTPS (harmless over the in-network HTTP hop); the edge terminates TLS.
    response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response

# ----------------------------
# Rate limiting — per-client in-memory sliding window (single worker). Protects the
# whole surface (incl. API-key verification) from floods / credential-stuffing. Set
# AGIENCE_RATE_LIMIT_PER_MIN=0 to disable.
#
# The client is the socket peer unless a trusted proxy says otherwise. `X-Forwarded-For` is a
# request header, so the caller writes it, and reading it from any peer gives every caller a
# private bucket for the asking: a different value per request is a different window, and a
# limiter that can be opted out of by naming yourself differently is not a limiter. The
# same value was also a permanent key in the store below, so the bypass and the memory-growth
# path were one bug: an unauthenticated caller chose both how much it was allowed to send and
# how much the process remembered about it.
#
# AGIENCE_TRUSTED_PROXIES names the peers whose word about the client is worth taking, as
# addresses or CIDR blocks. Unset means loopback only (`_LOOPBACK_PROXIES`): the edge on the
# same host reaches the node over loopback and sets `X-Forwarded-For` to the client it saw, and
# no peer off the machine can present a loopback source address, so that word is taken without
# configuration. Set, the list replaces the default rather than extending it — an edge on
# another host (or a container bridge) is named there, loopback included if it is still wanted —
# and `none` trusts nobody. The failure direction of getting this wrong is deliberate: an edge
# that is not listed makes every client share the edge's one address, so the limiter over-counts
# and refuses traffic, rather than under-counting and admitting a flood. A limiter that fails
# open is the thing this section exists to prevent.
#
# Every request is one hit, whatever it carries, and every route counts the same: none is exempt
# but the probes in `_RL_EXEMPT`, so one client's stream and its reads share one window. A stream
# stays well inside it by batching: an append carries many `chunks` (`POST /artifacts/{id}/segments`,
# `POST /core/nodes/{id}/segments`, MCP `append_to_artifact`), so an agent that sends what it
# buffered in about a second as one append spends 60 hits a minute on a live transcript at any
# speech or log rate, and its searches and reads still answer.
#
# The WebSocket `/events` handshake is counted in the same window by `_WebSocketRateLimit`: an
# `@app.middleware("http")` never sees a websocket scope, and every handshake costs a token
# resolution.
# ----------------------------
_RL_WINDOW_S = 60.0
_RL_MAX = int(os.getenv("AGIENCE_RATE_LIMIT_PER_MIN", "600"))
_RL_EXEMPT = frozenset(("/status", "/health", "/version", "/openapi.json", "/docs"))

#: The same-host edge: every loopback address, IPv4 and IPv6.
_LOOPBACK_PROXIES = "127.0.0.0/8,::1"


def _parse_trusted_proxies(raw: str) -> tuple:
    """Parse AGIENCE_TRUSTED_PROXIES into networks. A malformed entry is dropped, loudly.

    Dropped rather than fatal, and dropped rather than widened: a typo in one entry must not
    stop the node booting, and it must not be read as "trust everything" either. What is left
    is the entries that parsed, which is the conservative reading of a half-understood list.
    """
    nets = []
    for entry in raw.split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            nets.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            logger.warning(
                "AGIENCE_TRUSTED_PROXIES: ignoring %r — not an IP address or CIDR block. "
                "X-Forwarded-For from that peer is not honoured.", entry,
            )
    return tuple(nets)


def _trusted_proxies_from_env(raw) -> tuple:
    """The trusted-proxy list a node runs with: loopback when unset, `none` for nobody."""
    raw = (raw or "").strip()
    if not raw:
        return _parse_trusted_proxies(_LOOPBACK_PROXIES)
    if raw.lower() == "none":
        return ()
    return _parse_trusted_proxies(raw)


_RL_TRUSTED_PROXIES = _trusted_proxies_from_env(os.getenv("AGIENCE_TRUSTED_PROXIES"))

#: One sliding window per client, ordered by last touch — an `OrderedDict`, not a `dict`, and
#: that is what bounds it. See `_rl_evict_expired`.
_RL_HITS: "OrderedDict[str, deque]" = OrderedDict()


def _is_trusted_proxy(host) -> bool:
    """True when `host` is one of the configured proxies. Anything unparseable is not."""
    if not host or not _RL_TRUSTED_PROXIES:
        return False
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    # A dual-stack listener reports an IPv4 peer as `::ffff:a.b.c.d`; it is the IPv4 address.
    mapped = getattr(addr, "ipv4_mapped", None)
    if mapped is not None:
        addr = mapped
    return any(addr in net for net in _RL_TRUSTED_PROXIES)


def _rate_limit_client(request: Request) -> str:
    """The address the sliding window is kept against for a request with no accepted credential.

    The socket peer, unless the socket peer is a configured trusted proxy — in which case the
    right-most address in `X-Forwarded-For` that is not itself a trusted proxy, which is the
    last hop the trusted chain actually observed. Reading the left-most entry instead stays
    spoofable even behind a real edge: a proxy appends, so whatever the client sent arrives
    ahead of what the proxy added, and the left-most entry is the client's own claim about
    itself. Walking from the right and stopping at the first hop no trusted proxy vouched for
    is the only part of the header a trusted peer's presence actually attests to.

    An entry that is not an IP address is skipped rather than used: a proxy emitting one is a
    misconfiguration, and a string that names no host must not become a bucket of its own.
    """
    peer = request.client.host if request.client else None
    if not _is_trusted_proxy(peer):
        return peer or "unknown"
    for candidate in reversed((request.headers.get("x-forwarded-for") or "").split(",")):
        candidate = candidate.strip()
        if not candidate or _is_trusted_proxy(candidate):
            continue
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            continue
        return candidate
    # A trusted proxy that forwarded nothing usable is still a real peer to limit.
    return peer or "unknown"


def _rl_credential(request: Request) -> "str | None":
    """The window key of the credential a request presents in `Authorization` (a digest of it,
    never the credential itself), or None when it presents none.

    A request is counted in its credential's window only while that window exists, and only
    `_rate_limit` opens one, after Mantle accepted the credential. An unknown or refused
    credential is counted against its address, so inventing tokens buys no windows.
    """
    _, _, credential = (request.headers.get("authorization") or "").partition(" ")
    credential = credential.strip()
    if not credential:
        return None
    return "credential:" + hashlib.sha256(credential.encode()).hexdigest()


def _rl_evict_expired(cutoff: float) -> None:
    """Drop every window whose newest hit has aged out. This is what bounds the store.

    `_RL_HITS` is ordered by last touch, so the dead entries are a prefix of it: an entry
    further along was touched more recently by definition, so the first live entry ends the
    sweep. Popping from the front is therefore exact and O(1) amortized — each key is created
    once and dropped once — with no periodic scan and no cap to tune.

    The bound is derived, not chosen: what survives is one entry per client seen within the
    last `_RL_WINDOW_S`, so the store holds at most as many entries as this process accepted
    requests in a window, and it drains to nothing on its own when traffic stops. The number
    of timestamps inside them is bounded the same way and by `_RL_MAX` per client. Without this
    eviction, a key is created and never removed, so the store's size becomes the number of
    distinct client identities the process has ever seen — which, with the header trusted from
    any peer, is the number of requests an anonymous caller cares to send.
    """
    while _RL_HITS:
        dq = next(iter(_RL_HITS.values()))
        if dq and dq[-1] >= cutoff:
            return
        _RL_HITS.popitem(last=False)


def _rl_admit(client: str) -> bool:
    """Count one hit for `client`; False when its window is already full (the hit is not kept)."""
    now = time.monotonic()
    cutoff = now - _RL_WINDOW_S
    _rl_evict_expired(cutoff)
    dq = _RL_HITS.get(client)
    if dq is None:
        dq = deque()
        _RL_HITS[client] = dq
    else:
        # Re-seat at the back so the eviction sweep above keeps its prefix property.
        _RL_HITS.move_to_end(client)
        while dq and dq[0] < cutoff:
            dq.popleft()
    if len(dq) >= _RL_MAX:
        return False
    dq.append(now)
    return True


#: The policy every page Mantle serves itself carries (review 12): the API console at /docs (Swagger
#: UI, from its CDN, with its inline bootstrap) and the browser. No framing, no base tag, no plugin,
#: forms only to this node, and scripts only from this node or the console's CDN.
PAGE_CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
            "img-src 'self' data: https://fastapi.tiangolo.com; connect-src 'self' https:; "
            "frame-ancestors 'none'; base-uri 'none'; object-src 'none'; form-action 'self'")


def _write_wait_s() -> "float | None":
    """How long a request's write waits for the store's write lock before it answers 503
    (`MANTLE_WRITE_WAIT_S`, 10 s; 0 or less waits without limit)."""
    raw = os.getenv("MANTLE_WRITE_WAIT_S", "").strip()
    try:
        value = float(raw) if raw else 10.0
    except ValueError:
        value = 10.0
    return value if value > 0 else None


@app.middleware("http")
async def _bounded_writes(request: Request, call_next):
    """A write made for a request waits a bounded time for the store's write lock
    (`db.seq.bounded_write_wait`); one that cannot take it answers 503 with `Retry-After`."""
    from mantle.db.seq import bounded_write_wait
    with bounded_write_wait(_write_wait_s()):
        return await call_next(request)


@app.middleware("http")
async def _deferred_mints(request: Request, call_next):
    """A collection made by this request gets its own key once the request is done
    (`content_crypto.mint_holder_key`), never beside the request's own writes."""
    from mantle.services.content_crypto import mint_queue_begin, mint_queue_flush
    token, queue = mint_queue_begin()
    try:
        return await call_next(request)
    finally:
        mint_queue_flush(token, queue)


@app.middleware("http")
async def _read_receipts(request: Request, call_next):
    """The receipts of the reads this request made through a grant (`db.read_receipts`), written
    once it is done, in one write, never beside the request's own."""
    from mantle.db import read_receipts
    token, queue = read_receipts.begin()
    try:
        return await call_next(request)
    finally:
        read_receipts.end(token)
        try:
            if queue:   # most requests read nothing through a grant, and take no thread for it
                await asyncio.to_thread(read_receipts.write, queue)
        except Exception:
            logger.warning("read receipts for %s were not written", request.url.path, exc_info=True)


@app.middleware("http")
async def _page_policy(request: Request, call_next):
    response = await call_next(request)
    if "text/html" in response.headers.get("content-type", ""):
        response.headers.setdefault("Content-Security-Policy", PAGE_CSP)
        response.headers.setdefault("X-Frame-Options", "DENY")
    return response


@app.middleware("http")
async def _rate_limit(request: Request, call_next):
    if _RL_MAX <= 0 or request.url.path in _RL_EXEMPT:
        return await call_next(request)
    credential = _rl_credential(request)
    _rl_evict_expired(time.monotonic() - _RL_WINDOW_S)
    counted = credential if credential in _RL_HITS else _rate_limit_client(request)
    if not _rl_admit(counted):
        # Its own CORS headers as well as the CORS middleware's, so the web app reads a 429 as a 429
        # whatever order the middlewares are in.
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded"},
            headers={"Retry-After": str(int(_RL_WINDOW_S)), **_cors_for(request)},
        )
    response = await call_next(request)
    if credential:
        if response.status_code == 401:
            # A credential Mantle refuses is counted against its address again.
            _RL_HITS.pop(credential, None)
        elif counted != credential and getattr(request.state, "credential_accepted", False):
            # Accepted: this credential's own window opens with this request.
            _rl_admit(credential)
    return response


@app.middleware("http")
async def _route_latency(request: Request, call_next):
    """Each answer's time, by route template, method and status class
    (`services.route_metrics`, served at `GET /system/metrics`). Added after the middlewares above,
    so it times them too, a rate-limited request included."""
    from mantle.services import route_metrics
    started = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route_metrics.observe(request.method, route_metrics.route_template(request.scope),
                              status, time.perf_counter() - started)


class _WebSocketRateLimit:
    """The same window for WebSocket handshakes, which the HTTP middleware above never sees.

    A refused handshake is closed before it is accepted, so the client receives HTTP 403 and the
    route — and the token resolution it starts with — never runs.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "websocket" and _RL_MAX > 0:
            if not _rl_admit(_rate_limit_client(HTTPConnection(scope))):
                # 1013: "try again later".
                await send({"type": "websocket.close", "code": 1013})
                return
        await self.app(scope, receive, send)


app.add_middleware(_WebSocketRateLimit)

# The offload's thread lane for each request, from its path: /mcp runs its store calls on a bulk lane of its own,
# so machine traffic never holds the threads a person's reads need (`services.thread_lanes`).
from mantle.services.thread_lanes import ThreadLanes  # noqa: E402

app.add_middleware(ThreadLanes)

# CORS is added last, so it is the outermost of these: every answer the middlewares above give
# (a 429, a refusal, an error a route raises) leaves through it and carries the web app's
# Access-Control-Allow-Origin. Only an unhandled exception is answered outside it, by the
# `Exception` handler, which adds the same headers itself.
app.add_middleware(
    _CorsFromSetting,
    allow_origins=_CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    # The web app reads an artifact's ETag to send it back as If-Match on a save.
    expose_headers=["ETag"],
)

# SessionMiddleware lives in Origin alongside the OAuth flows. Mantle carries no OAuth
# PKCE state cookie: it does not serve /auth/authorize.

# ----------------------------
# Routers
# ----------------------------
# Database-layer surface. App/platform routers (beacon, internal_personas, stream) are
# not mounted here. events_router is the outbound data-change stream (WS /events).
# system_router is the whole admin namespace — issuers, users, seed, erasure — behind
# one predicate. type_definitions_router is where Crystal publishes type definitions, and
# operator_definitions_router where the persona host publishes its tools' definitions (service
# only). A server is an ordinary artifact, so it needs no router of its own;
# so is a secret — its value is artifact content, encrypted at rest by the envelope and
# authorized by the light cone, so there is no `/secrets` surface either.
app.include_router(artifacts_router)
app.include_router(events_router)
# Requests first: `/grants/requests/...` is theirs, not a grant id's.
from mantle.routers.grant_requests_router import router as grant_requests_router  # noqa: E402
app.include_router(grant_requests_router)
app.include_router(grants_router)
app.include_router(held_reach_router)
app.include_router(system_router)
app.include_router(type_definitions_router)
app.include_router(operator_definitions_router)
app.include_router(mcp_router)
app.include_router(credentials_router)
app.include_router(device_seal_router)
app.include_router(custody_router)
app.include_router(push_router)
app.include_router(home_enrol_router)
app.include_router(home_plane_router)
# `/v2` — the OCI distribution surface, read-only and by digest. The registry IS the lattice: an
# image is a collection, a blob is content, and the address is the same number. This is what closes
# `deploy/release.sh` stage 4's warning about itself ("the sovereign copy lands with the /v2 router;
# until then the mirror is the original"). Mounted last among the routers because it is the newest
# and its prefix collides with nothing above it.
app.include_router(oci_router)
# `/git` — read-only smart HTTP over the INSTRUMENTS (prism, crystal, mantle), off unless
# MANTLE_GIT_ROOT is set. A node serving its own source; see the router for why the served set is
# an allowlist rather than a directory listing, and for what this is not yet (lattice-native).
app.include_router(git_router)
# `/core` — the minimal single-custodian core (`mantle.core`), beside the routers above.
app.include_router(core_router)

# ----------------------------
# `/mcp` above is Mantle's own database-layer MCP surface: the whole of it, addressed
# directly. There is no second gateway in front of it.

# ----------------------------
# Basic routes
# ----------------------------
def utcnow_z() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


@app.get("/auth/callback", include_in_schema=False)
def auth_callback():
    """The OAuth redirect target — serves the same document as `/`, deliberately.

    The page is the handler. This is a single-page browser: the authorization code arrives as
    `?code=…` in the query string, and the JavaScript that exchanges it lives in the page. The
    callback route returns the document, which reads the code, posts it to the token endpoint with
    the PKCE verifier, and `replaceState`s back to `/`.

    A dedicated path rather than a redirect to `/` keeps the auth handler off the busiest route,
    keeps a single-use code out of the address bar of the page people bookmark, carries its own
    cache policy, and lets the registered redirect URI grant one path instead of the whole origin
    root. `/auth/callback` is already this system's convention — Origin's own provider callbacks
    land there (`auth_router`, prefix `/auth`, route `/callback`).

    Never cached: this response is reached with a live authorization code in the URL.
    """
    return HTMLResponse(
        content=_browse_page.render(),
        status_code=200,
        headers={"Cache-Control": "no-store", "Referrer-Policy": "no-referrer"},
    )


@app.get("/", include_in_schema=False)
def read_root(request: Request):
    """One URL, two audiences — content-negotiated.

    A browser asks for `text/html` and gets the explorer; a client asks for JSON (or anything
    else) and gets the machine payload. Serving HTML unconditionally breaks every script that
    parses this endpoint; serving JSON unconditionally means a human who opens the hostname sees
    a wall of braces and no way in. The `Accept` header already carries the answer, so neither
    audience needs a different URL to remember.
    """
    payload = {
        # Origin owns the setup wizard, so this node has no setup state to report: it is either
        # serving or it is not up. `/status` is where store health lives.
        "status": "ok",
        "version": BUILD_INFO.get("version") or "unknown",
        "server_time": utcnow_z(),
        "links": {
            "self": "/",
            "mcp": "/mcp",
            "service-doc": "/docs",
            "service-desc": "/openapi.json",
        },
    }
    accept = request.headers.get("accept", "")
    if "text/html" in accept:
        # The browser is the human door, not a status page: sign in, land back here, search and
        # read what your grants reach.
        #
        # The status payload stays the default. Only a caller that explicitly asks for `text/html`
        # gets the page; every script parsing this endpoint sees the JSON payload below.
        return HTMLResponse(
            content=_browse_page.render(),
            status_code=200,
            headers={"Cache-Control": "no-store", "Vary": "Accept"},
        )
    return JSONResponse(
        content=payload,
        status_code=200,
        headers={"Cache-Control": "no-store", "Vary": "Accept"},
    )

def _anchorset_status() -> dict:
    """The node's coordinate system, as two hashes and a verdict.

    `/status` is the only surface on which two operators can establish that their nodes route
    into the same regions, and the fingerprint lets them do it without either node exporting an
    anchor, a label or a vector — it is a hash over ids that are themselves hashes of public
    geometry. `indexed` is the fingerprint the cells were written under: equal means the store
    and the live set agree, and unequal is the state in which recall answers 200 with nothing
    from the semantic arm.

    Never raises. A node with no AnchorSet reports `provisioned: false` — that is a real and
    common state (the semantic arm is simply off), not a health failure.
    """
    try:
        from mantle.search.anchors import get_live_anchorset, indexed_geometry, live_fingerprint
        aset = get_live_anchorset()
        if aset is None or len(aset) == 0:
            # Semantic search is off until a set is seeded; this names the command that seeds it.
            return {"anchorset": {"provisioned": False,
                                  "load_with": "mantle-anchors load anchors.json"}}
        fp = live_fingerprint()
        rec = indexed_geometry() or {}
        return {"anchorset": {
            "provisioned": True,
            "anchors": len(aset),
            "model_id": aset.model_id,
            "dim": aset.dim,
            "fingerprint": fp,
            "indexed_fingerprint": rec.get("fingerprint"),
            "matches_cells": None if not rec else (rec.get("fingerprint") == fp),
            # Every embedding space this node serves, the default (described above) first.
            "spaces": _spaces_status(),
        }}
    except Exception as e:
        # An AnchorSet that cannot be read is itself the answer, and `/status` is where an
        # operator looks for it — so it is reported rather than swallowed into absence.
        return {"anchorset": {"provisioned": None, "error": str(e)}}


def _spaces_status() -> list:
    from mantle.search.anchors import get_live_anchorset, indexed_geometry, live_fingerprint
    from mantle.search.anchors import store as anchor_store
    out = []
    for space in anchor_store.live_spaces():
        aset = get_live_anchorset(space)
        fp = live_fingerprint(space)
        rec = (indexed_geometry() if space == anchor_store._first_space
               else indexed_geometry(space)) or {}
        out.append({"space_id": space, "anchors": len(aset), "dim": aset.dim, "fingerprint": fp,
                    "matches_cells": None if not rec else (rec.get("fingerprint") == fp)})
    return out


def _work_pool_status() -> dict:
    """Queue depth on this node's work pool — five counter reads, no scan, no `count(*)`.

    **Reported now, and not before, because a count only becomes a measurement once something
    decrements it.** Until `services/mirror_drain.py` existed, `pending` for this content type was
    a number that could only ever go up; publishing it would have been publishing a leak dressed
    as a queue. With a drain, it is a backlog: it rises when the object store is unreachable and
    falls when it comes back, which is exactly the fact an operator needs from `/status`.

    **It IS the mirror backlog, exactly, and it is named that way.** The counters are keyed
    `(content_type, status)` — `db/schema.py::c_task_status` — and `mirror_drain.MIRROR_TASK_CT`
    is written by one route for one operator (`artifacts_router._record_mirror_pending`), so
    every row it counts is an `op.content.mirror` task and there is no second population folded
    into the number.

    That is a property of the name rather than of a filter, which is what makes it free. Under a
    shared `application/vnd.agience.task+json`, an operator-exact count costs a walk of a status
    bucket on `operator` — a column and not a counter — and the bucket to walk is the pending one,
    unbounded precisely when the number is interesting. Naming the pool
    for the work dissolved that: the counter is already the answer, so `/status` still costs five
    O(1) reads and now means one operator's backlog rather than a pool's. `operator` is reported
    alongside the type so the reading is on the response and not only here.

    `dead` is in the tally and is the one to watch: a dead task is an obligation the node has
    stopped attempting, and each one is a piece of content that is readable here and nowhere else.
    A non-zero `dead` is where an operator starts; the row itself is at
    `task-op.content.mirror:<blake2b-64 of the content key>`, carrying `operator`, `last_error`,
    `dead_reason` and the `arguments` naming the stranded artifact, and is projected into the
    `task` sidecar (`operator`, `status`, `completed_at`). It is NOT reachable through
    `GET /artifacts/{id}` — `mesh/sync._put_op` writes operational rows without minting a grant,
    so `check_access` answers 404 for every principal, the same for this row as for every cursor
    and watermark written the same way.

    Never raises: a store that cannot answer reports that, and does not take `/status` down.
    """
    try:
        from mantle.db.backend import store_handle
        from mantle.services.mirror_drain import MIRROR_OPERATOR, MIRROR_TASK_CT
        counts = store_handle().artifacts.count_by_status(MIRROR_TASK_CT)
        return {"work_pool": {"content_type": MIRROR_TASK_CT,
                              "operator": MIRROR_OPERATOR, **counts}}
    except Exception as e:
        return {"work_pool": {"error": str(e)}}


def _backend_status() -> dict:
    return {
        **check_store_health(),
        **_anchorset_status(),
        **_work_pool_status(),
    }


#: `/status` runs its store reads on two threads of its own, never on the shared worker pool. A
#: pool held by stuck writers is exactly when an operator needs `/status`, so it must not queue
#: behind them. Built on first use: a limiter belongs to the running event loop.
_STATUS_THREADS = 2
#: How long `/status` waits for those reads before it answers `busy` from the event loop.
STATUS_TIMEOUT_S = 5.0
_status_limiter = None


def _status_lane():
    global _status_limiter
    if _status_limiter is None:
        import anyio
        _status_limiter = anyio.CapacityLimiter(_STATUS_THREADS)
    return _status_limiter


@app.get("/status", include_in_schema=False)
async def check_backend_status():
    """The node's health, answered from the event loop whatever the worker pool is doing.

    The store reads run on `/status`'s own two threads. When they do not finish within
    `STATUS_TIMEOUT_S` (the store's write lock is held, or both threads are already stuck), the
    answer is `store_status: false` with `status: "busy"`, not a hang."""
    import anyio
    result = None
    with anyio.move_on_after(STATUS_TIMEOUT_S):
        result = await anyio.to_thread.run_sync(
            _backend_status, limiter=_status_lane(), abandon_on_cancel=True)
    if result is None:
        lane = _status_lane()
        return {"store": "lattice", "store_status": False, "status": "busy",
                "error": f"store reads did not answer in {STATUS_TIMEOUT_S:g}s",
                "status_threads_busy": lane.borrowed_tokens}
    return result

@app.get("/health", include_in_schema=False)
async def health():
    """Readiness, with no token: 200 `{"status": "ok"}` when the type definitions are loaded, the store
    answers and the start-up warm-up is done or past its bound (services.warmup), else 503 with why
    (types, warming, busy, or unreadable). `/status` gives the detail."""
    from mantle.services import type_offers, warmup
    unloaded = type_offers.load_error()
    if unloaded:
        return JSONResponse(status_code=503, headers={"Retry-After": "5"},
                            content={"status": "types",
                                     "detail": "type definitions not loaded: " + unloaded})
    if not warmup.ready():
        return JSONResponse(status_code=503, headers={"Retry-After": "5"},
                            content={"status": "warming", "detail": warmup.status()})
    s = await check_backend_status()
    if s.get("store_status"):
        return {"status": "ok"}
    return JSONResponse(status_code=503, headers={"Retry-After": "5"},
                        content={"status": s.get("status") or "unavailable",
                                 "detail": s.get("error") or "the store did not answer"})


@app.get("/version", include_in_schema=False)
async def version():
    return {
        "version": BUILD_INFO.get("version") or "",
        "commit": BUILD_INFO.get("commit") or "",
        "build_time": BUILD_INFO.get("build_time") or "",
        # Every repo that went into this image, not only mantle's. `/version` is the cheap read;
        # `/.well-known/agience-source` is the same facts joined to where the source can be had.
        "components": BUILD_INFO.get("components") or {},
    }


#: What each component is licensed under. Measured from the LICENSE files 2026-08-24, not assumed —
#: the workspace's own DEPLOYMENT-STRATEGY once listed this set wrongly, and the difference decides
#: who owes a source offer to whom.
#:
#: mantle is **Apache-2.0**, not AGPL. That is worth stating because it is the intuitive mistake:
#: mantle is "the platform" by role and an instrument by licence, so serving `mantle.agience.ai`
#: carries no network-copyleft obligation. The AGPL-3.0-only repos are origin, chorus, ember and
#: observe — of which only **origin** is publicly served today.
COMPONENT_LICENSES = {
    "agience-mantle": "Apache-2.0",
    "agience-prism-py": "Apache-2.0",
    "agience-crystal": "Apache-2.0",
    "agience-origin": "AGPL-3.0-only",
    "agience-chorus": "AGPL-3.0-only",
    "agience-ember": "AGPL-3.0-only",
    "agience-observe": "AGPL-3.0-only",
}


@app.get("/.well-known/agience-source", include_in_schema=False)
def agience_source(request: Request):
    """What this instance is running, and where to get the source of it — verifiably.

    The point is the join: a `/git` clone on its own proves nothing about the box, since it is
    source a node happens to hold. This endpoint publishes the revision the running image was built
    from, per component, so the two can be checked against each other:

        git clone https://<this-host>/git/prism && git -C prism cat-file -e <revision>^{commit}

    If the commit is present, the clone provably contains the exact code this instance is running.
    That is a stronger claim than any `curl | sh` from a CDN can make, and it needs no signature —
    a git object id is already a hash of the content, exactly as an OCI digest is.

    It is an attestation of the build, not of the process: it says what the image was built from,
    and it does not prove the running process is unmodified — nothing served over HTTP by that
    same process could. A node that lies about its own revision is not caught here; the check that
    catches that is the deploy's, comparing the running image digest against the one the repo
    records (`mantle_verify`), made by an operator outside the box. Said plainly rather than left
    to be assumed, because "attestation" is a word that invites the stronger reading.

    And `served_here: false` is a real answer: a component in the image whose source this node
    does not carry is listed with no URL rather than omitted — an omission would read as "there is
    nothing else in this image", which is the one thing this document must not imply.
    """
    from mantle.routers.git_router import served_name_for_repo, _root

    base = str(request.base_url).rstrip("/")
    git_on = _root() is not None
    components = BUILD_INFO.get("components") or {}

    out = []
    for repo, revision in sorted(components.items()):
        name = served_name_for_repo(repo)
        served = bool(name) and git_on
        entry = {
            "repo": repo,
            "revision": revision,
            "license": COMPONENT_LICENSES.get(repo, "unknown"),
            "served_here": served,
        }
        if served:
            entry["source_url"] = "%s/git/%s" % (base, name)
            entry["verify"] = (
                "git clone %s/git/%s && git -C %s cat-file -e %s^{commit}"
                % (base, name, name, revision))
        else:
            entry["note"] = ("this node does not serve this component's source"
                             + ("" if git_on else " (its git surface is off)"))
        out.append(entry)

    return {
        "node": os.getenv("MANTLE_ORIGIN") or os.getenv("EMBER_NODE_ID") or "",
        "build_time": BUILD_INFO.get("build_time") or "",
        "git_surface": "on" if git_on else "off",
        "components": out,
        # The offer exists for whoever runs this, not for the person who wrote it. AGPL-3.0 §13
        # binds licensees: a copyright holder running their own AGPL code owes nothing to itself.
        # The obligation lands on a third party who modifies an AGPL component and lets users
        # interact with it over a network — which is precisely the "clone it and run your own node"
        # story this surface exists to enable. So the mechanism ships with the node rather than
        # being left for each operator to build, and this field is what a downstream operator points
        # their users at.
        "agpl_notice": (
            "Components marked AGPL-3.0-only carry a network-interaction requirement (AGPL-3.0 "
            "§13): an operator who MODIFIES one and offers it to users over a network must offer "
            "those users the corresponding source. Components marked Apache-2.0 carry no such "
            "requirement. This endpoint is the offer for whatever this node serves."),
    }

# ----------------------------
# Entrypoint (dev)
# ----------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="127.0.0.1",
        port=8081,
        reload=True,
        reload_dirs=["mantle", "platform"],
        reload_excludes=["**/__pycache__/*", "**/*.pyc"],
        log_level="info",
        log_config=build_log_config(),
        workers=1,
        server_header=False,
        timeout_graceful_shutdown=3,
    )
