"""The seeds that write artifacts as the platform operator: the platform mail sender and the
platform's OAuth clients. Each answers False while the operator is not known yet, which on a fresh node
is until its first admin is made (Origin's setup), after Mantle has started. Startup runs them once
(`start`); the admin's platform seed runs them again on the admin's own request (`on_request`), so a
fresh node gets its clients once its admin seeds it, with no restart and no deadline.

Their secrets are sealed to Iris, and Iris has one released only on Origin's verdict, which needs the
seals' digests recorded at Origin on a credential that may update the secret. Startup holds none, so
`on_request` also records the seals.
"""
from __future__ import annotations

import logging
from typing import Callable, Tuple

from mantle.db.store import Database

logger = logging.getLogger(__name__)

def _seeds() -> Tuple[Tuple[str, Callable[[Database], bool]], ...]:
    from mantle.services.seed_provisioning.platform_email import ensure_platform_email_sender
    from mantle.services.seed_provisioning.platform_oauth import ensure_platform_oauth_clients
    return (("platform.email-seed", ensure_platform_email_sender),
            ("platform.oauth-seed", ensure_platform_oauth_clients))


def credential_ids() -> list:
    """The ids of the secrets the operator seeds write: the mail sender's two and each configured
    OAuth client's."""
    from mantle.services.seed_provisioning.platform_email import platform_mail_ids
    from mantle.services.seed_provisioning.platform_oauth import _ids, configured_clients
    mail = platform_mail_ids()
    ids = [mail.get("client_secret"), mail.get("refresh_token")] if mail else []
    ids += [_ids(str(c["provider"]).strip()).get("client_secret") for c in configured_clients()]
    return [i for i in ids if i]


def on_request(db: Database) -> list:
    """Run the operator seeds on the caller's own request, then record their secrets' seals at Origin
    on the caller's credential. What is not done: each seed by its scope, and each secret whose seals
    were not recorded by its id."""
    from mantle.services.seed_provisioning.platform_email import record_seals
    left = []
    for scope, seed in _seeds():
        try:
            done = seed(db)
        except Exception:
            logger.warning("%s failed on the admin's request", scope, exc_info=True)
            done = False
        if not done:
            left.append(scope)
    return left + ["seals of %s" % i for i in record_seals(db, credential_ids())]


def run(db: Database, pending=None) -> list:
    """Run each seed in ``pending`` (all of them by default) as the system; the ones not done yet."""
    from mantle.services.system_identity import system_acting_context
    left = []
    for scope, seed in pending if pending is not None else _seeds():
        try:
            with system_acting_context(scope=scope):
                done = seed(db)
        except Exception:
            logger.warning("%s failed (non-fatal)", scope, exc_info=True)
            done = False
        if not done:
            left.append((scope, seed))
    return left


def start(db: Database) -> list:
    """Run the operator seeds as the system at startup; the ones not done yet, which the admin's
    platform seed runs (`on_request`)."""
    return run(db)
