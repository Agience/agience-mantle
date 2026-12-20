# Outbound connections

Every connection a running `mantle-serve` may open, when it opens it, and how to turn it off. A
connection not listed here is a defect.

## A standalone node: what to set

A node that talks to no authority, no bucket and no other service sets:

    MANTLE_CELL_STORE=file
    MANTLE_SSE_STORE=file
    AWS_EC2_METADATA_DISABLED=true
    MANTLE_REFERENCE_FETCH=off

and leaves unset `AGIENCE_TRUSTED_ISSUERS` (or gives each issuer an inline `jwks`), the
`CONTENT_EDGE_*`, `CONTENT_ROOT_*` and `CONTENT_DURABLE_*` settings, `EMAIL_PROVIDER`,
`MANTLE_KEK_PROVIDER`, `MANTLE_BACKPLANE_KIND`, `EMBER_SMB_SERVER`, and any `ovh.*` files in
`KEYS_DIR`.

A node calls an authority only when one is named: `ORIGIN_URI` or `AUTHORITY_ISSUER` in the
environment, or a stored `branding.origin_uri` setting. With none named, or `ORIGIN_URI` set and
empty, it records no change for an authority and makes no call to one.

## The connections

1. **The authority (Origin), at `ORIGIN_URI`.**
   - The operator lookup, at start and on admin requests (a failure is remembered for 60 s).
   - A person's profile, per request that carries a subject token.
   - The authority ledger: each change to grants or containment is submitted, a feed is read every
     5 seconds and a check runs every 5 minutes, from start.
   - Key-share custody, when keys are held by the authority.
   - A person's published passkey keys (`/auth/passkey/keys/{person}`), when an agent's share or
     send for them carries their permission slip to check.
   - The sign-out poller (`/auth/not-before`, every `AGIENCE_NOT_BEFORE_POLL_SECONDS`, 15), from the
     first token the authority issued. It reads `ORIGIN_URI` (or `EMBER_ORIGIN_URI`) from the
     environment.

   [AUTHORITY.md](AUTHORITY.md) covers adding an authority to a node later, and what it does while it cannot
   be reached.

   A node may name an authority service (`MANTLE_AUTHORITY_SERVICE_URI`) in Origin's place for
   the ledger and share 2; those calls then go there, and nowhere else.

   Off: name no authority (leave `ORIGIN_URI`, `AUTHORITY_ISSUER` and
   `MANTLE_AUTHORITY_SERVICE_URI` unset, or set `ORIGIN_URI` empty), and leave `EMBER_ORIGIN_URI`
   unset. `MANTLE_AUTHORITY_LEDGER=off`
   stops only the ledger. Under `MANTLE_MASTER_KEY_CUSTODY=threshold` the ledger cannot be turned
   off: the authority releases keys by it.

2. **An external OIDC issuer's discovery document and keys**, for each issuer in
   `AGIENCE_TRUSTED_ISSUERS`. Fetched when a token from it is first verified, cached, fetched again
   at most every 30 seconds, over https, and only from origins `MANTLE_JWKS_FETCH_ALLOWLIST` names.
   The platform's own services are verified from `KEYS_DIR/authority.manifest.json` with no fetch.

   Off: leave `AGIENCE_TRUSTED_ISSUERS` unset, or give each issuer its keys inline (`"jwks"`).

3. **The content bucket (S3 or MinIO)**, at `CONTENT_EDGE_ENDPOINT_URL_INTERNAL`,
   `AWS_ENDPOINT_URL_INTERNAL`, `AWS_ENDPOINT_URL` or `CONTENT_URI` (default
   `http://localhost:9000`), bucket `CONTENT_EDGE_BUCKET`. At start the node checks the bucket and
   creates it if it is missing. Then content is written, read and deleted per request, a mirror
   drains in the background, the encrypted search indexes may be stored there, and ingest fetches
   the content it extracts. All of it only when the bucket's credentials are set.

   Off: leave `CONTENT_EDGE_*` and `CONTENT_ROOT_*` credentials unset, and set
   `MANTLE_CELL_STORE=file` and `MANTLE_SSE_STORE=file`. The S3 client library may look for cloud
   instance credentials when it loads; `AWS_EC2_METADATA_DISABLED=true` stops that.

4. **A durable bucket**, `CONTENT_DURABLE_BUCKET` at `CONTENT_DURABLE_ENDPOINT_URL`. Only when
   `CONTENT_DURABLE_BUCKET` is set. Off: leave it unset.

5. **The store's content mirror**, for content not held locally: an S3 endpoint
   (`EMBER_OVH_ENDPOINT`), only when `KEYS_DIR` holds `ovh.access_key` and `ovh.secret_key`, and an
   SMB share at `EMBER_SMB_SERVER` (port 445), only when that is set. Off: no such key files, and
   `EMBER_SMB_SERVER` unset.

6. **Email**, through the Gmail API (`oauth2.googleapis.com`, `gmail.googleapis.com`), per
   invitation sent. Only when `EMAIL_PROVIDER=gmail` and its address and OAuth settings are set.
   Off: leave `EMAIL_PROVIDER` unset, or `outbox`, which writes mail to a folder.

7. **A key-wrapping service**, per key wrap or unwrap: AWS KMS when `MANTLE_KEK_PROVIDER=kms`, or
   Vault at `VAULT_ADDR` when it is `vault`. The default, `local`, opens no connection.

8. **An event broker**, Redis or MQTT at `MANTLE_BACKPLANE_URI`, when `MANTLE_BACKPLANE_KIND`
   names one. Off: leave it unset, or `none`.

9. **The source of an artifact held by reference**, at its `content_locator` or `source_uri`, once
   per `GET /artifacts/{id}/content?check_source=true`. Only http and https, one request, no
   redirects, and only to public addresses unless `MANTLE_REFERENCE_FETCH_PRIVATE=1`. A plain
   content read fetches nothing. Off: `MANTLE_REFERENCE_FETCH=off`.

10. **A home node's origin**, at the address it enrolled from (`python -m mantle.system.enrol_home
    --source URL --node ID`), each mesh round: its lane is read from there, and its owner's writes
    put back, over https at `/mesh/plane/`, on the sign-in `mantle-login` keeps for that address.
    Only on a node enrolled with `--node`. Off: enrol without `--node`.
11. **A web push service**, at the `endpoint` of each push subscription a person enrolled in their
    Inbox, once per notice put there: one encrypted push naming the notice's title and the artifact
    it is about. Only to devices a person enrolled. Off: enrol none, or delete the subscription.

Signed CDN links (`CLOUDFRONT_*`) are made locally and open no connection. Mantle calls no
embedding service: a vector comes from its writer.

## Where each is opened

Each module under `src/mantle` that imports a network client is named here, with the connection
above that it opens. `tests/test_outbound_names_every_module_that_connects.py` fails on a module
that imports one and is not named here, and on a module named here that no longer imports one.

- 1, the authority: `src/mantle/clients/origin_client.py`,
  `src/mantle/clients/origin_key_share_client.py`, `src/mantle/services/person_service.py` (a
  person's profile), `src/mantle/services/agent_slip.py` (a person's passkey keys), and `src/mantle/system/pace.py` (its `/health` probe, while a release job
  loads production).
- 2, an issuer's keys: `src/mantle/services/oidc.py`.
- 3, the content bucket: `src/mantle/services/content_service.py`, and
  `src/mantle/services/ingest_runner_service.py` (the content ingest extracts).
- 5, the content mirror: `src/mantle/db/s3_content.py` (the S3 endpoint, its read URL when one is
  set, and the SMB share).
- 6, email: `src/mantle/services/email_service.py`.
- 7, a key-wrapping service: `src/mantle/search/mantle/key_provider.py`.
- 8, an event broker: `src/mantle/events/event_backplane.py`.
- 9, the source of an artifact held by reference: `src/mantle/services/content_reference.py`.
- 10, a home node's origin: `src/mantle/mesh/home_lane.py`, and `src/mantle/mesh/core_plane.py` (its
  core's round with that node, `/core/roots` and `/core/peer`, on the owner's sign-in).
- 11, a web push service: `src/mantle/services/webpush.py`.

These are commands a person runs. `mantle-serve` never runs them, and each connects only to what
its own command line names:

- `src/mantle/scripts/doctor.py`: the node's own port on this machine.
- `src/mantle/scripts/import_sources.py`: the shard its `--url` names, 127.0.0.1:8081 by default;
  with the `[embed]` extra, the Hugging Face hub once, for the model's weights if not cached.
- `src/mantle/scripts/mcp_stdio.py`: with `--url`, the node it names, for each MCP message it
  passes on; with the `[embed]` extra, the Hugging Face hub once at the first search, for the
  model's weights if not cached.
- `src/mantle/scripts/login.py`: the node its `--url` names, for the issuer it trusts, then that
  issuer's discovery document and token endpoint; it listens on 127.0.0.1 at its callback port
  for the issuer's answer, which the person's browser carries.
- `src/mantle/scripts/service.py`: the node it runs, on 127.0.0.1 at its own port, to see it answer.
- `src/mantle/scripts/follow.py`: the source node its `--source` names, to follow one root there.
- `src/mantle/scripts/promote_collection.py`: the two nodes it promotes between.
- `src/mantle/scripts/review_installation.py` and `src/mantle/scripts/report_usage_snapshot.py`:
  the licensing endpoint they are given.
- `src/mantle/system/enrol_home.py`: the source node it takes the owner's keys from.
- `src/mantle/mesh/federation.py`, `src/mantle/mesh/mantle_bridge.py` and
  `src/mantle/mesh/service.py`: the mesh peers and the Mantle node they are given.
