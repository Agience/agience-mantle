# Mantle and its authority

A node's authority is a second party that co-signs every change to who reaches what and, on an
isolated production node, holds one share of each key. It is optional and off by default. A
standalone node names none. A node that wants two-party control names the authority service,
`agience-authority`, a small headless service of its own. This page covers running without one,
adding the service later, threshold custody, what happens while it cannot be reached, what it
holds, and where Origin fits.

## Running without an authority

A single-operator node with no authority is supported and is the default. It is the node the
README sets up: `mantle-init-keys`, `mantle-serve`, and `mantle-token` for a token the node already
trusts. People can also sign in with tokens from your own OIDC issuer
([EXTERNAL-ISSUERS.md](EXTERNAL-ISSUERS.md)).

A node calls an authority only when one is named: `MANTLE_AUTHORITY_SERVICE_URI` for the authority
service, or Origin as below. With none named:

- it makes no call to an authority and logs nothing about one;
- the authority ledger is `off`: changes to grants and containment are written to the store and
  sent nowhere;
- content keys are held by the node (`MANTLE_MASTER_KEY_CUSTODY=lattice`, the default).

[OUTBOUND.md](OUTBOUND.md) lists every connection a node can open and how to turn each one off.

## Adding the authority service later

Nothing in the store changes when the service is added, and nothing is lost. The steps:

1. Run the service on a host, service user and keys directory of its own (its README:
   `agience-authority`, Apache-2.0). It refuses to start where it can read the node's keys.
2. Place its ledger key in the node's trust: in the node's `KEYS_DIR/authority.manifest.json`,
   `trust_anchors.authority.jwks.keys` holds the public key of the service's `ledger-signing.pem`
   as an RS256 JWK, whose `kid` is the service's (`authority-` and the first 16 hex digits of the
   SHA-256 of the public key's PEM). The node verifies the service's ledger feed by this anchor
   alone.
3. Set `MANTLE_AUTHORITY_SERVICE_URI` to the service's address and restart the node. The ledger is
   now `record`: each change to reach goes to the service as it is made, and the service's receipt
   is kept beside it.
4. Co-sign what the node held before. On the node, list the ids its pending entries touch; on the
   service's host, open a bootstrap window for them, which prints a credential once; then send the
   entries on that credential:

       python -m mantle.system.cosign_authority --dry-run
       python -m mantle.system.cosign_authority --ids > ids.txt
       # on the service's host:
       python -m agience_authority.bootstrap open --operator ID --ids-file ids.txt
       # on the node, with the printed credential in bootstrap.token:
       python -m mantle.system.cosign_authority --bootstrap-token-file bootstrap.token --ids-stdin < ids.txt

   The pass sends each containment edge, key root and grant that has no receipt yet, keeps each
   receipt, and can be run again after any interruption. `python -m agience_authority.bootstrap
   close` closes the window.

The node's own identity, the one `mantle-token` mints for, keeps working after the change: the node
still trusts its own key.

### Threshold custody

Under `MANTLE_MASTER_KEY_CUSTODY=threshold`, each key is split in three: one share on the node, one
at the authority service (`AUTHORITY_MODE=threshold` there), one sealed to an offline escrow in a
durable object store. No single host can open a key. It is the step after co-signing
(`mantle.system.split_master_keys`), and it needs:

- an isolated production node: `AGIENCE_PLANE=production`, a service user that is not root, no new
  privileges, and keys and store folders owned by that user with mode 0700. A laptop or any machine
  where one user can read every folder does not qualify, and the node refuses to start with
  threshold custody there, because the separation it claims would not exist;
- a durable object store (`CONTENT_DURABLE_BUCKET`) for the escrow share;
- the service reachable whenever a key is opened (see below).

On a laptop, the service co-signs the ledger, and the node keeps holding its keys.

## While the authority cannot be reached

With the ledger in `record` (an authority named, keys held by the node):

- Reads and writes go on.
- Each change to reach is written without a receipt. The node logs it at ERROR, as
  `ALARM authority ledger (record mode): ... not co-signed`. Such changes are not queued.
  `cosign_authority` co-signs them later, since it sends exactly what has no receipt.
- The ledger feed (every 5 seconds) and the check of reach against the authority (every 5 minutes)
  each log one line when it stops answering and one when it answers again, with no traceback.

Under threshold custody the node fails closed. A change to reach is refused unless the authority
co-signs it, and a key opens only with its share. An opened key stays in memory for a few minutes
at most. Threshold custody is for nodes that can always reach their authority.

## What the authority service holds

- **The authority ledger and its replica:** each change to reach as structure only. That means ids,
  the actions a grant allows, effect, state, expiry, an invite's target digest and claim limit, and
  the edge's mask. Never a name, note, label, address or content.
- **Under threshold custody:** share 2 of each key, sealed under its own key. A share alone reveals
  nothing of the key.

It never receives an artifact's content, title or metadata, holds no search index and signs no one
in: the people acting are verified by tokens from the identity issuer it is given.

## Origin

Origin is the optional application: it signs people in and issues their tokens. A node needs it for
neither mode above. A node may still name Origin as its co-signer (`ORIGIN_URI`, with Origin's key
under `trust_anchors.origin`, placed by `origin-emit-anchor`); a node already co-signed by Origin
moves to the authority service once, as the service's README describes. While Origin cannot be
reached, tokens it issued earlier are still verified from its anchor, and a new sign-in or a token
refresh needs it.

Origin is the Python package `agience-origin`, with its source at
[github.com/Agience/agience-origin](https://github.com/Agience/agience-origin). It is licensed under
the GNU Affero General Public License v3.0 (AGPL-3.0-only), or under a commercial licence for uses
the AGPL does not fit. Mantle and the authority service are Apache-2.0.
