# Mantle and Origin

Origin is the authority a Mantle node can name: it signs people in, co-signs every change to who
reaches what, and, on an isolated production node, holds one share of each key. A node does not
need one. This page covers running without Origin, adding it later, how to get it, where it runs,
what happens while it cannot be reached, and what it holds.

## Running without Origin

A single-operator node with no Origin is supported. It is the node the README sets up:
`mantle-init-keys`, `mantle-serve`, and `mantle-token` for a token the node already trusts. People
can also sign in with tokens from your own OIDC issuer ([EXTERNAL-ISSUERS.md](EXTERNAL-ISSUERS.md)).

A node uses Origin only when one is named: `ORIGIN_URI` or `AUTHORITY_ISSUER` in its environment,
or a stored `branding.origin_uri` setting. With none named, or `ORIGIN_URI` set and empty:

- it makes no call to Origin and logs nothing about one;
- the authority ledger is `off`: changes to grants and containment are written to the store and
  sent nowhere;
- content keys are held by the node (`MANTLE_MASTER_KEY_CUSTODY=lattice`, the default).

[OUTBOUND.md](OUTBOUND.md) lists every connection a node can open and how to turn each one off.

## Adding Origin later

Nothing in the store changes when Origin is added, and nothing is lost. The steps:

1. Run Origin (below) and place its public key in the node's trust: `origin-emit-anchor` prints a
   fragment to merge into `trust_anchors.origin` in the node's `KEYS_DIR/authority.manifest.json`.
2. Set `ORIGIN_URI` to Origin's address and restart the node. The ledger is now `record`: each
   change to reach goes to Origin as it is made, and Origin's receipt is kept beside it.
3. Co-sign what the node held before. At Origin, open a bootstrap credential
   (`POST /oracle/authority-ledger/bootstrap`, an hour at most), then on the node:

       python -m mantle.system.cosign_authority --dry-run
       python -m mantle.system.cosign_authority --ids > ids.txt
       # list the ids at Origin: origin.scripts.authority_bootstrap --unseen
       python -m mantle.system.cosign_authority --bootstrap-token-file bootstrap.token --ids-stdin < unseen.txt

   The pass sends each containment edge, key root and grant that has no receipt yet, keeps each
   receipt, and can be run again after any interruption: Origin answers an entry it already holds
   `unchanged`.

The node's own identity, the one `mantle-token` mints for, keeps working after the change: the node
still trusts its own key. People who sign in through Origin are new principals on the node. To
give one of them what the local identity holds, share it with them, as with anyone else.

### Threshold custody

Under `MANTLE_MASTER_KEY_CUSTODY=threshold`, each key is split in three: one share on the node, one
at Origin, one sealed to an offline escrow in a durable object store. No single host can open a
key. It is the step after co-signing (`mantle.system.split_master_keys`), and it needs:

- an isolated production node: `AGIENCE_PLANE=production`, a service user that is not root, no new
  privileges, and keys and store folders owned by that user with mode 0700. A laptop or any machine
  where one user can read every folder does not qualify, and the node refuses to start with
  threshold custody there, because the separation it claims would not exist;
- a durable object store (`CONTENT_DURABLE_BUCKET`) for the escrow share;
- Origin reachable whenever a key is opened (see below).

On a laptop, Origin co-signs the ledger, and the node keeps holding its keys.

## Getting Origin

Origin is a Python package, `agience-origin`, with its source at
[github.com/Agience/agience-origin](https://github.com/Agience/agience-origin):

    pip install agience-origin
    KEYS_DIR=/path/to/keys python -m uvicorn origin.main:app --host 127.0.0.1 --port 8080

It needs Python 3.11 or newer, and its `KEYS_DIR` must hold its keys before it starts; its README
covers them. Origin is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0-only),
or under a commercial licence for uses the AGPL does not fit (`COMMERCIAL_LICENSE.md` in its
repository). Mantle itself is Apache-2.0.

## Where Origin runs

A node names one Origin. Choose by who shares with whom:

- **No Origin.** One operator per node. Nothing is shared between nodes.
- **One Origin for a group.** Every node names the same Origin. Each person has one identity
  across the nodes, and every change to reach on every node is co-signed in one ledger. This is the
  setup for sharing between people.
- **An Origin per machine.** Each node has its own authority and its own identities. It gives a
  single operator co-signed history and a way to rehearse the steps above, and no sharing beyond
  that machine.

## While Origin cannot be reached

With the ledger in `record` (an Origin named, keys held by the node):

- Reads and writes go on.
- Each change to reach is written without a receipt. The node logs it at ERROR, as
  `ALARM authority ledger (record mode): ... not co-signed`. Such changes are not queued.
  `cosign_authority` co-signs them later, since it sends exactly what has no receipt.
- The operator lookup falls back to the node's own record and asks Origin again after 60 seconds.
- The ledger feed (every 5 seconds) and the check of reach against Origin (every 5 minutes) each
  log one line when Origin stops answering and one when it answers again, with no traceback.
- Tokens Origin issued earlier are still verified, from the anchor in `authority.manifest.json`.
  A new sign-in or a token refresh needs Origin.

Under threshold custody the node fails closed. A change to reach is refused unless Origin co-signs
it, and a key opens only with Origin's share. An opened key stays in memory for a few minutes at
most. Threshold custody is for nodes that can always reach their Origin.

## What Origin holds

- **People who sign in through it:** each person's account (email, username, display name,
  picture), their sign-in methods (password hash, passkeys, one-time codes), sessions and refresh
  tokens, and any external identities linked to them. People who sign in with a configured issuer
  are that issuer's: the node reads who they are from the token
  ([EXTERNAL-ISSUERS.md](EXTERNAL-ISSUERS.md)).
- **The authority ledger and its replica:** each change to reach as structure only. That means ids,
  the actions a grant allows, effect, state, expiry, an invite's target digest and claim limit, and
  the edge's mask. Never a name, note, label, address or content.
- **Under threshold custody:** one share of each key. A share alone reveals nothing of the key.
- **Clients:** OAuth clients and service accounts registered with it.

Origin never receives an artifact's content, title or metadata, and holds no search index.
