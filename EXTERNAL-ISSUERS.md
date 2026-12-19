# Signing in with an external issuer

A Mantle node, a single-user local shard included, signs people in with tokens from your own OIDC
issuer. The issuer mints the token and signs it with its own key. No key of the node's mints a
user token. The node still needs its keyset to boot (`mantle-init-keys`), because it encrypts its
own store with it.

## Configure the issuer

Name the issuer in `AGIENCE_TRUSTED_ISSUERS`, a JSON array with one entry per issuer:

```bash
AGIENCE_TRUSTED_ISSUERS='[{"issuer": "https://idp.example.com/oauth2/default",
                           "audience": "api://agience-local"}]'
```

| Field | Meaning |
|---|---|
| `issuer` | the token's `iss`, exactly as the issuer writes it |
| `audience` | the token's `aud`: the API or client id the issuer mints for this node. Required: a token from an issuer with no audience bound is refused, so a token minted for another application is never taken here |
| `jwks_uri` or `jwks` | where the signing keys are: a URL, or the keys inline. Leave both out and the node finds them by discovery, at `<issuer>/.well-known/openid-configuration` |
| `subject_claim` | which claim names the person: `sub` (the default) or `email`. Any other value means the issuer is not trusted |
| `namespace` | a fixed tenant name, so the people keep their ids if the issuer's URL changes |

The node fetches keys only over https, and only from the issuer's own origin or one named in
`MANTLE_JWKS_FETCH_ALLOWLIST`. It caches them for an hour and fetches again when a token names a
key it has not seen, at most once every 30 seconds, so a key the issuer rotates in is taken
without a restart.

At startup each configured issuer becomes an issuer artifact in the store. The node trusts an
issuer while it is configured and its artifact is live, so archiving the artifact withdraws trust
without a restart.

## One contract for every issuer

Origin is one issuer among them. Its tokens go through the same verifier as a configured issuer's,
with its keys from the node's authority manifest instead of a fetch, and are addressed to the node
(`aud` `mantle`). A node that trusts only configured issuers runs with no Origin: who a person is
comes from the token alone, and the node asks no identity service.

An agent acting for a person presents the token its issuer's token exchange (RFC 8693) gave it:
the person in `sub`, the agent in `act.sub`. The node verifies it as it verifies a sign-in: the
caller is the person, and the agent is kept as the actor. The node runs no token exchange and
signs no delegation of its own.

## What the node checks

Every request's token must:

- be signed by a key the issuer publishes (RS256, RS384, RS512 or ES256);
- carry the configured `iss` and `aud`;
- be unexpired. The node allows no leeway past `exp`.

A token that fails any check is a 401.

## Who the person is

The person's Agience id is derived from the token, never looked up, so the node needs no
identity service:

- `subject_claim: "sub"`: the id is derived from the issuer's tenant and `sub`. Two issuers that
  happen to use the same `sub` give two different people.
- `subject_claim: "email"`: the id is derived from the tenant and the `email` claim, lower-cased.
  The node takes the address only when the token says `email_verified: true`. A token with no
  verified `email` names no one and is refused. Use this when one person signs in through more
  than one client of the same issuer with different `sub` values. Choose it only for an issuer
  that never gives an address to a second person.

Changing `subject_claim` or `namespace` for an issuer gives its people new ids, and their grants
stay with the old ones.

A `groups` claim names the person's groups at the issuer. A grant to one of those groups reaches
the person until the token expires.

## Token lifetimes and refresh

The node holds no session and no refresh token. It reads each request's access token on its own,
and takes any token that is still unexpired. It does not cap a token's lifetime, so set it at the
issuer:

- Access tokens: 5 to 60 minutes. A person removed at the issuer, or taken out of a group, keeps
  what their current token allows until it expires.
- Refresh: the client refreshes with the issuer (a refresh token, or a new authorization code
  flow with PKCE) and sends the new access token. Nothing about refresh reaches the node.

## Signing in from a command line

`mantle-login` gets a person their own token from the issuer, signed in in their own browser, as a
native app signs in (RFC 8252). It reads the issuer the node names (its
`/.well-known/oauth-protected-resource`), then the issuer's discovery document, opens the issuer's
sign-in page, and takes the code the issuer sends back to `http://127.0.0.1:53134/callback`,
bound to it by PKCE:

```bash
mantle-login --url https://mantle.example --client-id CLIENT_ID
# Sign in at https://idp.example.com/authorize?...
```

`CLIENT_ID` is the public client the issuer registered for this command with that callback
(`MANTLE_LOGIN_CLIENT_ID` sets it once; Agience's own Origin lists `agience-cli`, the default).
`--port` names another callback port. On a machine with no browser, open the printed address on one
that has it, with the port forwarded (`ssh -L 53134:127.0.0.1:53134 HOST`). Add `--audience` when
the issuer mints for an API by an `audience` parameter, and ask for `offline_access` (in the
default scope) so a refresh token comes back.

The token and its refresh token are kept owner-only in `~/.agience/logins/`, one file per node.
`mantle-import --url URL` uses it when given no token, and refreshes it a minute before it expires.
For an HTTP MCP client, or anything else that takes a bearer token:

```bash
TOKEN=$(mantle-login --url https://mantle.example --print)
```

## Delegation (RFC 8693)

A client that acts for a person exchanges the person's token at the issuer (RFC 8693 token
exchange) for one addressed to this node's audience. In the exchanged token, `sub` is the person
and `act.sub` is the client. The node records the client as the actor on the request, and holds
the token to two limits: what the person's grants allow, and the actions its scopes name.

The token's `scope` claim (space-separated, or a `scp` list) names one action per scope:

| Scope | Action |
|---|---|
| `agience:create` | make an artifact inside one the person may add to |
| `agience:read` | read and list |
| `agience:update` | change an artifact |
| `agience:delete` | delete or move to Trash |
| `agience:evict` | take a member out of a collection |
| `agience:invoke` | run an artifact's operation |
| `agience:add` | place an existing artifact in a collection |
| `agience:share` | grant others access |
| `agience:admin` | change an artifact's settings and who administers it |

Other scopes name no action. A token whose scopes do not name `agience:read` reaches nothing, and
is refused with 401, since every request reads. Any other action its scopes leave out answers 404,
as an artifact the person does not reach does. Grant a client only the scopes it needs: a client
that only reads gets `agience:read`.

The exchanged token is checked like any other: the issuer's signature, its `iss`, the configured
`aud`, and `exp`. Give exchanged tokens the same short lifetime as the person's own.
