"""Sign in to a Mantle node as yourself, through the OIDC issuer it trusts, in your own browser.
The `mantle-login` console script.

    mantle-login --url https://mantle.example
    TOKEN=$(mantle-login --url https://mantle.example --print)

The node names its issuer in its protected-resource metadata (RFC 9728, `authorization_servers`).
This reads it, then the issuer's own discovery document, and signs in as a native app does (RFC
8252): it opens the issuer's sign-in page in the browser, and the issuer sends the code back to
this command on the loopback address, at `http://127.0.0.1:53134/callback`. PKCE (S256) binds the
code to this process, so a code seen anywhere else is worth nothing. The token is the issuer's,
naming the person, and the node verifies it as it verifies any token from that issuer
(EXTERNAL-ISSUERS.md). On a machine with no browser, open the printed address on one that has
it, with the port forwarded there (`ssh -L 53134:127.0.0.1:53134 HOST`).

The answer is kept owner-only in `~/.agience/logins/`, one file per node, with its refresh token.
`--print` prints an access token that is current, refreshed first when it is within `EARLY_S` of
expiry, for an HTTP MCP client's configuration or `MANTLE_TOKEN`; `mantle-import` reads it itself
for its `--url` when given no token.

The client is the one the issuer registered for this command, public, with that callback:
`agience-cli` by default, as Agience's own Origin lists it; another issuer's by `--client-id` (or
`MANTLE_LOGIN_CLIENT_ID`), and its port by `--port`. `--scope` (default `openid offline_access`)
and `--audience` (sent as `audience`, for an issuer that mints for an API by it) pass through.

Exit 0 once signed in (or with `--print`, a token printed); 1 when the issuer refuses or no answer
comes in time; 2 when there is nothing to sign in with (no issuer named, no authorization endpoint,
or with `--print` no sign-in kept).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from urllib.parse import parse_qs, urlencode, urlsplit

DEFAULT_URL = "http://127.0.0.1:8081"
DEFAULT_SCOPE = "openid offline_access"
CLIENT_ENV = "MANTLE_LOGIN_CLIENT_ID"
#: Agience's own command-line client, as Origin lists it with the callback below.
DEFAULT_CLIENT_ID = "agience-cli"
#: The loopback port the issuer sends the code to: one fixed port, since the client lists it whole.
CALLBACK_PORT = 53134
CALLBACK_PATH = "/callback"
#: How long the sign-in waits for the browser's answer.
WAIT_S = 600.0
#: Seconds before expiry at which a kept access token is refreshed rather than handed out.
EARLY_S = 60
PROTECTED_RESOURCE = "/.well-known/oauth-protected-resource"
SIGNED_IN_PAGE = (b"<!doctype html><meta charset=utf-8><title>Signed in</title>"
                  b"<p>Signed in. You can close this tab and go back to the terminal.")


class LoginError(RuntimeError):
    """The sign-in cannot go on; the message says why, in one line, and `code` is the exit."""

    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def logins_dir(home: Optional[Path] = None) -> Path:
    return Path(home or Path.home()) / ".agience" / "logins"


def kept_path(url: str, home: Optional[Path] = None) -> Path:
    """The file that keeps the sign-in for the node at `url`."""
    digest = hashlib.sha256(url.rstrip("/").encode("utf-8")).hexdigest()[:16]
    return logins_dir(home) / f"{digest}.json"


def _json(r) -> Dict[str, Any]:
    try:
        body = r.json()
    except ValueError:
        body = None
    return body if isinstance(body, dict) else {}


def discover(client, url: str) -> Dict[str, Any]:
    """The issuer the node at `url` names first, and its discovery document."""
    r = client.get(url.rstrip("/") + PROTECTED_RESOURCE)
    servers = (_json(r).get("authorization_servers") or []) if r.status_code == 200 else []
    if not servers:
        raise LoginError(f"{url} names no issuer to sign in with (no authorization_servers in "
                         f"{PROTECTED_RESOURCE}): set AGIENCE_TRUSTED_ISSUERS on the node", 2)
    issuer = str(servers[0]).rstrip("/")
    r = client.get(issuer + "/.well-known/openid-configuration")
    meta = _json(r) if r.status_code == 200 else {}
    if not meta.get("token_endpoint"):
        raise LoginError(f"{issuer} has no discovery document with a token endpoint", 2)
    if not meta.get("authorization_endpoint"):
        raise LoginError(f"{issuer} has no authorization endpoint to sign in at", 2)
    return {"issuer": issuer, **meta}


def _keep(url: str, token: Dict[str, Any], meta: Dict[str, Any], client_id: str,
          now: float, home: Optional[Path]) -> Dict[str, Any]:
    from mantle.key_files import private_dir, write_secret

    kept = {"url": url.rstrip("/"), "issuer": meta["issuer"],
            "token_endpoint": meta["token_endpoint"], "client_id": client_id,
            "access_token": token["access_token"],
            "refresh_token": token.get("refresh_token"),
            "expires_at": now + float(token.get("expires_in") or 3600)}
    private_dir(logins_dir(home))
    write_secret(kept_path(url, home), json.dumps(kept).encode("utf-8"))
    return kept


def pkce() -> tuple:
    """A PKCE verifier and its S256 challenge (RFC 7636)."""
    verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return verifier, base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


class Callback:
    """The loopback listener the issuer sends its answer to: bound before the browser opens, and
    answering one request at `CALLBACK_PATH` with the query it carried."""

    def __init__(self, port: int = CALLBACK_PORT) -> None:
        got: Dict[str, str] = {}
        done = threading.Event()

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 — http.server's name
                parts = urlsplit(self.path)
                if parts.path != CALLBACK_PATH or done.is_set():
                    self.send_error(404)
                    return
                got.update({k: v[0] for k, v in parse_qs(parts.query).items()})
                done.set()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(SIGNED_IN_PAGE)

            def log_message(self, *args: Any) -> None:
                pass

        try:
            self.server = HTTPServer(("127.0.0.1", port), Handler)
        except OSError as e:
            raise LoginError(f"cannot listen on 127.0.0.1:{port} for the sign-in's answer ({e})", 2)
        self.got, self.done = got, done
        self.redirect_uri = f"http://127.0.0.1:{self.server.server_port}{CALLBACK_PATH}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def wait(self, seconds: float) -> Dict[str, str]:
        try:
            if not self.done.wait(seconds):
                raise LoginError("no answer came from the browser in time; run mantle-login again")
            return dict(self.got)
        finally:
            self.server.shutdown()
            self.server.server_close()


def browser_login(client, url: str, client_id: str = DEFAULT_CLIENT_ID, *,
                  scope: str = DEFAULT_SCOPE, audience: str = "", port: int = CALLBACK_PORT,
                  out: Callable[[str], None] = print,
                  open_url: Callable[[str], Any] = webbrowser.open,
                  wait_s: float = WAIT_S, now: Callable[[], float] = time.time,
                  home: Optional[Path] = None) -> Dict[str, Any]:
    """Sign in to the node at `url` in the browser and keep the answer. Returns what is kept."""
    meta = discover(client, url)
    verifier, challenge = pkce()
    state = secrets.token_urlsafe(16)
    callback = Callback(port)
    ask = {"response_type": "code", "client_id": client_id, "redirect_uri": callback.redirect_uri,
           "scope": scope, "state": state, "code_challenge": challenge,
           "code_challenge_method": "S256", **({"audience": audience} if audience else {})}
    where = meta["authorization_endpoint"] + ("&" if "?" in meta["authorization_endpoint"] else "?") \
        + urlencode(ask)
    out(f"Sign in at {where}")
    try:
        open_url(where)
    except webbrowser.Error:
        pass                                   # no browser here: the printed address is the way
    got = callback.wait(wait_s)
    if got.get("state") != state:
        raise LoginError("the browser's answer was for another sign-in; run mantle-login again")
    if got.get("error") or not got.get("code"):
        raise LoginError(f"{meta['issuer']} ended the sign-in: {got.get('error') or 'no code'}")
    r = client.post(meta["token_endpoint"], data={"grant_type": "authorization_code",
                                                  "code": got["code"], "client_id": client_id,
                                                  "redirect_uri": callback.redirect_uri,
                                                  "code_verifier": verifier})
    answer = _json(r)
    if r.status_code != 200 or not answer.get("access_token"):
        raise LoginError(f"{meta['issuer']} refused the code: {answer.get('error') or r.status_code}")
    kept = _keep(url, answer, meta, client_id, now(), home)
    out(f"Signed in to {kept['url']} through {meta['issuer']}.")
    return kept


def current_token(url: str, client=None, *, now: Callable[[], float] = time.time,
                  home: Optional[Path] = None) -> Optional[str]:
    """An access token for the node at `url` from the kept sign-in, refreshed when it is within
    `EARLY_S` of expiry; None when no sign-in is kept for it. A refresh the issuer refuses because
    another process sharing the sign-in refreshed first takes the token that process kept."""
    path = kept_path(url, home)
    try:
        kept = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if now() < float(kept.get("expires_at") or 0) - EARLY_S:
        return kept["access_token"]
    if not kept.get("refresh_token"):
        raise LoginError(f"the sign-in to {url} has expired; run mantle-login again")
    import httpx

    own = client is None
    client = client or httpx.Client(timeout=30)
    try:
        r = client.post(kept["token_endpoint"], data={"grant_type": "refresh_token",
                                                      "refresh_token": kept["refresh_token"],
                                                      "client_id": kept["client_id"]})
    finally:
        if own:
            client.close()
    answer = _json(r)
    if r.status_code != 200 or not answer.get("access_token"):
        try:
            now_kept = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            now_kept = {}
        if now_kept.get("refresh_token") != kept["refresh_token"] and \
                now() < float(now_kept.get("expires_at") or 0) - EARLY_S:
            return now_kept["access_token"]
        raise LoginError(f"{kept['issuer']} refused the refresh ({answer.get('error') or r.status_code}); "
                         f"run mantle-login again")
    answer.setdefault("refresh_token", kept["refresh_token"])
    meta = {"issuer": kept["issuer"], "token_endpoint": kept["token_endpoint"]}
    return _keep(url, answer, meta, kept["client_id"], now(), home)["access_token"]


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="mantle-login", description=__doc__.splitlines()[0])
    ap.add_argument("--url", default=DEFAULT_URL, help="the node (default: %(default)s)")
    ap.add_argument("--client-id", default=None,
                    help=f"the client the issuer registered for this command "
                         f"(default: ${CLIENT_ENV}, else {DEFAULT_CLIENT_ID})")
    ap.add_argument("--port", type=int, default=CALLBACK_PORT,
                    help="the loopback port the client's callback names (default: %(default)s)")
    ap.add_argument("--scope", default=DEFAULT_SCOPE, help="(default: %(default)s)")
    ap.add_argument("--audience", default="", help="sent as `audience`, for an issuer that wants it")
    ap.add_argument("--print", dest="print_token", action="store_true",
                    help="print a current access token from the kept sign-in, and nothing else")
    args = ap.parse_args(argv)
    try:
        if args.print_token:
            token = current_token(args.url)
            if token is None:
                print(f"mantle-login: no sign-in kept for {args.url}; run mantle-login --url {args.url}",
                      file=sys.stderr)
                return 2
            print(token)
            return 0
        client_id = args.client_id or os.environ.get(CLIENT_ENV) or DEFAULT_CLIENT_ID
        import httpx

        with httpx.Client(timeout=30) as client:
            browser_login(client, args.url, client_id, scope=args.scope, audience=args.audience,
                          port=args.port)
        return 0
    except LoginError as e:
        print(f"mantle-login: {e}", file=sys.stderr)
        return e.code


if __name__ == "__main__":
    sys.exit(main())
