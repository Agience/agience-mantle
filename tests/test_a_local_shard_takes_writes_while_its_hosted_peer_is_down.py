"""A client writes through the person's local shard while their hosted node is down, and the write
reaches the hosted node when it is back, its grants unchanged.

Two real nodes, each its own `mantle-serve` process with its own keys, on one mesh plane (a spool
directory) and with no connection between them. The hosted node holds the mesh authority key, which
signs the grants it sends; the local shard holds only its public half. Each runs its core's peer
round itself (`MANTLE_CORE_PEERING`, `mesh.core_plane`), with no Ember beside it.

The hosted node knows the Key type, as its Crystal's publish leaves it (here stored before it
starts). The owner makes a workspace there. The local shard pulls it, is enrolled from the hosted
node as the owner's home node (`mantle.system.enrol_home --node`, which brings the owner's keys and
the hosted node's types), and issues its owner a device credential (`mantle.system.device_credential`).
The owner signs in to the hosted node as a person (an Origin token: here the test signs it as Origin
would, under an issuer the hosted node trusts), since only a person's own sign-in enrols a home node.
With the hosted node stopped, a client signs in to the shard with that credential and writes a note
over MCP. When the hosted node starts again, its first round pulls the note.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .test_a_shard_without_origin_logs_no_traceback import SRC, _free_port

pytestmark = pytest.mark.skipif(os.name != "posix", reason="the nodes are stopped by signal")

#: The issuer the hosted node takes a person's own sign-in from, standing in for Origin.
ORIGIN = "http://origin.test"
WORKSPACE = "application/vnd.agience.workspace+json"
KEY_CT = "application/vnd.agience.key+json"
#: The Key type as Crystal publishes it: its token is stamped on create.
KEY_DEF = {"content_type": KEY_CT, "fields": {"token_hash": {"on_create": {
    "stamp": "token", "prefix": "agk_", "hint": "hint", "acts": "agent", "reach": "collections",
    "actions": "actions", "ends": "expires_at"}}}}

SEED_TYPES = """
import json, sys
from prism.trust.key_manager import init_encryption_key, init_nonce_secret
init_encryption_key(); init_nonce_secret()
from mantle.services import peer_signing, type_offers
peer_signing.init()
from mantle.db import backend
from mantle.services.system_identity import system_acting_context
with system_acting_context(scope="platform.types"):
    print(type_offers.publish(backend.store_handle(), "crystal", json.loads(sys.argv[1])))
"""


class _Node:
    """One node: its keys made once, then served, stopped and served again on the same data."""

    def __init__(self, root: Path, extra: dict):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ORIGIN", "AUTHORITY", "MANTLE_", "AGIENCE_", "CONTENT_",
                                    "EMBER_", "PYTEST"))}
        env.update(PYTHONPATH=os.pathsep.join(p for p in (SRC, os.environ.get("PYTHONPATH")) if p),
                   AGIENCE_BASE_DIR=str(root), KEYS_DIR=str(root / "keys"),
                   MANTLE_LATTICE_PATH=str(root / "mantle.db"), MANTLE_CELL_STORE="file",
                   MANTLE_SSE_STORE="file", AWS_EC2_METADATA_DISABLED="true",
                   PYTHONUNBUFFERED="1", **extra)
        self.env = env
        self.py = sys.executable
        self.run("mantle.scripts.dev_init_keys", "--keys-dir", str(root / "keys"))
        self.token = self.run("mantle.scripts.dev_mint_token", "--keys-dir", str(root / "keys"),
                              "--token-only").strip()
        self.port = _free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None
        self._log = None

    def run(self, module: str, *args: str, check: bool = True) -> str:
        out = subprocess.run([self.py, "-m", module, *args], env=self.env, capture_output=True,
                             text=True, timeout=300)
        if check and out.returncode != 0:
            raise AssertionError("%s failed (%d):\n%s%s" % (module, out.returncode, out.stdout,
                                                          out.stderr))
        return out.stdout

    def script(self, source: str, *args: str) -> str:
        out = subprocess.run([self.py, "-c", source, *args], env=self.env, capture_output=True,
                             text=True, timeout=300)
        assert out.returncode == 0, out.stdout + out.stderr
        return out.stdout

    def start(self) -> "_Node":
        import urllib.request
        self._log = open(self.root / "serve.log", "a", encoding="utf-8")
        self.proc = subprocess.Popen([self.py, "-m", "mantle.scripts.serve", "--port",
                                      str(self.port)], env=self.env, stdout=self._log,
                                     stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 120
        while True:
            try:
                urllib.request.urlopen(self.base + "/health", timeout=2)
                return self
            except Exception:
                if self.proc.poll() is not None or time.monotonic() > deadline:
                    raise AssertionError("the node did not start:\n" + self.log())
                time.sleep(0.3)

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10)
        if self._log is not None:
            self._log.close()
        self.proc = self._log = None

    def log(self) -> str:
        if self._log is not None:
            self._log.flush()
        return (self.root / "serve.log").read_text(encoding="utf-8", errors="replace")

    def tool(self, name: str, arguments: dict, token: str) -> dict:
        import urllib.error
        import urllib.request
        req = urllib.request.Request(
            self.base + "/mcp", method="POST",
            data=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                             "params": {"name": name, "arguments": arguments}}).encode(),
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                     "Accept": "application/json, text/event-stream"})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                answer = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            raise AssertionError("%s -> %d: %s" % (name, exc.code, exc.read()[:500])) from None
        assert "result" in answer, answer
        result = answer["result"]
        text = result["content"][0]["text"]
        if result.get("isError"):
            raise LookupError(text[:500])
        return json.loads(text)


def _person_token(keys_dir: Path, dev_token: str) -> str:
    """A person's Origin token for the dev token's subject: the node's own key is also trusted as
    Origin's (the manifest's `origin` anchor), and the token is signed under ORIGIN, addressed to
    Mantle, as Origin signs one."""
    import base64
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from mantle.scripts.dev_mint_token import _b64url, _load_private_key
    from mantle.services.jwk_thumbprint import rsa_public_jwk, thumbprint

    path = keys_dir / "authority.manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["trust_anchors"]["origin"] = manifest["trust_anchors"]["mantle"]
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    seg = dev_token.split(".")[1]
    sub = json.loads(base64.urlsafe_b64decode(seg + "=" * (-len(seg) % 4)))["sub"]
    key = _load_private_key(keys_dir)
    now = int(time.time())

    def _part(obj) -> str:
        return _b64url(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode())

    signing = "%s.%s" % (_part({"alg": "RS256", "typ": "JWT",
                                "kid": thumbprint(rsa_public_jwk(key.public_key()))}),
                         _part({"iss": ORIGIN, "sub": sub, "aud": "mantle", "iat": now,
                                "exp": now + 3600}))
    return signing + "." + _b64url(key.sign(signing.encode(), padding.PKCS1v15(),
                                            hashes.SHA256()))


def _until(what, check, timeout=90.0, every=1.0):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            got = check()
            if got:
                return got
        except (LookupError, AssertionError) as exc:
            last = exc
        time.sleep(every)
    pytest.fail("%s: not within %d s (%s)" % (what, timeout, last))


def test_a_write_through_the_local_shard_while_the_hosted_node_is_down_reaches_it_on_return(
        tmp_path):
    key = Ed25519PrivateKey.generate()
    held = tmp_path / "authority.key"
    held.write_text(key.private_bytes(ser.Encoding.Raw, ser.PrivateFormat.Raw,
                                      ser.NoEncryption()).hex())
    pub = key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw).hex()
    mesh = {"MANTLE_CORE_PEERING": "1", "MANTLE_MESH_SPOOL_DIR": str(tmp_path / "plane"),
            "MANTLE_MESH_AUTHORITY_PUB": pub}

    hosted = _Node(tmp_path / "hosted", {**mesh, "EMBER_NODE_ID": "hosted",
                                         "MANTLE_MESH_AUTHORITY_KEY": str(held),
                                         "AUTHORITY_ISSUER": ORIGIN})
    hosted.script(SEED_TYPES, json.dumps([KEY_DEF]))
    local = _Node(tmp_path / "local", {**mesh, "EMBER_NODE_ID": "local"})
    owner = _person_token(hosted.root / "keys", hosted.token)
    try:
        hosted.start()
        space = hosted.tool("create_artifact", {"name": "Notes", "content_type": WORKSPACE},
                            owner)["id"]
        grants_before = hosted.tool("list_grants", {"resource_id": space}, owner)

        # The local shard: enrolled from the hosted node as the owner's home node, its core
        # brought in line by its own round, and a device credential issued to the owner.
        local.start()
        token_file = tmp_path / "owner.token"
        token_file.write_text(owner)
        local.stop()
        print(local.run("mantle.system.enrol_home", "--source", hosted.base, "--token-file",
                        str(token_file), "--identity-file", str(local.root / "lane.id"),
                        "--node", "local"))
        local.start()
        # A credential reaches the roots the owner holds on the core when it is issued, and the
        # round may bring the owner's first root before the workspace: issued until one reads it.
        device = tmp_path / "device.token"

        def issued_reaching_the_workspace():
            local.run("mantle.system.device_credential", "--out", str(device))
            token = device.read_text().strip()
            local.tool("get_artifact", {"artifact_id": space}, token)
            return token

        credential = _until("the shard's round brings the owner's workspace and a credential "
                            "issued then reaches it", issued_reaching_the_workspace,
                            timeout=90, every=3)
        assert credential.startswith("agk_")

        # The hosted node goes down; the client signs in to the shard and writes.
        hosted.stop()
        note = local.tool("create_artifact", {"name": "Written offline",
                                              "content_type": "text/markdown",
                                              "content": "while the hosted node was down",
                                              "container_id": space}, credential)["id"]
        assert local.tool("get_artifact", {"artifact_id": note}, credential)["content"] == \
            "while the hosted node was down"

        # Back up, the hosted node's first round pulls the note; the grants are as they were.
        hosted.start()
        got = _until("the hosted node reads the note written while it was down",
                     lambda: hosted.tool("get_artifact", {"artifact_id": note}, owner),
                     timeout=90, every=2)
        assert got["content"] == "while the hosted node was down"
        assert hosted.tool("list_grants", {"resource_id": space}, owner) == grants_before
    except BaseException:
        for n in (hosted, local):
            print("=== %s ===\n%s" % (n.root.name, n.log()[-4000:]))
        raise
    finally:
        hosted.stop()
        local.stop()
