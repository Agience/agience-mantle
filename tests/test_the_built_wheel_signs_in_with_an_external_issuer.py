"""The built wheel, installed in a fresh environment and started with `mantle-serve`, signs a person in
with an external OIDC issuer's own token, which no key of the node's mints.

The issuer is a local https JWKS server with a test key; the shard names it in
`AGIENCE_TRUSTED_ISSUERS` and nothing else. The shard boots on the keyset the wheel's own
`mantle-init-keys` writes, and no user token is minted with it. A fresh token for the shard's audience is let in. A
token for another audience, an expired one, one from an issuer the shard does not name, and one
signed by a key the JWKS does not hold are each refused with 401. A key the issuer rotates in is
taken without a restart, once the refetch spacing (`_JWKS_MIN_REFETCH_S`) has passed. The same
shard with the issuer setting removed refuses the issuer's token.
"""
from __future__ import annotations

import base64
import datetime
import importlib.util
import ipaddress
import json
import os
import shutil
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from jose import jwt

REPO = Path(__file__).resolve().parents[1]
AUDIENCE = "api://agience-local"
#: The spacing between JWKS fetches for one issuer (`oidc._JWKS_MIN_REFETCH_S`), with room.
REFETCH_WAIT_S = 45.0


def _b64u(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _key(kid: str):
    """A signing key and its public half as a JWK."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption()).decode()
    n = key.public_key().public_numbers()
    return pem, {"kty": "RSA", "alg": "RS256", "use": "sig", "kid": kid,
                 "n": _b64u(n.n.to_bytes((n.n.bit_length() + 7) // 8, "big")),
                 "e": _b64u(n.e.to_bytes((n.e.bit_length() + 7) // 8, "big"))}


def _token(pem, iss, kid, aud=AUDIENCE, exp_in=3600, sub="00u-person-1"):
    now = int(time.time())
    return jwt.encode({"sub": sub, "iss": iss, "aud": aud, "iat": now - 5, "exp": now + exp_in}, pem, "RS256",
                      headers={"kid": kid})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _tls(tmp: Path):
    """A self-signed certificate for 127.0.0.1: the file the shard trusts, and the server's context."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(hours=1))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                           critical=False)
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256()))
    cert_file, key_file = tmp / "idp.pem", tmp / "idp.key"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(str(cert_file), str(key_file))
    return cert_file, ctx


class _Issuer:
    """A local https issuer that serves its JWKS at /keys; `keys` is what it serves now."""

    def __init__(self, tmp: Path):
        self.keys: list = []
        self.cert, ctx = _tls(tmp)
        me = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != "/keys":
                    self.send_error(404)
                    return
                body = json.dumps({"keys": me.keys}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True)
        self.url = "https://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture(scope="module")
def wheel_env(tmp_path_factory):
    """A fresh environment holding the wheel built from this checkout: its own site-packages come before
    the host's, so `mantle` is the wheel's, and the host's packages give it its dependencies."""
    tmp = tmp_path_factory.mktemp("wheel")
    tree, dist = tmp / "tree", tmp / "dist"
    tree.mkdir()
    dist.mkdir()
    for name in ("pyproject.toml", "setup.py", "setup.cfg", "MANIFEST.in", "README.md", "LICENSE"):
        if (REPO / name).is_file():
            shutil.copy2(REPO / name, tree / name)
    shutil.copytree(REPO / "src", tree / "src",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "build", "dist"))
    built = subprocess.run([sys.executable, "-c", "import sys, setuptools.build_meta as b; b.build_wheel(sys.argv[1])",
                            str(dist)], cwd=str(tree), capture_output=True, text=True, timeout=600)
    assert built.returncode == 0, "the wheel did not build:\n" + (built.stdout + built.stderr)[-3000:]
    wheel = next(dist.glob("agience_mantle-*.whl"))
    venv = tmp / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", str(venv)], check=True)
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    python = bin_dir / ("python.exe" if os.name == "nt" else "python")
    if importlib.util.find_spec("pip"):
        install = [sys.executable, "-m", "pip", "--python", str(python), "install", "-q", "--no-deps", "--no-index"]
    else:
        uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
        install = [uv, "pip", "install", "-q", "--offline", "--no-deps", "--python", str(python)]
    installed = subprocess.run(install + [str(wheel)], capture_output=True, text=True, timeout=600)
    assert installed.returncode == 0, "the wheel did not install:\n" + (installed.stdout + installed.stderr)[-3000:]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    # The host's packages, wherever this interpreter finds them (a CI overlay, the sibling checkouts on
    # PYTHONPATH, a site-packages that also holds an installed `mantle`), go after the environment's own
    # site-packages, so `mantle` is the wheel's. Only this checkout's own paths are left out, so its source
    # is never imported in place of the wheel.
    site_dir = Path(subprocess.run([str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                                   env=env, capture_output=True, text=True, check=True).stdout.strip())
    here = REPO.resolve()
    host = [p for p in sys.path if p and Path(p).is_dir() and not Path(p).resolve().is_relative_to(here)]
    (site_dir / "zz_host_packages.pth").write_text("\n".join(host) + "\n", encoding="utf-8")
    where = subprocess.run([str(python), "-c", "import mantle; print(mantle.__file__)"], env=env, cwd=str(tmp),
                           capture_output=True, text=True, check=True).stdout.strip()
    assert Path(where).resolve().is_relative_to(venv.resolve()), "mantle is the wheel's, not the checkout's: %s" % where
    serve = bin_dir / ("mantle-serve.exe" if os.name == "nt" else "mantle-serve")
    init_keys = bin_dir / ("mantle-init-keys.exe" if os.name == "nt" else "mantle-init-keys")
    assert serve.exists() and init_keys.exists(), "the wheel installs mantle-serve and mantle-init-keys"
    return serve, env


def _start(serve: Path, env: dict, tmp: Path, issuers):
    """mantle-serve on a fresh store and the boot keyset `mantle-init-keys` writes; issuers None leaves the
    setting unset."""
    keys = tmp / "keys"
    init_keys = serve.with_name(serve.name.replace("mantle-serve", "mantle-init-keys"))
    subprocess.run([str(init_keys), "--keys-dir", str(keys)], env=env, cwd=str(tmp), check=True,
                   capture_output=True)
    port = _free_port()
    child_env = dict(env, MANTLE_LATTICE_PATH=str(tmp / "shard.db"), KEYS_DIR=str(keys))
    child_env.pop("AGIENCE_TRUSTED_ISSUERS", None)
    if issuers is not None:
        child_env["AGIENCE_TRUSTED_ISSUERS"] = json.dumps(issuers)
    log = (tmp / "serve.log").open("wb")
    proc = subprocess.Popen([str(serve), "--port", str(port)], env=child_env, cwd=str(tmp), stdout=log,
                            stderr=subprocess.STDOUT)
    base = "http://127.0.0.1:%d" % port
    end = time.monotonic() + 90
    while time.monotonic() < end:
        if proc.poll() is not None:
            break
        try:
            httpx.get(base + "/", timeout=2)
            return proc, base
        except httpx.HTTPError:
            time.sleep(0.5)
    proc.kill()
    raise AssertionError("mantle-serve did not start:\n" + _log(tmp))


def _log(tmp: Path) -> str:
    """The end of the shard's log, for a failure message."""
    return (tmp / "serve.log").read_text(errors="replace")[-3000:]


def _status(base: str, token: str) -> int:
    """The status of one request that needs a signed-in caller."""
    return httpx.get(base + "/artifacts/00000000-0000-0000-0000-000000000000",
                     headers={"Authorization": "Bearer " + token}, timeout=10).status_code


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the wheel needs Python 3.11")
def test_the_installed_wheel_trusts_only_the_issuer_it_names_and_takes_a_rotated_key(wheel_env, tmp_path):
    serve, env = wheel_env
    idp = _Issuer(tmp_path)
    first_pem, first = _key("idp-key-1")
    idp.keys = [first]
    env = dict(env, SSL_CERT_FILE=str(idp.cert))
    conf = [{"issuer": idp.url, "audience": AUDIENCE, "jwks_uri": idp.url + "/keys"}]
    proc, base = _start(serve, env, tmp_path, conf)
    try:
        assert _status(base, "not-a-token") == 401, "the probe route needs a signed-in caller"
        assert _status(base, _token(first_pem, idp.url, "idp-key-1")) != 401, \
            "a fresh token for the audience:\n" + _log(tmp_path)
        loaded = time.monotonic()
        assert _status(base, _token(first_pem, idp.url, "idp-key-1", aud="another-app")) == 401
        assert _status(base, _token(first_pem, idp.url, "idp-key-1", exp_in=-60)) == 401
        assert _status(base, _token(first_pem, "https://127.0.0.1:1/unknown", "idp-key-1")) == 401
        stray_pem, _ = _key("idp-key-1")
        assert _status(base, _token(stray_pem, idp.url, "idp-key-1")) == 401, "a key the JWKS does not hold"

        rotated_pem, rotated = _key("idp-key-2")
        idp.keys = [rotated]
        token = _token(rotated_pem, idp.url, "idp-key-2")
        got = 401
        while got == 401 and time.monotonic() - loaded < REFETCH_WAIT_S:
            time.sleep(2)
            got = _status(base, token)
        assert got != 401, "the rotated key is taken without a restart"
        assert proc.poll() is None, "the same process served it"
    finally:
        proc.terminate()
        proc.wait(15)
        idp.close()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="the wheel needs Python 3.11")
def test_without_the_issuer_setting_the_installed_wheel_refuses_its_token(wheel_env, tmp_path):
    serve, env = wheel_env
    idp = _Issuer(tmp_path)
    pem, jwk = _key("idp-key-1")
    idp.keys = [jwk]
    proc, base = _start(serve, dict(env, SSL_CERT_FILE=str(idp.cert)), tmp_path, None)
    try:
        assert _status(base, _token(pem, idp.url, "idp-key-1")) == 401
    finally:
        proc.terminate()
        proc.wait(15)
        idp.close()
