"""A test that reloads `mantle.config` under its own environment leaves the next test the config it
started with. Run in file order, the first test reloads under another issuer and the second sees
the issuer this module read at import, as every test that binds the issuer at import expects."""
import importlib

import mantle.config as cfg

ISSUER_AT_IMPORT = cfg.AUTHORITY_ISSUER
CONFIG_AT_IMPORT = dict(vars(cfg))


def test_a_test_may_reload_the_config_under_another_issuer(monkeypatch):
    monkeypatch.setenv("AGIENCE_NO_DOTENV", "1")
    monkeypatch.setenv("AUTHORITY_ISSUER", "https://elsewhere.invalid")
    importlib.reload(cfg)
    assert cfg.AUTHORITY_ISSUER == "https://elsewhere.invalid"


def test_the_next_test_sees_the_config_it_started_with():
    assert cfg.AUTHORITY_ISSUER == ISSUER_AT_IMPORT
    assert all(vars(cfg).get(k) is v for k, v in CONFIG_AT_IMPORT.items())
