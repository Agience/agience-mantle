"""The release tool runs the data migrations the installed Mantle declares (`mantle.release`, read
through the `agience.release` entry point), so every step it names is a module this build carries."""
import importlib.util
import shlex
import tomllib
from pathlib import Path

from mantle import release

ROOT = Path(__file__).resolve().parents[1]


def test_the_entry_point_names_the_declaration():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["entry-points"]["agience.release"] == {"migrations": "mantle.release"}


def test_every_declared_step_is_a_module_this_build_carries():
    for spec in (*release.MIGRATIONS, *release.ROLLBACK_MIGRATIONS):
        name = shlex.split(spec)[0]
        assert importlib.util.find_spec(name) is not None, f"{spec}: no module {name} in this build"


def test_the_core_moves_before_any_grant_is_dropped():
    steps = [shlex.split(s)[0] for s in release.MIGRATIONS]
    assert steps.index("mantle.core.migrate") < steps.index("mantle.system.drop_ungranteed_grants")


def test_titles_are_sealed_first_and_that_alone_has_a_reverse():
    """The operators' grant is additive, so an older Mantle reads it and it needs no reverse."""
    assert release.MIGRATIONS[0] == "mantle.system.seal_titles"
    assert "mantle.services.seed_provisioning.platform_operators" in release.MIGRATIONS
    assert release.ROLLBACK_MIGRATIONS == ("mantle.system.seal_titles --unseal",)


def test_credential_bodies_are_dropped_by_the_release():
    assert "mantle.system.drop_credential_bodies" in release.MIGRATIONS
