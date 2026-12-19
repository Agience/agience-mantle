"""B-9146: Mantle releases a credential for a card only to the persona the card's type names
(`"secrets_used_by"`), read from the type the persona publishes, never from a list in Mantle. A
type that names none releases nothing, a child type inherits its parent's, and a type naming a
persona no credential is sealed to is refused when it is published."""
from __future__ import annotations

from mantle.services import type_offers

MEMBER = "application/vnd.agience.channel-member+json"
CHILD = "application/vnd.agience.team-channel-member+json"
PLAIN = "application/vnd.agience.note+json"


def test_the_type_names_its_secrets_user_and_a_child_type_inherits_it():
    type_offers.set_definitions({
        MEMBER: {"content_type": MEMBER, "secrets_used_by": "iris"},
        CHILD: {"content_type": CHILD, "inherits": [MEMBER]},
        PLAIN: {"content_type": PLAIN},
    })
    assert type_offers.secrets_used_by(MEMBER) == "iris"
    assert type_offers.secrets_used_by(CHILD) == "iris"
    assert type_offers.secrets_used_by(PLAIN) is None, "a type that names none releases nothing"
    assert type_offers.secrets_used_by(None) is None


def test_a_type_naming_a_persona_no_credential_is_sealed_to_is_refused_and_releases_nothing():
    bad = {"content_type": MEMBER, "secrets_used_by": "astra"}
    assert type_offers.validate_shape(bad) == ["secrets_used_by must be one of lumen, iris"]
    type_offers.set_definitions({MEMBER: bad})
    assert type_offers.secrets_used_by(MEMBER) is None
