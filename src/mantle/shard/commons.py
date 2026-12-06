"""The commons principal: who the public commons is held by, never a person.

An unauthenticated reader acts as the commons, and a row the commons holds is public. An existing
store may still record the commons under an older name (`LEGACY_COMMONS`).
"""

COMMONS_PRINCIPAL = "common@ground"
LEGACY_COMMONS = ("anonymous@public",)


def is_commons_principal(who: str) -> bool:
    """True when `who` names the commons, by its name or an older one."""
    return str(who) == COMMONS_PRINCIPAL or str(who) in LEGACY_COMMONS
