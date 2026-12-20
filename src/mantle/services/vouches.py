"""Vouches in the store, and the trust distance each reader reads from them (architecture section 59).

A vouch is recorded as an artifact (`mantle.vouch.VOUCH_CONTENT_TYPE`) holding the signed statement
(`statement`), linked ``to`` the person artifact it is about, in a collection of the voucher's: as
visible as its author makes it. Only a statement the voucher's own passkey signed is recorded, and
only by the voucher. A vouch counts only as the artifact its voucher made, so a copy of the statement
stored by anyone else counts for nothing, and deleting it revokes it.

A reader's graph is built from the vouches the reader can read, each checked again from its voucher's
published keys: a vouch's person names the principals its voucher's own same-as joins give it
(`person_share.signed_in_principals`), as a share to the person does, but only through joins the
reader reads, so distance tells a reader no sign-in they could not read otherwise. Nothing here
writes a grant or changes reach.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Set

from mantle import vouch as _vouch
from mantle.core.service import NotFound
from mantle.services import person_share
from mantle.services.principal import PERSON_CONTENT_TYPE
from mantle.slip import SlipRefused, published_keys

KeysOf = Callable[[str], Dict]


def _keys(person: str) -> Dict:
    from mantle.services.agent_slip import published
    return published(person)


def _key_lookup(keys_of: KeysOf) -> Callable[[str, Optional[str]], object]:
    cache: Dict[str, Dict] = {}

    def key_of(who: str, credential: Optional[str]):
        if who not in cache:
            cache[who] = keys_of(who)
        return published_keys(cache[who])[credential]
    return key_of


def _rp(keys_of: KeysOf, who: str) -> str:
    return str(keys_of(who).get("rp_id") or "")


def record(principal: str, box: str, statement: Dict, *, keys_of: Optional[KeysOf] = None) -> Dict:
    """``statement``, signed by ``principal``'s own passkey, recorded in ``box`` and linked ``to`` its
    person artifact. `SlipRefused` for a statement that does not verify, that someone else signed, or
    that names no person artifact ``principal`` reads."""
    keys_of = keys_of or _keys
    if statement.get("voucher") != principal:
        raise SlipRefused("a person vouches only as themselves")
    _vouch.verify(statement, _key_lookup(keys_of), _rp(keys_of, principal))
    session = person_share._session(principal)
    try:
        person = session.read(statement["person"])
    except NotFound:
        person = {}
    if person.get("content_type") != PERSON_CONTENT_TYPE:
        raise SlipRefused("a vouch names a person artifact its voucher can read")
    made = session.create(content_type=_vouch.VOUCH_CONTENT_TYPE, parent=box, context={
        "title": "vouch", "relation": "vouch", "how": statement["how"], "statement": statement})
    session.link(made["id"], "to", statement["person"])
    return made


def graph(reader: str, *, keys_of: Optional[KeysOf] = None) -> Dict[str, Set[str]]:
    """Each voucher, among the vouches ``reader`` can read, and the principals their vouches name."""
    keys_of = keys_of or _keys
    session = person_share._session(reader)
    key_of = _key_lookup(keys_of)
    out: Dict[str, Set[str]] = {}
    for v in session.visible([_vouch.VOUCH_CONTENT_TYPE]):
        st = (v.get("context") or {}).get("statement") or {}
        voucher, person = st.get("voucher"), st.get("person")
        if (v.get("created_by") != voucher
                or person not in {e["id"] for e in session.links(v["id"], "out") if e.get("relationship") == "to"}):
            continue
        try:
            _vouch.verify(st, key_of, _rp(keys_of, voucher))
        except (SlipRefused, KeyError):
            continue
        out.setdefault(voucher, set()).update(p for link, p in person_share.signed_in_principals(voucher, person)
                                              if _reads(session, link, p))
    return out


def _reads(session, link: str, principal: str) -> bool:
    """The session's principal reads the join ``link`` and, through it, the handle naming ``principal``."""
    return session.reach.can(link, "read") and any(
        h.get("relationship") == "of" and (h.get("context") or {}).get("value") == principal
        for h in session.links(link, "out"))


def distance(reader: str, of: str, *, keys_of: Optional[KeysOf] = None) -> Optional[int]:
    """How far the sign-in ``of`` is from ``reader`` (`vouch.trust_distance`): 1, 2, or None."""
    return _vouch.trust_distance(reader, of, graph(reader, keys_of=keys_of or _keys))
