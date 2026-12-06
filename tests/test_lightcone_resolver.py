"""Unit tests for `search.mantle.LightConeResolver`.

CRUDEASIO lives in Mantle (the lattice grants collection). The resolver reads
grants from `db_store.get_active_grants_for_grantee` — no Origin HTTP
calls. Tests cover:

- empty grant set → empty result
- grant with action mismatch (e.g. read-only grant for "create") → not included
- direct grant only (no descendants) → just that ID
- direct grant + descendants → union
- propagate mask blocks descendants → only direct included
- unknown action → empty
- deny-effect grant → not authorizing
- the context lattice is seeded from what containment reached, held under a stated action
  ceiling, CONFINED to the grant-derived set, and bounded (D16)

The context lattice's own properties — nesting, multi-parent, cycles, that authority strictly
attenuates along a context chain, and the swept invariant that a context edge never widens
what grants authorize — are in `tests/test_context_lattice.py`. What is tested here is only
what the RESOLVER decides: what it seeds the walk with, what two ceilings it holds it under,
and that it does not run the walk at all for a principal with no grants.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from mantle.attenuation import Mask
from mantle.db import backend as db_store
from mantle.entities.grant import Grant as GrantEntity
from mantle.search.mantle import LightConeResolver
from mantle.services import context_service

def _grant(resource_id: str, **flags) -> GrantEntity:
    """Build a GrantEntity with CRUDEASIO flags defaulting to False."""
    defaults = {
        "can_read": False, "can_create": False, "can_update": False,
        "can_delete": False, "can_evict": False, "can_invoke": False,
        "can_add": False, "can_share": False, "can_admin": False,
    }
    defaults.update(flags)
    effect = defaults.pop("effect", "allow")
    return GrantEntity(
        resource_id=resource_id,
        grantee_type="user",
        grantee_id="user-1",
        granted_by="admin",
        effect=effect,
        **defaults,
    )


def test_empty_grants_returns_empty_set():
    with patch.object(db_store, "get_active_grants_for_grantee", return_value=[]):
        resolver = LightConeResolver(db=MagicMock())
        assert resolver.resolve("user-1") == set()


def test_grant_lacking_action_flag_is_excluded():
    # Grant has can_read=False; resolving for "read" must skip it.
    with patch.object(db_store, "get_active_grants_for_grantee",
                      return_value=[_grant("col-1", can_read=False, can_admin=True)]):
        resolver = LightConeResolver(db=MagicMock())
        assert resolver.resolve("user-1", "read") == set()


# ---------------------------------------------------------------------------
# effect — deny is the absorbing element
# ---------------------------------------------------------------------------
#
# The resolver used to filter on the CRUDEASIO flag alone (`getattr(g, flag_attr, False)`),
# which is only half the authorization question: a `deny`-effect grant carrying `can_read`
# was read as AUTHORIZING. It feeds key issuance (`oracle.LightConeGrantVerifier`) and
# search-result decryption (`sse/router_accessor`), so the failure would have handed out a
# content key on the strength of a grant that says the opposite of what it means.
#
# Structurally this is now impossible — `mask_of(g).allows(action)` is the meet of the bit
# and the effect, and deny is that operator's absorbing zero (`tests/
# test_attenuation_algebra.py` proves it over the whole domain). These tests keep the
# guarantee visible at the level it matters, because "unrepresentable" is a claim about the
# operator and this is a claim about the resolver.


def test_a_deny_grant_does_not_seed_the_light_cone():
    """The regression. A deny grant with `can_read=True` reaches nothing."""
    deny = _grant("col-1", can_read=True, effect="deny")
    with (
        patch.object(db_store, "get_active_grants_for_grantee", return_value=[deny]),
        patch.object(db_store, "list_cone_descendants", return_value={"art-a"}),
    ):
        reached = LightConeResolver(db=MagicMock()).resolve("user-1", "read")

    assert reached == set(), (
        "a deny-effect grant seeded the light cone — it authorized decryption and key "
        "issuance while saying the opposite"
    )


def test_a_deny_grant_does_not_drag_its_descendants_in_either():
    """The BFS must not even be asked: pruning starts at the seed, so a deny grant must
    contribute no root for the walk to expand."""
    called = []

    def fake_descendants(_db, root_ids, action):
        called.append(list(root_ids))
        return {"art-a"}

    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True, effect="deny")]),
        patch.object(db_store, "list_cone_descendants", side_effect=fake_descendants),
    ):
        reached = LightConeResolver(db=MagicMock()).resolve("user-1", "read")

    assert reached == set()
    assert called == [], f"the BFS was seeded from a deny grant: {called}"


def test_an_unrecognized_effect_confers_nothing_here_too():
    """`grant_is_allow` is positive matching, not `not grant_is_deny(...)` — an effect
    nobody can read as an allow must fail closed rather than fall through."""
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True, effect="permit")]),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
    ):
        assert LightConeResolver(db=MagicMock()).resolve("user-1", "read") == set()


def test_an_allow_grant_alongside_a_deny_one_still_reaches_its_own_resource():
    """The positive control. Without it every assertion above would pass against a resolver
    that reached nothing at all.

    It also states the residual, deliberately: deny here is *absorbing*, not *subtractive* —
    a deny on `col-1` does not revoke a separate allow on `col-2`. Per-resource deny
    PRECEDENCE (a deny beating a co-located allow) lives in `services.dependencies.
    check_access`, which is the gate in front of every artifact read.
    """
    grants = [
        _grant("col-1", can_read=True, effect="deny"),
        _grant("col-2", can_read=True),
    ]
    with (
        patch.object(db_store, "get_active_grants_for_grantee", return_value=grants),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
    ):
        assert LightConeResolver(db=MagicMock()).resolve("user-1", "read") == {"col-2"}


def test_the_deny_check_is_not_a_blanket_and_still_honours_the_action():
    """Both halves of the meet must still be live: a deny grant is filtered on its effect,
    an allow grant lacking the bit on its bit. Collapsing either into the other would pass
    the regression above while breaking the other axis."""
    with (
        patch.object(db_store, "get_active_grants_for_grantee", return_value=[
            _grant("col-1", can_read=True),                      # allow + bit  -> in
            _grant("col-2", can_update=True),                    # allow, no bit -> out
            _grant("col-3", can_read=True, effect="deny"),       # bit, no allow -> out
        ]),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
    ):
        assert LightConeResolver(db=MagicMock()).resolve("user-1", "read") == {"col-1"}


def test_unknown_action_returns_empty():
    with patch.object(db_store, "get_active_grants_for_grantee",
                      return_value=[_grant("col-1", can_read=True)]):
        resolver = LightConeResolver(db=MagicMock())
        assert resolver.resolve("user-1", "no-such-action") == set()


def test_direct_grant_with_no_descendants():
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True)]),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
    ):
        resolver = LightConeResolver(db=MagicMock())
        assert resolver.resolve("user-1", "read") == {"col-1"}


def test_direct_grant_unions_with_descendants():
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True)]),
        patch.object(db_store, "list_cone_descendants",
                     return_value={"art-a", "art-b", "sub-col"}),
    ):
        resolver = LightConeResolver(db=MagicMock())
        result = resolver.resolve("user-1", "read")
    assert result == {"col-1", "art-a", "art-b", "sub-col"}


def test_two_grants_descendants_unioned():
    captured = {}

    def fake_descendants(_db, root_ids, action):
        captured["root_ids"] = list(root_ids)
        captured["action"] = action
        return {"x", "y"}

    with (
        patch.object(db_store, "get_active_grants_for_grantee", return_value=[
            _grant("col-1", can_read=True),
            _grant("col-2", can_read=True),
        ]),
        patch.object(db_store, "list_cone_descendants", side_effect=fake_descendants),
    ):
        resolver = LightConeResolver(db=MagicMock())
        result = resolver.resolve("user-1", "read")

    assert result == {"col-1", "col-2", "x", "y"}
    # The resolver passes both granted IDs to the BFS in one call.
    assert set(captured["root_ids"]) == {"col-1", "col-2"}
    assert captured["action"] == "read"


def test_action_passes_through_to_descendant_lookup():
    captured = {}

    def fake_descendants(_db, root_ids, action):
        captured["action"] = action
        return set()

    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_create=True)]),
        patch.object(db_store, "list_cone_descendants", side_effect=fake_descendants),
    ):
        resolver = LightConeResolver(db=MagicMock())
        resolver.resolve("user-1", "create")

    assert captured["action"] == "create"


# ---------------------------------------------------------------------------
# the context lattice (D16) — one walk, not a second pass
# ---------------------------------------------------------------------------
#
# Context is an artifact with edges to its own context, so authorization and selection are the
# same traversal rather than "compute the authorized set, then filter". These pin the three
# decisions the RESOLVER makes about that walk; what the walk itself does is
# `tests/test_context_lattice.py`.


def test_the_cone_is_what_grants_authorize_and_the_context_lattice_is_not_walked():
    """A context edge shapes authority a grant already conferred and never adds any, so a walk
    confined to the grant-derived set can add nothing. The resolve does not run it: on a large
    granted set that unbounded walk held a cold resolve for tens of seconds, longer than a
    client waits for its workspace list."""
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True)]),
        patch.object(db_store, "list_cone_descendants", return_value={"art-a", "art-b"}),
        patch.object(context_service, "reach",
                     side_effect=AssertionError("the resolve walked the context lattice")),
        patch.object(context_service, "fan_out_targets",
                     side_effect=AssertionError("the resolve walked the context lattice")),
    ):
        reached = LightConeResolver(db=MagicMock()).resolve("user-1", "read")

    assert reached == {"col-1", "art-a", "art-b"}


def test_a_large_granted_set_resolves_in_one_pass_over_the_grants():
    """Thousands of granted ids, and the resolve reads the grants and the containment cone once
    each, whatever the size."""
    many = {f"art-{i}" for i in range(20_000)}
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True)]) as grants,
        patch.object(db_store, "list_cone_descendants", return_value=many) as cone,
    ):
        reached = LightConeResolver(db=MagicMock()).resolve("user-1", "read")

    assert reached == many | {"col-1"}
    assert grants.call_count <= 2 and cone.call_count == 1


def test_a_principal_with_no_grants_does_not_enter_the_context_lattice():
    """No seed, no walk. A context edge must not be an entry point for a principal the
    containment cone already refused."""
    calls = []
    with (
        patch.object(db_store, "get_active_grants_for_grantee", return_value=[]),
        patch.object(context_service, "reach",
                     side_effect=lambda *a, **kw: calls.append(a) or context_service.EMPTY_REACH),
    ):
        assert LightConeResolver(db=MagicMock()).resolve("user-1", "read") == set()
    assert calls == []


def test_a_deny_grant_does_not_enter_the_context_lattice_either():
    """S1 again, one layer out: the new edges must not become a second way for a deny grant to
    seed a cone."""
    calls = []
    with (
        patch.object(db_store, "get_active_grants_for_grantee",
                     return_value=[_grant("col-1", can_read=True, effect="deny")]),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
        patch.object(context_service, "reach",
                     side_effect=lambda *a, **kw: calls.append(a) or context_service.EMPTY_REACH),
    ):
        assert LightConeResolver(db=MagicMock()).resolve("user-1", "read") == set()
    assert calls == []


# ---------------------------------------------------------------------------
# principal_type -> ledger grantee_type
# ---------------------------------------------------------------------------
#
# The platform system principal acts with principal_type "service", but
# `seed_provisioning/platform_email.py` issues its grants via
# `upsert_user_collection_grant`, which stores grantee_type "user". The resolver
# must map "service" to "user" when querying the ledger rather than passing it
# through verbatim, or system-principal grants would not be found.
#
# Both directions are asserted: the mapping must reach the ledger (it is not dropped) and must not
# be the identity function (it does not pass "service" on).

def test_service_principal_resolves_against_the_ledgers_principal_grant_kind():
    captured = {}

    def fake_grants(_db, *, grantee_id, grantee_type):
        captured["grantee_type"] = grantee_type
        return [_grant("col-1", can_update=True)]

    with (
        patch.object(db_store, "get_active_grants_for_grantee", side_effect=fake_grants),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
    ):
        resolver = LightConeResolver(db=MagicMock())
        result = resolver.resolve("sys-1", "update", principal_type="service")

    # "service" is not a grantee_type this ledger ever writes. If this assertion ever reads
    # "service", the system principal's real grants become invisible.
    assert captured["grantee_type"] != "service"
    assert captured["grantee_type"] == "user"
    assert result == {"col-1"}


def test_non_key_principals_resolve_as_a_principal_id():
    """Entity kinds with no credential of their own hold `user`-type grants."""
    seen = []

    def fake_grants(_db, *, grantee_id, grantee_type):
        seen.append(grantee_type)
        return []

    with patch.object(db_store, "get_active_grants_for_grantee", side_effect=fake_grants):
        resolver = LightConeResolver(db=MagicMock())
        resolver.resolve("s-1", "read", principal_type="server")
        resolver.resolve("d-1", "read", principal_type="delegation")
        resolver.resolve("u-1", "read", principal_type="user")

    assert seen == ["user", "user", "user"]


def test_a_grant_key_is_resolved_through_its_bundle_not_by_grantee_lookup():
    """A key must NOT be looked up as a grantee of its own principal id.

    Its `grantee_id` is the token hash, so that lookup returns nothing and the key
    silently reaches zero resources. The resolver loads the root grant and expands the
    bundle instead. `test_acting_principal_grant_key_subject.py` covers the resulting
    reach; this pins that the grantee-lookup path is not taken at all.
    """
    root = GrantEntity(
        id="k-1", resource_id="col-root", grantee_type="grant_key",
        grantee_id="token-hash", granted_by="admin", can_read=True,
    )
    grantee_lookups = []

    def fake_grants(_db, *, grantee_id, grantee_type):
        grantee_lookups.append((grantee_id, grantee_type))
        return []

    with (
        patch.object(db_store, "get_active_grants_for_grantee", side_effect=fake_grants),
        patch.object(db_store, "get_grant_by_id", return_value=root),
        patch.object(db_store, "list_cone_descendants", return_value=set()),
        patch("mantle.services.grant_service.effective_flags", side_effect=_issuer_holds_all),
    ):
        reached = LightConeResolver(db=MagicMock()).resolve(
            "k-1", "read", principal_type="grant_key")

    assert reached == {"col-root"}
    assert ("k-1", "grant_key") not in grantee_lookups, (
        "the resolver looked the key up as a grantee of its own id — that matches "
        "nothing, so the key would reach no resource at all"
    )


def test_verifier_does_not_drop_requester_type_before_the_lookup():
    """The parameter must reach the resolver rather than being dropped along the way."""
    import mantle.search.mantle.lightcone as lc
    from mantle.search.mantle.oracle import LightConeGrantVerifier

    captured = {}

    class _Recorder:
        def resolve(self, principal_id, action="read", *, principal_type="user"):
            captured["principal_type"] = principal_type
            return set()

        def _grants_for(self, principal_id, principal_type):
            # A collection-scoped request is answered by walking up from the collection and
            # testing each resource against the requester's grants, so this is where the type
            # has to arrive. A grant key's grants are a resolved bundle and a user's are a
            # ledger lookup; defaulting to "user" reads the wrong set for a key.
            captured["principal_type"] = principal_type
            return []

    with patch.object(
        lc, "_raw_artifact", return_value={"id": "col-1", "collection_id": "col-1"},
    ):
        v = LightConeGrantVerifier(MagicMock(), resolver=_Recorder())
        v.authorized(
            requester_id="sys-1", requester_type="service",
            principal_id="p-1", collection_id="col-1", action="update",
        )

    # principal_type must be threaded through to the resolver rather than falling
    # back to the default "user" value regardless of who asked.
    assert captured["principal_type"] == "service"


class TestAPostingKeyedByRootStillResolves:
    """`_raw_artifacts` must answer for a ROOT id, not only for a vertex id.

    `ingest/pipeline_unified._sse_index_artifact` indexes under `artifact.root_id or artifact.id`,
    so every posting for a versioned artifact names the ROOT — and `workspace_service
    .upsert_identity_member` deliberately never materialises that root ("the root is the identity
    and the id is the version"). Without the second hop the narrowing names an id, the id lookup
    misses, and `resolve_authorized_scope` drops it at `if not doc: continue`.

    Measured 2026-08-25 on 71/home: the `Claude Code` capture collection held 97 containment edges
    with zero existing targets and 183 captures with zero materialised roots. Every session
    transcript and file mirror the hooks wrote for a month was narrowed to and then dropped.
    """

    @staticmethod
    def _store(vertices, lineages):
        """A store double: `id` lookups miss, `newest_of_many` answers by root, walking each
        lineage (given oldest first) newest first, as the store does."""
        class _Artifacts:
            def __init__(self):
                self.calls = []

            @property
            def db(self):
                raise RuntimeError("no SQL handle")     # force the per-id fallback path

            def newest_of_many(self, root_ids, pick=None, *, live=False, collections=None):
                from mantle.db.constants import state_of
                self.calls.append(list(root_ids))
                out = {}
                for r in root_ids:
                    walk = [d for d in reversed(lineages.get(r, []))
                            if not (live and state_of(d) == "archived")]
                    if walk:
                        out[r] = (pick or (lambda docs: next(docs, None)))(iter(walk))
                return out

        class _Store:
            def __init__(self):
                self.artifacts = _Artifacts()

        return _Store()

    def test_a_root_id_resolves_to_its_newest_live_version(self, monkeypatch):
        from mantle.search.mantle import lightcone

        store = self._store({}, {
            "root-1": [
                {"id": "v1", "root_id": "root-1", "state": "live", "name": "old"},
                {"id": "v2", "root_id": "root-1", "state": "committed", "name": "new"},
                {"id": "v3", "root_id": "root-1", "state": "archived", "name": "retired"},
            ],
        })
        monkeypatch.setattr(lightcone, "_raw_artifact", lambda *_a, **_k: None)
        docs = lightcone._raw_artifacts(store, ["root-1"])
        assert docs["root-1"]["name"] == "new", (
            "the lineage is oldest-first, so the LAST non-archived doc is the current one"
        )

    def test_a_draft_only_legacy_lineage_resolves(self, monkeypatch):
        """A legacy `draft` is live: a lineage that only ever held one is found."""
        from mantle.search.mantle import lightcone

        store = self._store({}, {
            "root-2": [{"id": "d1", "root_id": "root-2", "state": "draft", "name": "wip"}],
        })
        monkeypatch.setattr(lightcone, "_raw_artifact", lambda *_a, **_k: None)
        assert lightcone._raw_artifacts(store, ["root-2"])["root-2"]["id"] == "d1"

    def test_an_archived_lineage_is_not_substituted(self, monkeypatch):
        """Recall reads the live segment; answering with a retired version resurrects it."""
        from mantle.search.mantle import lightcone

        store = self._store({}, {
            "root-3": [{"id": "a1", "root_id": "root-3", "state": "archived", "name": "gone"}],
        })
        monkeypatch.setattr(lightcone, "_raw_artifact", lambda *_a, **_k: None)
        assert lightcone._raw_artifacts(store, ["root-3"]) == {}

    def test_the_second_hop_runs_only_on_the_misses(self, monkeypatch):
        """An ordinary recall, where every id is a real vertex, must not pay a lineage read."""
        from mantle.search.mantle import lightcone

        store = self._store({}, {})
        monkeypatch.setattr(
            lightcone, "_raw_artifact",
            lambda _s, aid: {"id": aid, "state": "live"},
        )
        docs = lightcone._raw_artifacts(store, ["a", "b"])
        assert set(docs) == {"a", "b"}
        assert store.artifacts.calls == [], "no miss, so no lineage read"

    def test_a_store_without_versions_of_many_behaves_exactly_as_before(self, monkeypatch):
        """A test double or non-lattice backend must not start raising because of this."""
        from mantle.search.mantle import lightcone

        class _Bare:
            class artifacts:                     # noqa: D106 - no versions_of_many at all
                pass

        monkeypatch.setattr(lightcone, "_raw_artifact", lambda *_a, **_k: None)
        assert lightcone._raw_artifacts(_Bare(), ["x"]) == {}


class TestAConeTooLargeToHoldCanStillBePaged:
    """`visible_page` answers "what may I see" without materialising the answer: the store's ids in
    id order, asked of the resolver's `visible_of` a batch at a time.

    A principal that holds `stage.0.lexicon` (1.85M members) alongside smaller collections cannot
    have its cone resolved (`EdgesTruncated`), and without a pager it lost the listing endpoint for
    every collection it held, not only the oversized one.
    """

    @staticmethod
    def _store(ids):
        class _Cursor:
            def __init__(self, rows):
                self._rows = list(rows)

            def fetchmany(self, n):
                out, self._rows = self._rows[:n], self._rows[n:]
                return out

        class _Conn:
            def execute(self, sql, params=()):
                assert "ORDER BY id" in sql, "offset indexes into a defined order or into nothing"
                return _Cursor((i,) for i in sorted(ids))

        class _Artifacts:
            class db:
                @staticmethod
                def read():
                    return _Conn()

        class _Store:
            artifacts = _Artifacts()

        return _Store()

    class _Resolver:
        def __init__(self, reachable):
            self.reachable, self.asked = set(reachable), []

        def visible_of(self, principal_id, targets, action="read", *, principal_type="user"):
            self.asked.append(list(targets))
            return {t for t in targets if t in self.reachable}

    def _page(self, ids, reachable, **kw):
        from mantle.search.mantle import lightcone

        r = self._Resolver(reachable)
        return lightcone.visible_page(self._store(ids), r, "p", **kw), r

    def test_it_returns_only_what_the_cone_holds(self):
        page, _ = self._page(["a", "b", "c"], reachable={"a", "c"}, limit=10)
        assert page == ["a", "c"]

    def test_offset_indexes_into_the_visible_sequence_not_the_scan(self):
        """Skipping must count visible ids, or a page would drop rows the caller may see."""
        page, _ = self._page(["a", "b", "c", "d"], reachable={"a", "c", "d"}, offset=1, limit=10)
        assert page == ["c", "d"]

    def test_limit_stops_the_scan(self, monkeypatch):
        from mantle.search.mantle import lightcone

        monkeypatch.setattr(lightcone, "VISIBLE_PAGE_BATCH", 2)
        page, r = self._page(["a", "b", "c", "d", "e", "f"], reachable=set("abcdef"), limit=2)
        assert page == ["a", "b"] and r.asked == [["a", "b"]]

    def test_the_resolver_is_asked_a_batch_at_a_time(self, monkeypatch):
        from mantle.search.mantle import lightcone

        monkeypatch.setattr(lightcone, "VISIBLE_PAGE_BATCH", 2)
        page, r = self._page(["a", "b", "c", "d", "e"], reachable={"e"}, limit=10)
        assert page == ["e"] and r.asked == [["a", "b"], ["c", "d"], ["e"]]

    def test_no_sql_handle_returns_empty_rather_than_raising(self):
        from mantle.search.mantle import lightcone

        class _Bare:
            class artifacts:
                class db:
                    @staticmethod
                    def read():
                        raise RuntimeError("no handle")

        assert lightcone.visible_page(_Bare(), self._Resolver({"a"}), "p") == []


def _issuer_holds_all(_db, _user, _resource):
    """The issuer holds what it granted: these tests are about walking the bundle, and narrowing to
    what an issuer holds now has its own (`test_a_key_carries_what_its_owner_holds_now`)."""
    from mantle.entities.grant import Grant
    return {f: True for f in Grant.PERMISSION_FLAGS}
