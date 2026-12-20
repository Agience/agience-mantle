"""The data migrations a release of this Mantle runs against its data, in order, and their reverses.

The release tool reads these from the installed package (the `agience.release` entry point in
pyproject.toml), so a step and the module it names always ship in the same build. Each runs as
`python -m <spec>` in the service's own slot, as the service, after the service switches; each is
idempotent, so a second run finds nothing to do.

`ROLLBACK_MIGRATIONS` run with this release's code before a rollback switches Mantle back, so the
release before finds data it reads.
"""

MIGRATIONS = (
    # Seal the titles stored before a title was part of the content.
    "mantle.system.seal_titles",
    # Grant every existing account the platform's operators (additive).
    "mantle.services.seed_provisioning.platform_operators",
    # Type each stored upload as its file (additive).
    "mantle.system.type_uploads",
    # Rebuild the search index once per index generation (`mantle.system.reindex.GENERATION`).
    "mantle.system.reindex",
    # Drop the plaintext lexical index an earlier Ember wrote into the store.
    "mantle.system.drop_plaintext_index",
    # Copy every person's nodes, grants and files onto the core (resumable; one-way). It runs before
    # any step that removes grants, since a file it has not moved cannot be read once they are gone.
    "mantle.core.migrate --all",
    "mantle.system.drop_ungranteed_grants",
    # Give each artifact still holding its content in its row a content address, as its maker.
    "mantle.system.manage_content_tier",
    # Drop the stored body of every credential; its secret stays sealed to its personas.
    "mantle.system.drop_credential_bodies",
    # Apply every sharing zone again as its maker, so no grant stands that the grant path refuses.
    "mantle.system.reapply_zones",
)

ROLLBACK_MIGRATIONS = ("mantle.system.seal_titles --unseal",)
