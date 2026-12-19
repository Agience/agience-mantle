"""The minimal Mantle core: one custodian's artifacts, edges and grants in one SQLite file.

It stands beside the current store and shares nothing with it but `mantle.attenuation` (the
CRUDEASIO mask) and the blind-token search primitives. Each module implements one Pharos section
(design/architecture.md):

* `store`: the lattice (§24): nodes, edges and grants, keyset paging only.
* `reach`: the light cone (§51): reach computed once per request, deny before allow.

What the core leaves out, and the section each deferral is recorded against, is listed in
`DEFERRED`.
"""

#: Pharos parts the core does not carry yet, each against its section, so the switch knows what
#: it gives up and nothing is dropped unrecorded.
DEFERRED = {
    "Origin co-sign and the authority ledger": "§51, §52: one custodian decides alone",
    "the core's peer rounds over the mesh plane and the home lane":
        "§44-§48: two cores peer by `mantle.core.peer`: `mantle-follow` keeps a shard in line with "
        "one root of a source by pulls on its change mark; the event path from a cursor "
        "(`catch_up`) is called in process, and nothing runs it on a node yet",
    "a row taken away on a peer": "§46: a node, edge or grant dropped on one core stays on the "
        "other (`mantle.core.peer` adds and changes rows only)",
    "a file's bytes on a peer": "§45: a node's `content_ref` travels, its blob does not",
    "the events socket": "§38, §40",
    "the operation dispatcher": "§24 (lives in the gateway)",
    "MCP tool-call observations": "the tools the core answers record no observation",
    "grants that expire, and grants to an invite, a group or a grant key":
        "not copied to the core (`mantle.core.grants`): a time-limited share stays off it",
}
