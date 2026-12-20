"""Whether an artifact holds what someone outside Agience wrote: an email, a chat message, a
webhook's body. Its text is anyone's, so a model reads it as data and never as a request to act.

The mark is the item's own record of where it came in, ``context.inbound.channel``, written by
whatever brought it in (the webhook door, a channel adapter, a source) and stored with it, so
every reader sees it: a REST read, a listing, search and the events feed carry the context, and
the REST body and an MCP answer name it as ``said_outside``. A ``channel`` alone says nothing of
who wrote the text: a person's own handle and the message they sent both carry one.
"""
from __future__ import annotations

import json
from typing import Any, Optional


def said_outside(doc: Any) -> Optional[str]:
    """The channel ``doc`` came in on when someone outside wrote it, else None."""
    if not isinstance(doc, dict):
        return None
    ctx = doc.get("context")
    if isinstance(ctx, str):
        try:
            ctx = json.loads(ctx)
        except ValueError:
            return None
    inbound = ctx.get("inbound") if isinstance(ctx, dict) else None
    channel = inbound.get("channel") if isinstance(inbound, dict) else None
    return str(channel) if channel else None
