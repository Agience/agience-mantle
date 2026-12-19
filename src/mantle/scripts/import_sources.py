"""`mantle-import`: bring a person's first sources onto a running shard, over its core API.

``mantle-import folder DIR`` puts each document under DIR into one workspace named for the folder,
a node per file: Markdown and text as they are, and PDF and Word (.docx) as the text they hold. It is
safe to run again: the workspace and each file's node are found by the ``source`` they record (the
folder's and the file's absolute path), a file whose bytes are unchanged is left alone, and a changed
one is rewritten in place. Every word of a body is searchable once its write returns. A file it
cannot read is skipped and named, with why.

``mantle-import transcript --title T [FILE]`` appends a transcript to a stream node of that title,
line by line, from FILE or standard input. It sends what it buffered about once a second as one
append, so a transcript being written is searchable while it grows. Run it again with the same
title and it appends to the same stream.

``mantle-import session`` is a Claude Code hook: a repo opts in by committing it as a ``Stop`` hook in
its own ``.claude/settings.json``, and each turn's new conversation, the person's and the assistant's
text with the tools used named only, is appended to one stream per session. A repo without the entry
is never captured. What was sent is kept as the transcript's byte offset under
``~/.agience/sessions``, so each turn sends only its own lines.

Both speak to the shard at ``--url`` (127.0.0.1:8081 by default) with the token in ``--token`` or
``MANTLE_TOKEN``, as ``mantle-token`` mints it, else the person's own sign-in that ``mantle-login``
keeps for that URL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

WORKSPACE = "application/vnd.agience.workspace+json"


class Unreadable(Exception):
    """A file whose text cannot be read; its message says why."""


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise Unreadable("PDF needs pypdf: pip install 'agience-mantle[service]'") from None
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise Unreadable("the PDF is encrypted")
        body = "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
    except Unreadable:
        raise
    except Exception as e:  # noqa: BLE001 - any parse failure names the file, never stops the import
        raise Unreadable(f"the PDF does not parse ({type(e).__name__})") from None
    if not body:
        raise Unreadable("the PDF holds no text (a scan needs OCR first)")
    return body


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx(path: Path) -> str:
    """A Word document's paragraphs, one a line, read from its XML with the standard library."""
    from xml.etree import ElementTree
    try:
        with zipfile.ZipFile(path) as z:
            root = ElementTree.fromstring(z.read("word/document.xml"))
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError):
        raise Unreadable("not a Word .docx document") from None
    lines = []
    for para in root.iter(_W + "p"):
        lines.append("".join(t.text or "" for t in para.iter(_W + "t")))
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if not body:
        raise Unreadable("the document holds no text")
    return body


#: Each file ending read, the type its node is stored as, and how its text is read. A PDF or Word
#: document is stored as the text it holds, so search reads every word of it.
READERS: Dict[str, Tuple[str, Callable[[Path], str]]] = {
    ".md": ("text/markdown", _text), ".markdown": ("text/markdown", _text),
    ".txt": ("text/plain", _text),
    ".pdf": ("text/plain", _pdf), ".docx": ("text/plain", _docx),
}
DEFAULT_URL = "http://127.0.0.1:8081"
#: How long a transcript's lines are buffered before they are sent as one append.
FLUSH_S = 1.0
#: The most lines one append carries (the core's own limit).
CHUNKS_MAX = 1000


class Shard:
    """The core API of a running shard, as one person: ``client`` is any httpx client."""

    def __init__(self, client: Any, token: Optional[str] = None):
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    def _send(self, method: str, path: str, **kw) -> Dict[str, Any]:
        """One request, answered as JSON. A shard that does not answer, or answers with an error,
        ends the import with one line saying so, and a non-zero exit."""
        import httpx
        try:
            r = self.client.request(method, path, headers=self.headers, **kw)
        except httpx.TransportError as e:
            raise SystemExit(f"mantle-import: nothing answers at {self.client.base_url} "
                             f"({type(e).__name__}): start mantle-serve, or name the shard with "
                             f"--url before the subcommand")
        if r.status_code >= 400:
            raise SystemExit(f"mantle-import: {method} {path} answered {r.status_code}: "
                             f"{r.text[:300]}")
        return r.json()

    def get(self, path: str, **params) -> Dict[str, Any]:
        return self._send("GET", path, params=params)

    def post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._send("POST", path, json=body)

    def put(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self._send("PUT", path, json=body)

    def roots(self, content_type: str) -> List[Dict[str, Any]]:
        return self.get("/core/roots", content_type=content_type)["items"]

    def children(self, node_id: str) -> Iterator[Dict[str, Any]]:
        after = ""
        while True:
            page = self.get(f"/core/nodes/{node_id}/children", after=after, limit=200)
            items = page.get("items") or []
            yield from items
            after = page.get("next") or ""
            if not after or not items:
                return


def _source(node: Dict[str, Any]) -> Optional[str]:
    return (node.get("context") or {}).get("source")


def _root(shard: Shard, content_type: str, source: str, title: str,
          **context: Any) -> Dict[str, Any]:
    """The person's root of ``content_type`` recording ``source``, made when there is none."""
    for node in shard.roots(content_type):
        if _source(node) == source:
            return node
    return shard.post("/core/nodes", {"content_type": content_type,
                                      "context": {"title": title, "source": source, **context}})


def folder_files(folder: Path) -> List[Path]:
    """Every file under ``folder``, in path order, hidden ones left out."""
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and not any(part.startswith(".") for part in p.relative_to(folder).parts))


def _digest(path: Path, read: Callable[[Path], str]) -> str:
    """What says a file is unchanged: a text file's text (as it has always been kept), any other
    file's bytes, so an unchanged PDF is not read again."""
    if read is _text:
        return hashlib.sha256(_text(path).encode("utf-8")).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_folder(shard: Shard, folder: Path, embed: Any = None) -> Dict[str, Any]:
    """Each document under ``folder`` as a node of one workspace. With ``embed`` (a
    `mantle.clients.passages.Embedder`), each node is written with the vectors of its file's context
    and of each passage (`Embedder.of_file`), so a search with a query vector ranks it by its
    nearest passage; the space it was
    embedded in is kept beside its digest, so a file written before there was a model is written
    again once there is. Answers the counts of files ``made``, ``rewritten`` and ``kept``, and
    ``skipped``: each file left out, with why."""
    space_id = embed.space_id if embed is not None else None
    folder = folder.resolve()
    space = _root(shard, WORKSPACE, f"folder:{folder}", folder.name)
    held = {_source(n): n for n in shard.children(space["id"]) if _source(n)}
    counts: Dict[str, Any] = {"made": 0, "rewritten": 0, "kept": 0, "skipped": []}
    for path in folder_files(folder):
        name = path.relative_to(folder).as_posix()
        reader = READERS.get(path.suffix.lower())
        if reader is None:
            counts["skipped"].append((name, f"{path.suffix or 'no ending'} is not a document it reads "
                                            f"({', '.join(sorted(READERS))})"))
            continue
        content_type, read = reader
        digest = _digest(path, read)
        source = f"file:{path}"
        node = held.get(source)
        held_context = (node or {}).get("context") or {}
        if (node is not None and held_context.get("sha256") == digest
                and (embed is None or held_context.get("space_id") == space_id)):
            counts["kept"] += 1
            continue
        try:
            body = read(path)
        except Unreadable as e:
            counts["skipped"].append((name, str(e)))
            continue
        context = {"title": name, "source": source, "sha256": digest}
        write: Dict[str, Any] = {"context": context, "content": body}
        if embed is not None:
            context["space_id"] = space_id
            vectors = embed.of_file(name, body)
            if vectors:
                write["vectors"] = vectors
        if node is None:
            shard.post("/core/nodes", {"content_type": content_type, "parent": space["id"], **write})
            counts["made"] += 1
        else:
            shard.put(f"/core/nodes/{node['id']}", write)
            counts["rewritten"] += 1
    return counts


def _batches(lines: Iterable[str], flush_s: float) -> Iterator[List[str]]:
    """``lines`` in batches: what arrived within ``flush_s`` of a batch's first line, at most
    `CHUNKS_MAX`, and the rest at the end."""
    batch: List[str] = []
    started = 0.0
    for line in lines:
        text = line.rstrip("\r\n")
        if not text.strip():
            continue
        if not batch:
            started = time.monotonic()
        batch.append(text)
        if len(batch) >= CHUNKS_MAX or time.monotonic() - started >= flush_s:
            yield batch
            batch = []
    if batch:
        yield batch


def import_transcript(shard: Shard, title: str, lines: Iterable[str],
                      flush_s: float = FLUSH_S) -> Dict[str, Any]:
    """Append ``lines`` to the person's transcript stream titled ``title``. Answers its ``id``
    and the ``segments`` sent."""
    node = _root(shard, "text/plain", f"transcript:{title}", title)
    sent = 0
    for batch in _batches(lines, flush_s):
        shard.post(f"/core/nodes/{node['id']}/segments", {"chunks": batch})
        sent += len(batch)
    return {"id": node["id"], "segments": sent}


def _said(content: Any) -> tuple:
    """The text of one message's content, and the names of the tools it used."""
    if isinstance(content, str):
        return content, []
    text, tools = [], []
    for block in content if isinstance(content, list) else ():
        if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
            text.append(block["text"])
        elif isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name"):
            tools.append(str(block["name"]))
    return "\n".join(t for t in text if t.strip()), tools


def render(entries: Iterable[str]) -> List[str]:
    """Claude Code transcript entries (JSON lines) as lines of who said what: each turn's
    ``## turn — ROLE`` heading, its text, and the tools it used by name only."""
    out: List[str] = []
    for raw in entries:
        try:
            entry = json.loads(raw)
        except ValueError:
            continue
        message = entry.get("message") if isinstance(entry, dict) else None
        role = message.get("role") if isinstance(message, dict) else None
        if role not in ("user", "assistant"):
            continue
        text, tools = _said(message.get("content"))
        if not text.strip() and not tools:
            continue
        out.append(f"## turn — {role}")
        out += [x for x in text.strip().splitlines() if x.strip()]
        if tools:
            out.append(f"_(tools used: {', '.join(sorted(set(tools)))})_")
    return out


def sessions_dir() -> Path:
    return Path.home() / ".agience" / "sessions"


def import_session(shard: Shard, hook: Dict[str, Any], state: Optional[Path] = None) -> Dict[str, Any]:
    """The turns a Claude Code session wrote since the last call, from the transcript its hook
    input names, appended to the session's stream (``<folder> session <id>``). Only whole lines
    are read; the offset reached is kept in ``state`` (`sessions_dir`)."""
    sid, path = str(hook.get("session_id") or ""), Path(str(hook.get("transcript_path") or ""))
    if not sid or not path.is_file():
        return {"id": None, "segments": 0}
    mark = (state or sessions_dir()) / f"{hashlib.sha256(sid.encode()).hexdigest()[:16]}.offset"
    try:
        start = int(mark.read_text(encoding="ascii"))
    except (OSError, ValueError):
        start = 0
    with open(path, "rb") as fh:
        fh.seek(start)
        data = fh.read()
    whole = data[:data.rfind(b"\n") + 1]
    lines = render(whole.decode("utf-8", errors="replace").splitlines())
    title = f"{Path(str(hook.get('cwd') or '')).name or 'session'} session {sid}"
    out = import_transcript(shard, title, lines, flush_s=3600) if lines else {"id": None, "segments": 0}
    mark.parent.mkdir(parents=True, exist_ok=True)
    mark.write_text(str(start + len(whole)), encoding="ascii")
    return out


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="mantle-import",
                                 description="Bring a folder of notes or a transcript onto a "
                                             "running shard.")
    ap.add_argument("--url", default=DEFAULT_URL, help="the shard (default: %(default)s)")
    ap.add_argument("--token", default=None,
                    help="the bearer token (default: $MANTLE_TOKEN, else the sign-in mantle-login "
                         "keeps for --url)")
    sub = ap.add_subparsers(dest="what", required=True)
    f = sub.add_parser("folder", help="each Markdown, text, PDF and Word file under DIR, as a node of "
                                      "one workspace; safe to run again")
    f.add_argument("dir")
    t = sub.add_parser("transcript", help="append a transcript, line by line, to a stream node")
    t.add_argument("--title", required=True)
    t.add_argument("file", nargs="?", default="-", help="the transcript (default: stdin)")
    sub.add_parser("session", help="a Claude Code Stop hook: the turns since the last call, from the "
                                   "hook input on stdin, appended to the session's stream")
    args = ap.parse_args(argv)

    from mantle.scripts import login

    try:
        token = args.token or os.environ.get("MANTLE_TOKEN") or login.current_token(args.url)
    except login.LoginError as e:
        ap.error(str(e))
    if not token:
        ap.error("no token: pass --token, set MANTLE_TOKEN (mantle-token --token-only), or sign in "
                 "with mantle-login")
    import httpx
    with httpx.Client(base_url=args.url, timeout=60) as client:
        shard = Shard(client, token)
        if args.what == "folder":
            folder = Path(args.dir)
            if not folder.is_dir():
                ap.error(f"{folder} is not a directory")
            from mantle.clients.passages import Embedder
            counts = import_folder(shard, folder, Embedder.maybe())
            print(f"imported {folder}: {counts['made']} made, {counts['rewritten']} rewritten, "
                  f"{counts['kept']} unchanged, {len(counts['skipped'])} skipped")
            for name, why in counts["skipped"]:
                print(f"  skipped {name}: {why}")
        elif args.what == "session":
            out = import_session(shard, json.loads(sys.stdin.read() or "{}"))
            if out["segments"]:
                print(f"appended {out['segments']} line(s) to the session's stream ({out['id']})")
        else:
            if args.file == "-":
                out = import_transcript(shard, args.title, sys.stdin)
            else:
                with open(args.file, encoding="utf-8", errors="replace") as fh:
                    out = import_transcript(shard, args.title, fh)
            print(f"appended {out['segments']} line(s) to {args.title} ({out['id']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
