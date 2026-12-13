"""The participant handout as a web page (`/handout`): the same Markdown file that `/client/participant_handout.md`
serves, rendered once, with ids on its headings and a table of contents.

Raw HTML in the Markdown is never passed through (`html=False`: a placeholder such as <your-key> shows as text), and
only bare http(s) URLs outside code become links.
"""

import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token

# a bare URL in the text; a trailing dot, comma or bracket is the sentence's, not the URL's
_URL = re.compile(r"https?://[^\s<>()\[\]\"'`]*[^\s<>()\[\]\"'`.,;:!?]")


@dataclass(frozen=True)
class Rendered:
    toc: str  # <ul> of the sections (h2) and their subsections (h3)
    body: str


def render(markdown: str) -> Rendered:
    md = MarkdownIt("commonmark", {"html": False}).enable("table")
    md.core.ruler.push("qhack_linkify", _linkify)
    md.add_render_rule("table_open", lambda *a: '<div class="table-wrap"><table>\n')
    md.add_render_rule("table_close", lambda *a: "</table></div>\n")
    tokens = md.parse(markdown)
    toc = _number_headings(tokens)
    return Rendered(toc=toc, body=md.renderer.render(tokens, md.options, {}))


def render_file(path: Path) -> Rendered:
    return render(path.read_text(encoding="utf-8").replace("\r\n", "\n"))


def _plain(inline: Token) -> str:
    return "".join(c.content for c in inline.children or [] if c.type in ("text", "code_inline"))


def _slug(text: str, seen: set[str]) -> str:
    base = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "section"
    slug, n = base, 1
    while slug in seen:
        n += 1
        slug = f"{base}-{n}"
    seen.add(slug)
    return slug


def _number_headings(tokens: list[Token]) -> str:
    """Give each h2 and h3 an id; return the table of contents."""
    seen: set[str] = set()
    sections: list[tuple[str, list[str]]] = []  # (link, links of its subsections)
    for i, tok in enumerate(tokens):
        if tok.type != "heading_open" or tok.tag not in ("h2", "h3"):
            continue
        text = _plain(tokens[i + 1])
        slug = _slug(text, seen)
        tok.attrSet("id", slug)
        link = f'<a href="#{slug}">{escape(text)}</a>'
        if tok.tag == "h2" or not sections:
            sections.append((link, []))
        else:
            sections[-1][1].append(link)
    items = "".join(
        f"<li>{link}"
        + ("<ul>" + "".join(f"<li>{s}</li>" for s in subs) + "</ul>" if subs else "")
        + "</li>"
        for link, subs in sections
    )
    return f"<ul>{items}</ul>"


def _linkify(state: StateCore) -> None:
    for block in state.tokens:
        if block.type != "inline" or not block.children:
            continue
        out: list[Token] = []
        depth = 0  # inside a link already
        for tok in block.children:
            depth += {"link_open": 1, "link_close": -1}.get(tok.type, 0)
            if tok.type != "text" or depth or not _URL.search(tok.content):
                out.append(tok)
                continue
            pos = 0
            for m in _URL.finditer(tok.content):
                if m.start() > pos:
                    out.append(Token("text", "", 0, content=tok.content[pos : m.start()]))
                attrs = {"href": m.group(), "target": "_blank", "rel": "noopener noreferrer"}
                out += [
                    Token("link_open", "a", 1, attrs=attrs),
                    Token("text", "", 0, content=m.group()),
                    Token("link_close", "a", -1),
                ]
                pos = m.end()
            if pos < len(tok.content):
                out.append(Token("text", "", 0, content=tok.content[pos:]))
        block.children = out
