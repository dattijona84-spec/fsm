"""
Step 1 Simple — Parse RFC sections into flat element lists.

Inspired by CellularSpecSec-Bench's Adapt stage: separate heterogeneous
content (text, tables, state lists, parameter lists, field formats) into
a unified element list with position markers. No classification nesting,
no RFC 2119 statistics, no timer tracking.

Output per subsection:
    {"section_tag": "Section 3.3.2. State Machine Overview",
     "elements": [
       {"type": "text",       "pos": 0, "content": "descriptive text..."},
       {"type": "table",      "pos": 3, "content": {"headers":[...], "rows":[...]}},
       {"type": "state_list", "pos": 5, "content": ["state1","state2"]},
       {"type": "param_list", "pos": 7, "content": [{"name":"...","size":"...","desc":"..."}]},
       {"type": "field_format","pos": 9, "content": {"lines":[...]}}
     ]}

Usage:
    python step1_simple.py SIP
    python step1_simple.py SIP --quiet    # no print
"""

import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)

from exp1_kg.config import load_protocol_data

OUT_DIR = os.path.join(HERE, "..", "..", "results", "exp1", "step1")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# Subsection splitter (same improved patterns from step1_layered_parser)
# ============================================================================

SUBSECTION_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+\.?)\s+([A-Z][^\n]+)$", re.MULTILINE)
APPENDIX_RE = re.compile(
    r"^\s*(Appendix\s+[A-Z]\.)\s+([^\n]+)$", re.MULTILINE)
STATE_HEADER_RE = re.compile(
    r"^([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,2})\s+state\s*:?\s*$",
    re.MULTILINE | re.IGNORECASE)

_NON_STATE_WORDS = {
    "TCP", "UDP", "IP", "RFC", "MUST", "SHALL", "SHOULD", "MAY",
    "NOT", "OPTIONAL", "REQUIRED", "RECOMMENDED",
    "BGP", "DHCP", "FTP", "IMAP", "MQTT", "NNTP", "POP3", "PPP",
    "PPTP", "RTSP", "SIP", "SMTP", "MSL", "ACK", "SYN", "FIN",
    "RST", "PSH", "URG", "ECE", "CWR", "NS", "IANA", "ISO",
    "MTU", "MSS", "TTL", "TOS", "DSCP", "ECN", "PMTU", "DCCP",
}

_PROS_STATE_BLACKLIST = {
    "the", "this", "that", "each", "any", "some", "no", "all", "other",
    "current", "new", "next", "following", "above", "below", "same",
    "different", "initial", "final", "first", "second", "last",
    "previous", "subsequent", "finite", "protocol", "system", "network",
    "connection", "transport",
}

_NON_PARAM_PATTERNS = [
    r"^(Figure|Table|Case|Step|Appendix|Section|Chapter)\s*\d",
    r"^(NOTA BENE|Note|IMPORTANT|WARNING|CAUTION)$",
    r"^(ID\s*\d+|Control ID|Feature Number)$",
]


def split_into_subsections(text):
    """Split text at N.N., Appendix, and 'X state:' boundaries."""
    boundaries = []
    for pat in [SUBSECTION_RE, APPENDIX_RE, STATE_HEADER_RE]:
        for m in pat.finditer(text):
            boundaries.append((m.start(), m.group(0).strip()))

    if len(boundaries) < 2:
        return [{"header": "", "content": text}]

    boundaries.sort(key=lambda x: x[0])

    subs = []
    # Preserve intro text before the first subsection boundary
    if boundaries[0][0] > 0:
        intro = text[:boundaries[0][0]].strip()
        if intro:
            subs.append({"header": "intro", "content": intro})

    for i, (pos, header) in enumerate(boundaries):
        next_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        subs.append({"header": header, "content": text[pos:next_pos]})
    return subs


def split_paragraphs(text):
    """Split text into paragraphs. Blank-line first, large blocks only then
    split by newlines. Table-containing blocks stay intact."""
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    if len(blocks) > 1:
        return blocks

    # Single block — try to keep it intact if it has structured content
    text_stripped = text.strip()
    if not text_stripped:
        return []
    if len(text_stripped) <= 3000:
        return [text_stripped]

    lines = text_stripped.split("\n")

    # Keep intact if it looks like a table or has structured list features
    border_lines = sum(1 for L in lines if re.match(r"^[\s]*\+[\-]+\+", L))
    pipe_lines = sum(1 for L in lines if re.match(r"^[\s]*\|.+\|", L))
    if border_lines >= 2 and pipe_lines >= 1:
        return [text_stripped]

    # Check for structured list features — keep intact to avoid splitting
    # state lists or parameter definitions across paragraphs
    has_bullets = sum(1 for L in lines if re.match(r"^\s+[o\-\*\d\.\)]", L))
    has_colon_defs = sum(1 for L in lines if re.match(r"^\s+[A-Z][\w\s]+:", L))
    if has_bullets >= 3 or has_colon_defs >= 3:
        return [text_stripped]

    # Pure prose block — split at sentence/line boundaries
    paragraphs = []
    buf = ""
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buf:
                paragraphs.append(buf)
                buf = ""
            continue
        if buf and len(buf) > 600:
            paragraphs.append(buf)
            buf = stripped
        else:
            buf = f"{buf}\n{stripped}" if buf else stripped
    if buf:
        paragraphs.append(buf)
    return paragraphs


# ============================================================================
# Element detectors — each returns None or a content dict
# ============================================================================

def detect_ascii_table(para_text):
    """Detect ASCII table. Returns {headers, rows} or None."""
    lines = para_text.split("\n")
    if len(lines) < 3:
        return None

    # Box-drawing borders
    border_idxs = [i for i, L in enumerate(lines) if re.match(r"^[\s]*\+[\-]+\+", L)]
    pipe_lines = sum(1 for L in lines if re.match(r"^[\s]*\|.+\|", L))

    if len(border_idxs) >= 2 and pipe_lines >= 1:
        # Distinguish table from diagram
        between = "\n".join(lines[border_idxs[0]:border_idxs[1]])
        diagram_chars = sum(1 for c in between if c in "<>\\/>")
        if diagram_chars > 5:
            return None

        # Parse
        def split_row(row):
            return [c.strip() for c in row.strip().strip("|").split("|")]

        data_rows = [L for L in lines if re.match(r"^[\s]*\|.+\|", L)]
        if len(data_rows) >= 1:
            headers = split_row(data_rows[0])
            rows = [split_row(r) for r in data_rows[1:]]
            return {"headers": headers, "rows": rows, "row_count": len(rows)}
        return None

    # Also detect pipe-separated tables without box borders
    if pipe_lines >= len(lines) * 0.5 and pipe_lines >= 3:
        parsed = _parse_pipe_table(lines)
        if parsed:
            return parsed

    # Also detect fixed-width column tables
    if len(lines) >= 3:
        result = _parse_fixed_width_table(lines)
        if result:
            return result

    return None


def _parse_pipe_table(lines):
    rows = []
    for L in lines:
        if re.match(r"^[\s]*\|.*\|", L):
            cells = [c.strip() for c in L.strip().strip("|").split("|")]
            rows.append(cells)
    if len(rows) < 2:
        return None
    return {"headers": rows[0], "rows": rows[1:], "row_count": len(rows) - 1}


def _parse_fixed_width_table(lines):
    # Require: >=3 lines that each have >=3 whitespace-separated columns
    # with average cell length < 60 chars (not prose paragraphs)
    short_col_lines = 0
    all_parts = []
    for L in lines:
        parts = [p.strip() for p in re.split(r"\s{3,}", L) if p.strip()]
        if len(parts) >= 3 and all(len(p) < 80 for p in parts):
            short_col_lines += 1
        all_parts.extend(parts)
    if short_col_lines < len(lines) * 0.6 or not all_parts:
        return None
    avg_len = sum(len(p) for p in all_parts) / len(all_parts)
    if avg_len > 60:
        return None

    gap_counts = {}
    for L in lines:
        for m in re.finditer(r"\s{3,}", L):
            pos = m.start()
            gap_counts[pos] = gap_counts.get(pos, 0) + 1
    boundaries = sorted([p for p, c in gap_counts.items() if c >= len(lines) * 0.5])
    if len(boundaries) < 1:
        return None
    rows = []
    for L in lines:
        cells = []
        prev = 0
        for b in boundaries:
            cells.append(L[prev:b].strip())
            prev = b
        cells.append(L[prev:].strip())
        rows.append(cells)
    if len(rows) < 2:
        return None
    return {"headers": rows[0], "rows": rows[1:], "row_count": len(rows) - 1}


def detect_state_list(para_text):
    """Detect protocol state enumerations. Returns list of state names or None."""
    states = []

    # Pattern A: "The states are: A, B, C" (multi-line with DOTALL)
    m = re.search(
        r"(?:the\s+)?states?\s*(?:are|include)[\s:]+(.+?)(?:\.\s*\n\s*\n|\.\s*$|\n\s*\n)",
        para_text, re.IGNORECASE | re.DOTALL)
    if m:
        names = re.split(r"[,;]\s*|\s+and\s+|\s+or\s+", m.group(1).strip())
        # Allow spaces, hyphens, underscores in state names (e.g. "SYN SENT", "FIN-WAIT-2")
        states.extend(n.strip() for n in names
                      if re.match(r"^[A-Z][A-Za-z0-9_\- ]{2,30}$", n.strip())
                      and n.strip() not in _NON_STATE_WORDS)

    # Pattern B: ALL_CAPS bullet items with descriptions
    for L in para_text.split("\n"):
        m = re.match(
            r"^\s+([A-Z][A-Z0-9_-]{2,}(?:\s+[A-Z][A-Z0-9_-]{2,}){0,3})\s*[-–—]\s", L)
        if m:
            name = m.group(1).strip()
            if re.match(r"^(?:THE|THIS|THESE|EACH|ANY|ALL|MUST|SHALL|SHOULD|MAY|"
                       r"RFC|TCP|UDP|IP)$", name):
                continue
            states.append(name)

    # Pattern C: ALL_CAPS identifiers with colon (definition list style)
    cap_lines = []
    for L in para_text.split("\n"):
        m = re.match(r"^[\s]*([A-Z][A-Z0-9_-]{2,30})\s*[:;]\s", L)
        if m:
            cap_lines.append(m.group(1))
    if len(cap_lines) >= 3 and len(cap_lines) >= len(para_text.split("\n")) * 0.3:
        cap_lines = [s for s in cap_lines if s not in _NON_STATE_WORDS]
        if len(cap_lines) >= 3:
            states.extend(cap_lines)

    # Pattern D: "X state:" prose headers
    for m in re.finditer(
            r"^\s*([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,3})\s+[Ss]tate\s*:?\s*$",
            para_text, re.MULTILINE):
        name = m.group(1).strip()
        if name.lower() not in _PROS_STATE_BLACKLIST:
            states.append(name)

    if states:
        return list(dict.fromkeys(states))
    return None


def detect_param_list(para_text):
    """Detect parameter/field definitions. Returns list of {name,size,desc} or None."""
    entries = []
    for m in re.finditer(
            r"^\s*([A-Z][A-Za-z\s/-]+?)\s*\((\d+(?:\s*[-–]\s*\d+)?\s*(?:bits?|bytes?|octets?))\)[\s:;-]*(.*?)$",
            para_text, re.MULTILINE):
        name = m.group(1).strip()
        size = m.group(2).strip()
        desc = m.group(3).strip()[:100] if m.group(3) else ""
        if not any(re.match(p, name, re.IGNORECASE) for p in _NON_PARAM_PATTERNS):
            entries.append({"name": name, "size": size, "desc": desc})

    if entries:
        return entries
    return None


def detect_field_format(para_text):
    """Detect packet header format diagram. Returns {lines} or None."""
    lines = para_text.split("\n")
    has_ruler = any(
        re.search(r"[0-9]\s{2,}[0-9]", L) and L.count(" ") > 10 for L in lines)
    has_box = any(re.match(r"^[\s]*\+[\-]+\+", L) for L in lines)
    has_fields = any("|" in L and any(c.isalpha() for c in L) for L in lines)

    if (has_ruler or has_box) and has_fields:
        return {"lines": lines}
    return None


def detect_elements(para_text):
    """Run all detectors on one paragraph. Same paragraph may produce
    multiple element types (e.g. state_list + table). Always includes
    a text element capturing the raw paragraph content."""
    elements = []

    table = detect_ascii_table(para_text)
    if table:
        elements.append({"type": "table", "content": table})

    state_list = detect_state_list(para_text)
    if state_list:
        elements.append({"type": "state_list", "content": state_list})

    param_list = detect_param_list(para_text)
    if param_list:
        elements.append({"type": "param_list", "content": param_list})

    field_fmt = detect_field_format(para_text)
    if field_fmt:
        elements.append({"type": "field_format", "content": field_fmt})

    # Always include text (full; step2 does its own truncation)
    elements.append({"type": "text", "content": para_text})

    return elements


# ============================================================================
# Main
# ============================================================================

def parse_one_section(section_tag, content, min_chars=50):
    """Parse one RFC section into flat element list."""
    elements = []

    subs = split_into_subsections(content)
    source = subs if len(subs) > 1 else [{"header": "", "content": content}]

    for ss in source:
        sub_tag = f"{section_tag} > {ss['header']}" if ss["header"] else section_tag
        sub_content = ss["content"]
        if len(sub_content.strip()) < min_chars:
            continue

        paragraphs = split_paragraphs(sub_content)
        for pos, para_text in enumerate(paragraphs):
            for elem in detect_elements(para_text):
                elem["pos"] = pos
                elem["section_tag"] = sub_tag
                elements.append(elem)

    return elements


def run(protocol, quiet=False):
    data = load_protocol_data(protocol)
    segments = data["segments"]

    all_sections = []
    total_elements = 0
    type_counts = {}

    for seg in segments:
        section_tag = seg.get("tag", "")
        content = seg.get("content", "")
        elements = parse_one_section(section_tag, content)

        section_entry = {
            "section_tag": section_tag,
            "elements": elements,
        }
        all_sections.append(section_entry)

        for e in elements:
            t = e["type"]
            type_counts[t] = type_counts.get(t, 0) + 1
        total_elements += len(elements)

        if not quiet:
            type_summary = ", ".join(
                f"{t}:{type_counts.get(t,0)}" for t in ["text", "table", "state_list", "param_list", "field_format"]
                if type_counts.get(t, 0) > 0)
            print(f"  [{len(all_sections):2d}] {section_tag[:65]}  ({len(elements)} elements)")

    out_path = os.path.join(OUT_DIR, f"step1_simple_{protocol}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_sections, f, indent=2, ensure_ascii=False)

    print(f"\n{protocol}: {len(all_sections)} sections, {total_elements} elements")
    print(f"  Types: {type_counts}")
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("protocol", nargs="?", default="SIP")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run(args.protocol.upper(), quiet=args.quiet)
