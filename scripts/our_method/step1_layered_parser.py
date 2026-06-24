"""
Step 1 (Section 3.3): Semantic-Structural Layered Parsing

================================================================================
DESIGN RATIONALE: Generalization from PDF Visual Layers to Text Semantic Layers
================================================================================

Original motivation (ISO 13400 PDF + PyMuPDF):
  - Input:  Binary PDF file with mixed content types
  - Layer 1: PyMuPDF extracts text layer (text blocks with positions)
  - Layer 2: PyMuPDF extracts vector/table layer (line art, drawn tables)
  - Layer 3: Camelot/tabula extracts embedded tables → structured JSON
  - Output: (text_chunks, table_jsons, graphic_infos) bound to chapter numbers

Core insight: Heterogeneous content (prose, tables, diagrams, parameter lists)
must be SEPARATED before LLM extraction. Without separation, structured data
is flattened into narrative prose, causing information loss and hallucination.

Generalization to PSMBench (RFC plain text):
  The original design separates VISUAL layers in a PDF. PSMBench provides
  pre-extracted plain text — no visual layer separation is needed. However,
  the SAME insight applies at the semantic level: RFC text contains embedded
  structured content (ASCII tables, parameter definitions, state enumerations,
  header-format diagrams) that must be SEPARATED from narrative prose before
  LLM extraction.

  - Input:  PSMBench *_segments.json (pre-chunked RFC text by section)
  - Layer 1: Classify content type within each section (prose / table /
             parameter_list / state_enum / field_format)
  - Layer 2: Detect and parse structured blocks embedded in plain text
  - Layer 3: Convert detected blocks to normalized JSON with source metadata
  - Output:  Enriched sections with content_type labels and structured hints

Why this generalization is valid:
  1. The METHOD (layer separation → structured extraction) is invariant to
     whether the layers are visual or semantic. This is the contribution.
  2. RFC plain text still contains heterogeneous structures — ASCII tables,
     field-format diagrams, parameter lists, state enumerations — that are
     structurally distinct from narrative prose.
  3. Pre-identifying these blocks gives the downstream LLM (Step 2 / Section 3.4)
     explicit structural hints, reducing hallucination.
  4. When applied back to ISO 13400 PDF, the visual-layer path is restored;
     the semantic-layer path demonstrated here validates the approach.

Output schema (enriched segment):
  {
    "tag": "Section 3.3.2. States",       # original section tag
    "content": "...",                       # original full text
    "content_type": "mixed",                # dominant type classification
    "content_layers": {
      "prose_blocks": [...],                # narrative paragraphs
      "structured_blocks": [
        {
          "block_type": "table | field_list | state_enum | requirement | timer_ref",
          "paragraph_index": 5,
          "char_offset": 1234,
          "raw_text": "...",
          "parsed": { ... }                 # structured JSON if parseable
        }
      ],
      "rfc2119_requirements": [...]         # MUST/SHALL/SHOULD statements
    },
    "source_binding": {
      "section_tag": "Section 3.3.2. States",
      "rfc_number": "RFC9293",
      "protocol": "TCP"
    }
  }
"""

import json
import re
import os
from typing import Any
from collections import OrderedDict


# ============================================================================
# Content Type Definitions
# ============================================================================

CONTENT_TYPES = {
    "prose":            "Narrative/descriptive text with no structured data",
    "structured_list":  "Enumerated or bulleted list of definitions/parameters",
    "ascii_table":      "Contains ASCII-art table with borders or column alignment",
    "state_enum":       "Explicit enumeration of protocol states",
    "field_format":     "Binary header/packet field layout description",
    "mixed":            "Contains multiple content types",
}

# RFC 2119 requirement keywords
RFC2119_KEYWORDS = [
    "MUST", "MUST NOT", "REQUIRED", "SHALL", "SHALL NOT",
    "SHOULD", "SHOULD NOT", "RECOMMENDED", "MAY", "OPTIONAL",
]

# ============================================================================
# Pattern Detectors
# ============================================================================

def _split_paragraphs(text: str) -> list[dict]:
    """Split text into paragraphs with index and char offset tracking.

    First tries subsection header splitting (e.g. "3.1.", "3.3.2.").
    Falls back to blank-line splitting if no subsection headers found.
    """
    # Try subsection header splitting first
    subsections = _split_by_subsections(text)
    if len(subsections) > 1:
        paragraphs = []
        for ss in subsections:
            # Further split each subsection by blank lines
            sub_paras = _split_by_blank_lines(ss["content"], start_offset=ss["char_offset"])
            for sp in sub_paras:
                sp["subsection"] = ss["header"]
            paragraphs.extend(sub_paras)
        return paragraphs

    # Fall back to blank-line splitting
    return _split_by_blank_lines(text)


def _split_by_subsections(text: str) -> list[dict]:
    """Split RFC text by subsection header patterns.

    Detects headers like:
      "3.1.  Header Format"
      "3.3.2.  State Machine Overview"
      "A.1.  TCP Options"
      "Appendix B.  TCP Requirement Summary"
    """
    # RFC subsection header pattern: number.number(.number)* followed by title
    SUBSECTION_RE = re.compile(
        r"^\s*(\d+(?:\.\d+)+\.?)\s+([A-Z][^\n]+)$",
        re.MULTILINE
    )
    # Also match appendix-style headers
    APPENDIX_RE = re.compile(
        r"^\s*(Appendix\s+[A-Z]\.)\s+([^\n]+)$",
        re.MULTILINE
    )
    # Detect "X state:" prose headers (BGP/PPP format, missed by number patterns)
    STATE_HEADER_RE = re.compile(
        r"^([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,2})\s+state\s*:?\s*$",
        re.MULTILINE | re.IGNORECASE
    )

    # Find all subsection boundaries
    boundaries = []
    for pat in [SUBSECTION_RE, APPENDIX_RE, STATE_HEADER_RE]:
        for m in pat.finditer(text):
            boundaries.append((m.start(), m.group(0).strip()))

    if len(boundaries) < 2:
        return []  # Not enough subsections to split

    # Sort by position
    boundaries.sort(key=lambda x: x[0])

    # Split text at boundaries
    subsections = []
    for i, (pos, header) in enumerate(boundaries):
        next_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        content = text[pos:next_pos]
        subsections.append({
            "header": header,
            "char_offset": pos,
            "content": content,
        })

    return subsections


def _split_by_blank_lines(text: str, start_offset: int = 0) -> list[dict]:
    """Split text by blank lines (fallback method)."""
    paragraphs = []
    offset = start_offset
    for i, block in enumerate(text.split("\n\n")):
        stripped = block.strip()
        if stripped:
            paragraphs.append({
                "index": i,
                "char_offset": offset,
                "text": stripped,
                "lines": stripped.split("\n"),
            })
        offset += len(block) + 2  # +2 for \n\n
    return paragraphs


def _detect_ascii_table(para: dict) -> dict | None:
    """Detect if a paragraph contains an ASCII-art table.

    Patterns:
    - Box-drawing characters: +---+---+ or | val | val |
    - Consistent pipe-separated columns
    - Repeated dash/equals separators spanning >40 chars
    """
    lines = para["lines"]
    if len(lines) < 3:
        return None

    # Pattern A: Box-drawing with +---+ borders
    border_lines = sum(1 for L in lines if re.match(r"^[\s]*\+[\-]+\+", L))
    pipe_lines = sum(1 for L in lines if re.match(r"^[\s]*\|.+\|", L))
    if border_lines >= 2 and pipe_lines >= 1:
        # Distinguish ASCII table from state machine diagram
        # Diagrams have arrows, irregular spacing, and diagram-specific chars
        border_idxs = [i for i, L in enumerate(lines) if re.match(r"^[\s]*\+[\-]+\+", L)]
        if len(border_idxs) >= 2:
            between = '\n'.join(lines[border_idxs[0]:border_idxs[1]])
            diagram_chars = sum(1 for c in between if c in '<>\\/>')
            if diagram_chars > 5:
                return None  # Diagram, not table
        return _parse_box_table(lines)

    # Pattern B: Pipe-separated without borders (markdown-style)
    pipe_count = sum(1 for L in lines if L.count("|") >= 2)
    if pipe_count >= len(lines) * 0.6:
        return _parse_pipe_table(lines)

    # Pattern C: Fixed-width column alignment (>3 columns suggested by consistent spacing)
    if len(lines) >= 3:
        if _detect_fixed_width_columns(lines):
            return _parse_fixed_width_table(lines)

    return None


def _parse_box_table(lines: list[str]) -> dict | None:
    """Parse ASCII table with +---+ borders into structured form."""
    # Filter to header and data rows (skip border lines)
    data_rows = [L for L in lines if re.match(r"^[\s]*\|.+\|", L)]

    if len(data_rows) < 1:
        return None

    def _split_row(row: str) -> list[str]:
        # Remove leading/trailing | and split by |
        inner = row.strip().strip("|")
        return [cell.strip() for cell in inner.split("|")]

    headers = _split_row(data_rows[0]) if len(data_rows) >= 1 else []
    rows = [_split_row(r) for r in (data_rows[1:] if len(data_rows) > 1 else data_rows)]

    return {
        "table_type": "box_drawing",
        "headers": headers,
        "rows": rows,
        "row_count": len(rows),
        "col_count": len(headers) if headers else (len(rows[0]) if rows else 0),
    }


def _parse_pipe_table(lines: list[str]) -> dict | None:
    """Parse pipe-separated table."""
    rows = []
    for L in lines:
        if re.match(r"^[\s]*\|.*\|", L):
            cells = [c.strip() for c in L.strip().strip("|").split("|")]
            rows.append(cells)

    if len(rows) < 2:
        return None

    headers = rows[0]
    data = rows[1:]

    return {
        "table_type": "pipe_separated",
        "headers": headers,
        "rows": data,
        "row_count": len(data),
        "col_count": len(headers),
    }


def _detect_fixed_width_columns(lines: list[str]) -> bool:
    """Detect if lines share consistent column-aligned structure.

    Real tables have: short cell content, multiple columns, consistent alignment.
    Regular prose has: long sentences, only 2 pseudo-columns (label + paragraph).
    """
    if len(lines) < 3:
        return False

    # Must have at least SOME lines with multiple whitespace-separated short tokens
    # (real table cells are short, not full sentences)
    short_col_lines = 0
    for L in lines:
        # Split by 3+ spaces (column gaps)
        parts = [p.strip() for p in re.split(r"\s{3,}", L) if p.strip()]
        # Real table row: 3+ columns, each cell < 80 chars (not a paragraph)
        if len(parts) >= 3 and all(len(p) < 80 for p in parts):
            short_col_lines += 1

    # Need majority of lines to look like table rows
    if short_col_lines < len(lines) * 0.6:
        return False

    # Also check: average cell content length should be < 60 chars
    # (prose cells tend to be 100+ chars)
    all_parts = []
    for L in lines:
        parts = [p.strip() for p in re.split(r"\s{3,}", L) if p.strip()]
        all_parts.extend(parts)
    if all_parts:
        avg_len = sum(len(p) for p in all_parts) / len(all_parts)
        if avg_len > 60:
            return False  # too verbose for a table

    return True


def _parse_fixed_width_table(lines: list[str]) -> dict | None:
    """Heuristic fixed-width column parsing via whitespace gaps."""
    # Find column boundaries from consistent whitespace gaps across all lines
    gap_counts = OrderedDict()
    for L in lines:
        for m in re.finditer(r"\s{3,}", L):
            pos = m.start()
            gap_counts[pos] = gap_counts.get(pos, 0) + 1

    # Gaps present in >50% of lines are column boundaries
    boundaries = sorted([p for p, c in gap_counts.items() if c >= len(lines) * 0.5])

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

    return {
        "table_type": "fixed_width",
        "headers": rows[0],
        "rows": rows[1:],
        "row_count": len(rows) - 1,
        "col_count": len(rows[0]) if rows else 0,
    }


def _detect_parameter_list(para: dict) -> dict | None:
    """Detect if a paragraph is a structured parameter/field definition list.

    Patterns:
    - Lines matching "Name: Description" or "Name (N bits): Description"
    - Lines matching "field_name = value" or "field_name ::= definition"
    - Repeated key-value pattern across multiple lines
    - Indented lists where each item starts with a capitalized term followed by colon
    """
    lines = para["lines"]
    if len(lines) < 2:
        return None

    entries = []
    patterns = [
        # "FieldName (N bits/bytes/octets): Description..."
        r"^[\s]*([A-Z][\w\s\-]+?)\s*\((\d+[\s]*(?:bits?|bytes?|octets?))\)\s*:?\s*(.*)$",
        # "FieldName: N bits. Description..."
        r"^[\s]*([A-Z][\w\s\-]+?)\s*:\s*(\d+[\s]*(?:bits?|bytes?|octets?))[\.\s]+(.*)$",
        # "FieldName: Description"
        r"^[\s]*([A-Z][\w\s\-]{2,40})\s*:\s+(.+)$",
        # "o  FieldName - Description"
        r"^[\s]*[o\-\*•]\s+([A-Z][\w\s\-]+?)\s*[-–—]\s+(.+)$",
    ]

    for L in lines:
        for pat in patterns:
            m = re.match(pat, L)
            if m:
                groups = m.groups()
                entry = {"name": groups[0].strip()}
                if len(groups) == 3:
                    if any(c.isdigit() for c in groups[1]):
                        entry["size"] = groups[1].strip()
                        entry["description"] = groups[2].strip() if groups[2] else ""
                    else:
                        entry["description"] = f"{groups[1]} {groups[2]}".strip()
                elif len(groups) == 2:
                    entry["description"] = groups[1].strip()
                entries.append(entry)
                break

    # Filter out common false positives (labels that look like param names but aren't)
    _non_param_patterns = [
        r"^(Figure|Table|Case|Step|Appendix|Section|Chapter)\s*\d",  # reference labels
        r"^(NOTA BENE|Note|IMPORTANT|WARNING|CAUTION)$",              # admonitions
        r"^(ID\s*\d+|Control ID|Feature Number)$",                    # identifier refs
    ]
    entries = [
        e for e in entries
        if not any(re.match(p, e["name"], re.IGNORECASE) for p in _non_param_patterns)
    ]

    if len(entries) >= 2:
        return {
            "list_type": "parameter_definitions",
            "entry_count": len(entries),
            "entries": entries,
        }

    return None


def _detect_state_enumeration(para: dict) -> dict | None:
    """Detect if a paragraph enumerates protocol states.

    Patterns:
    - "The states are: STATE1, STATE2, STATE3"
    - Bullet lists of ALL_CAPS names
    - Lines like "STATE_NAME: description of state"
    - Explicit "state machine" or "state diagram" section content
    """
    text = para["text"]
    lines = para["lines"]

    # Common protocol acronyms and RFC keywords that are NOT protocol states
    _non_state_words = {
        "TCP", "UDP", "IP", "RFC", "MUST", "SHALL", "SHOULD", "MAY",
        "NOT", "OPTIONAL", "REQUIRED", "RECOMMENDED",
        "BGP", "DHCP", "FTP", "IMAP", "MQTT", "NNTP", "POP3", "PPP",
        "PPTP", "RTSP", "SIP", "SMTP", "MSL", "ACK", "SYN", "FIN",
        "RST", "PSH", "URG", "ECE", "CWR", "NS", "IANA", "ISO",
        "MTU", "MSS", "TTL", "TOS", "DSCP", "ECN", "PMTU", "DCCP",
    }

    # Pattern A: "The states are: ..." or "states include: ..."
    # State names in RFCs may contain: ALL_CAPS, hyphens (SYN-SENT), digits (FIN-WAIT-2)
    STATE_NAME_RE = r"[A-Z][A-Z0-9_\-]{2,30}"
    m = re.search(
        r"(?:states?\s*(?:are|include|is|defined)\s*[:;]?\s*)"
        rf"((?:{STATE_NAME_RE}[,\s;]+)+(?:and\s+)?{STATE_NAME_RE})",
        text, re.IGNORECASE | re.DOTALL
    )
    if m:
        state_text = m.group(1)
        # Extract individual state names
        states = [s for s in re.findall(STATE_NAME_RE, state_text) if s not in _non_state_words]
        if len(states) >= 3:
            return {
                "enum_type": "inline_state_list",
                "states": list(set(states)),
                "count": len(set(states)),
            }

    # Pattern B: Bullet/enumerated list of ALL_CAPS items (allow hyphens, digits)
    STATE_BULLET_RE = r"[A-Z][A-Z0-9_\-]{2,30}"
    cap_entries = []
    for L in lines:
        m = re.match(rf"^[\s]*[o\-\*•\d\.\)]+\s*({STATE_BULLET_RE})\b", L)
        if m:
            cap_entries.append(m.group(1))

    # Filter out common non-state keywords
    cap_entries = [s for s in cap_entries if s not in _non_state_words]

    if len(cap_entries) >= 3:
        return {
            "enum_type": "bulleted_state_list",
            "states": list(set(cap_entries)),
            "count": len(set(cap_entries)),
        }

    # Pattern C: Lines starting with ALL_CAPS identifier followed by colon/description
    STATE_CAP_RE = r"[A-Z][A-Z0-9_\-]{2,30}"
    cap_lines = []
    for L in lines:
        m = re.match(rf"^[\s]*({STATE_CAP_RE})\s*[:;]\s", L)
        if m:
            cap_lines.append(m.group(1))

    if len(cap_lines) >= 3 and len(cap_lines) >= len(lines) * 0.3:
        cap_lines = [s for s in cap_lines if s not in _non_state_words]
        if len(cap_lines) >= 3:
            return {
                "enum_type": "definition_list",
                "states": list(set(cap_lines)),
                "count": len(set(cap_lines)),
            }

    # Pattern D: "X state:" prose headers (BGP/PPP format)
    # Detects "Idle state:", "Connect state:", "Active state:", etc.
    _prose_state_blacklist = {
        "the", "this", "that", "each", "any", "some", "no", "all", "other",
        "current", "new", "next", "following", "above", "below", "same",
        "different", "initial", "final", "first", "second", "last",
        "previous", "subsequent", "finite", "protocol", "system", "network",
        "connection", "transport",
    }
    prose_states = []
    for m in re.finditer(
            r'^\s*([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,3})\s+[Ss]tate\s*:?\s*$',
            text, re.MULTILINE):
        name = m.group(1).strip()
        if name.lower() not in _prose_state_blacklist:
            prose_states.append(name)

    if prose_states:
        return {
            "enum_type": "prose_state_headers",
            "states": list(dict.fromkeys(prose_states)),
            "count": len(set(prose_states)),
        }

    return None


def _detect_rfc2119_requirements(para: dict) -> list[dict]:
    """Extract RFC 2119 requirement statements from a paragraph."""
    requirements = []
    for i, L in enumerate(para["lines"]):
        for kw in RFC2119_KEYWORDS:
            # Match keyword as standalone word
            if re.search(r"\b" + re.escape(kw) + r"\b", L):
                requirements.append({
                    "keyword": kw,
                    "line_index": i,
                    "text": L.strip(),
                })
                break  # one requirement per line
    return requirements


def _detect_timer_mentions(para: dict) -> list[dict]:
    """Detect timer/timeout mentions in a paragraph."""
    timers = []
    patterns = [
        # "NAME timer" or "NAME timeout"
        r"([A-Z][\w\s\-]{2,30}?(?:timer|timeout|Timer|Timeout))\b",
        # "timeout of N seconds/minutes/ms"
        r"(?:timeout|timer)\s+(?:of\s+)?(\d+[\s]*(?:seconds?|minutes?|ms|milliseconds?))",
        # "N-second/minute/ms timer/timeout"
        r"(\d+[\s]*[-]?(?:second|minute|ms|millisecond)[\s]*(?:timer|timeout))",
    ]
    for i, L in enumerate(para["lines"]):
        for pat in patterns:
            for m in re.finditer(pat, L, re.IGNORECASE):
                timers.append({
                    "text": m.group(1).strip(),
                    "line_index": i,
                    "context": L.strip(),
                })
    return timers


def _detect_field_format(para: dict) -> dict | None:
    """Detect binary header/packet field layout descriptions.

    Common in RFCs:
    ```
     0                   1                   2                   3
     0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1 2 3 4 5 6 7 8 9 0 1
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    |          Source Port          |       Destination Port        |
    +-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
    ```
    """
    lines = para["lines"]
    # Detect the ruler line with bit positions
    has_ruler = any(re.search(r"[0-9]\s{2,}[0-9]", L) and L.count(" ") > 10 for L in lines)
    # Detect box-drawing field separators
    has_box = any(re.match(r"^[\s]*\+[\-]+\+", L) for L in lines)
    # Detect pipe-separated field names
    has_fields = any("|" in L and any(c.isalpha() for c in L) for L in lines)

    if (has_ruler or has_box) and has_fields:
        return {
            "format_type": "packet_header_diagram",
            "has_ruler": has_ruler,
            "has_box_borders": has_box,
            "raw_lines": lines,
        }

    return None


# ============================================================================
# Main Parser
# ============================================================================

def classify_section_content(paragraphs: list[dict]) -> str:
    """Classify the dominant content type of a section based on its paragraphs."""
    type_scores = {t: 0 for t in CONTENT_TYPES}

    for p in paragraphs:
        if _detect_ascii_table(p):
            type_scores["ascii_table"] += 1
        if _detect_state_enumeration(p):
            type_scores["state_enum"] += 1
        if _detect_parameter_list(p):
            type_scores["structured_list"] += 1
        if _detect_field_format(p):
            type_scores["field_format"] += 1

    # If no structured types detected, it's prose
    if sum(type_scores.values()) == 0:
        return "prose"

    # If multiple types detected, it's mixed
    non_zero = [t for t, s in type_scores.items() if s > 0]
    if len(non_zero) == 1:
        return non_zero[0]
    return "mixed"


def parse_section(seg: dict, protocol: str = "", rfc: str = "") -> dict:
    """Parse one RFC section: classify content, extract structured blocks, bind metadata.

    Args:
        seg: PSMBench segment dict with 'tag' and 'content' keys.
        protocol: Protocol name (e.g. 'TCP').
        rfc: RFC number (e.g. 'RFC9293').

    Returns:
        Enriched segment dict as described in module docstring.
    """
    tag = seg.get("tag", "")
    content = seg.get("content", "")

    paragraphs = _split_paragraphs(content)
    content_type = classify_section_content(paragraphs)

    # Extract structured blocks from each paragraph
    structured_blocks = []

    for p in paragraphs:
        # ASCII table
        table = _detect_ascii_table(p)
        if table:
            structured_blocks.append({
                "block_type": "table",
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                "raw_text": p["text"][:500],
                "parsed": table,
            })
            # NOTE: do NOT continue here — same paragraph may also contain
            # state enumerations or parameter lists (e.g. large sections with
            # multiple content types).

        # Parameter/field list
        param_list = _detect_parameter_list(p)
        if param_list:
            structured_blocks.append({
                "block_type": "parameter_list",
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                "raw_text": p["text"][:500],
                "parsed": param_list,
            })

        # State enumeration
        state_enum = _detect_state_enumeration(p)
        if state_enum:
            structured_blocks.append({
                "block_type": "state_enumeration",
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                "raw_text": p["text"][:500],
                "parsed": state_enum,
            })

        # Field format diagram
        field_fmt = _detect_field_format(p)
        if field_fmt:
            structured_blocks.append({
                "block_type": "field_format",
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                "raw_text": p["text"][:500],
                "parsed": field_fmt,
            })

    # Extract RFC 2119 requirements across all paragraphs
    all_requirements = []
    for p in paragraphs:
        reqs = _detect_rfc2119_requirements(p)
        if reqs:
            all_requirements.extend([{
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                **r,
            } for r in reqs])

    # Extract timer mentions
    all_timers = []
    for p in paragraphs:
        timers = _detect_timer_mentions(p)
        if timers:
            all_timers.extend([{
                "paragraph_index": p["index"],
                "char_offset": p["char_offset"],
                **t,
            } for t in timers])

    # Build content_layers
    content_layers: dict[str, Any] = {
        "prose_blocks": [
            {"paragraph_index": p["index"], "char_offset": p["char_offset"], "text": p["text"][:300]}
            for p in paragraphs
            if not any(
                b["paragraph_index"] == p["index"] for b in structured_blocks
            )
        ],
        "structured_blocks": structured_blocks,
    }
    if all_requirements:
        content_layers["rfc2119_requirements"] = all_requirements
    if all_timers:
        content_layers["timer_mentions"] = all_timers

    return {
        "tag": tag,
        "content": content,
        "content_type": content_type,
        "content_layers": content_layers,
        "source_binding": {
            "section_tag": tag,
            "protocol": protocol,
            "rfc": rfc,
        },
        "statistics": {
            "total_chars": len(content),
            "paragraph_count": len(paragraphs),
            "structured_block_count": len(structured_blocks),
            "requirement_count": len(all_requirements),
        },
    }


def parse_all_sections(segments: list[dict], protocol: str = "", rfc: str = "") -> list[dict]:
    """Parse all sections of a protocol.

    Args:
        segments: List of PSMBench segment dicts.
        protocol: Protocol name.
        rfc: RFC identifier.

    Returns:
        List of enriched section dicts.
    """
    results = []
    for seg in segments:
        enriched = parse_section(seg, protocol=protocol, rfc=rfc)
        results.append(enriched)
    return results


def print_section_summary(enriched_sections: list[dict]):
    """Print a human-readable summary of parsed sections."""
    print(f"\n{'='*70}")
    print(f"Layered Parsing Results: {len(enriched_sections)} sections")
    print(f"{'='*70}")

    type_counts: dict[str, int] = {}
    total_tables = 0
    total_params = 0
    total_states = 0
    total_reqs = 0
    total_timers = 0

    for sec in enriched_sections:
        ct = sec["content_type"]
        type_counts[ct] = type_counts.get(ct, 0) + 1

        blocks = sec["content_layers"]["structured_blocks"]
        for b in blocks:
            if b["block_type"] == "table":
                total_tables += 1
            elif b["block_type"] == "parameter_list":
                total_params += b["parsed"].get("entry_count", 0)
            elif b["block_type"] == "state_enumeration":
                total_states += b["parsed"].get("count", 0)

        total_reqs += len(sec["content_layers"].get("rfc2119_requirements", []))
        total_timers += len(sec["content_layers"].get("timer_mentions", []))

    print(f"\nContent type distribution:")
    for t, c in sorted(type_counts.items()):
        print(f"  {t}: {c} sections")

    print(f"\nStructured content detected:")
    print(f"  ASCII tables:        {total_tables}")
    print(f"  Parameter entries:   {total_params}")
    print(f"  State enumerations:  {total_states}")
    print(f"  RFC 2119 reqs:       {total_reqs}")
    print(f"  Timer mentions:      {total_timers}")


# ============================================================================
# CLI
# ============================================================================

def main():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

    from exp1_kg.config import PROTOCOLS, load_protocol_data

    proto = sys.argv[1] if len(sys.argv) > 1 else "TCP"
    print(f"Running layered parser on {proto}...")

    data = load_protocol_data(proto)
    segments = data["segments"]

    # Detect RFC number from first segment's tag or filename
    rfc = ""
    for seg in segments:
        m = re.search(r"[Rr][Ff][Cc]\s*(\d+)", seg.get("tag", ""))
        if m:
            rfc = f"RFC{m.group(1)}"
            break

    enriched = parse_all_sections(segments, protocol=proto, rfc=rfc)

    # Print summary
    print_section_summary(enriched)

    # Print detail for sections with structured content
    print(f"\n{'='*70}")
    print("Sections with structured content:")
    print(f"{'='*70}")
    for sec in enriched:
        if sec["content_type"] != "prose":
            blocks = sec["content_layers"]["structured_blocks"]
            block_types = [b["block_type"] for b in blocks]
            print(f"\n  [{sec['content_type']}] {sec['tag']}")
            print(f"    Blocks: {block_types}")
            for b in blocks:
                print(f"    → {b['block_type']}: {json.dumps(b['parsed'], ensure_ascii=False)[:200]}")

    # Save enriched output
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "exp1", "step1"
    )
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"step1_layered_{proto}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(enriched, f, indent=2, ensure_ascii=False)
    print(f"\nEnriched output saved to: {out_path}")


if __name__ == "__main__":
    main()
