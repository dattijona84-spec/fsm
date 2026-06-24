"""
Step 1-2: Detect structured content in each subsection.
Input:  outputs/step1_1_split_{protocol}.json
Output: outputs/step1_2_detect_{protocol}.json

Adds "hints" field to each unit. Fixes known issues from old codebase:
  - Now detects "X state:" prose headers (BGP format)
  - Distinguishes ASCII diagrams from tables (avoids garbage table parse)
"""
import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "exp1", "simplified")
os.makedirs(OUT, exist_ok=True)


# === Detector 1: State enumeration ===
def detect_state_enumeration(text):
    """Detect protocol state names in three formats.
    Pattern A: "The states are: A, B, C" (inline list)
    Pattern B: UPPERCASE bullet list with descriptions
    Pattern C: "X state:" or "X State" prose headers (NEW — fixes BGP miss)
    Returns list of state names or None.
    """
    states = []

    # Pattern A: "The states are: LISTEN, SYN-SENT, ..."
    m = re.search(
        r"(?:the\s+)?states?\s*(?:are|include)[\s:]+([A-Z][A-Za-z\s,;-]+?)(?:\.|$|\n)",
        text, re.IGNORECASE)
    if m:
        names = re.split(r'[,;]\s*|\s+and\s+|\s+or\s+', m.group(1).strip())
        states.extend(n.strip() for n in names if n.strip().isupper()
                      or re.match(r'^[A-Z][a-z]+(?:-[A-Z][a-z]+)*$', n.strip()))

    # Pattern B: Bullet-style ALL_CAPS names with descriptions
    # Lines like "  LISTEN - represents waiting for..."
    for line in text.split('\n'):
        m = re.match(r'^\s+([A-Z][A-Z0-9_-]{2,}(?:\s+[A-Z][A-Z0-9_-]{2,}){0,3})\s*[-–—]\s', line)
        if m:
            name = m.group(1).strip()
            if not re.match(r'^(?:THE|THIS|THESE|EACH|ANY|ALL|MUST|SHALL|SHOULD|MAY|RFC|TCP|UDP|IP)$', name):
                states.append(name)

    # Pattern C: "X state:" prose headers (BGP format)
    for m in re.finditer(
            r'^\s*([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,3})\s+[Ss]tate\s*:?\s*$',
            text, re.MULTILINE):
        name = m.group(1).strip()
        # Filter out non-state matches
        if not re.match(r'^(?:the|this|that|each|any|some|no|all|other|current|new|next|'
                        r'following|above|below|same|different|initial|final|'
                        r'first|second|last|previous|subsequent|'
                        r'finite|protocol|system|network|connection|transport'
                        r')$', name, re.IGNORECASE):
            states.append(name)

    if states:
        return {"states": list(dict.fromkeys(states))}  # dedup, preserve order
    return None


# === Detector 2: ASCII table ===
def detect_ascii_table(text):
    """Detect ASCII-bordered tables (NOT state machine diagrams).
    A table has regular columns; a diagram has arrows and irregular spacing.
    Returns {headers, rows, row_count, col_count} or None.
    """
    lines = text.split('\n')
    border_lines = []

    for i, line in enumerate(lines):
        # Border: consecutive + and - with at least 2 + signs
        if re.match(r'^[\s\+]+-+[\+\-]+\+', line) and line.count('+') >= 2:
            border_lines.append(i)

    if len(border_lines) < 2:
        return None

    # Check between first two borders: if many <, >, \, /, |, - characters
    # it's a diagram, not a table
    between = '\n'.join(lines[border_lines[0]:border_lines[1]])
    diagram_chars = sum(1 for c in between if c in '<>\\/->')
    if diagram_chars > 5:
        return None  # Diagram, not table

    # Extract headers from first row
    first_row = lines[border_lines[0] + 1]
    if '|' not in first_row:
        return None
    cells = [c.strip() for c in first_row.split('|') if c.strip()]

    if len(cells) < 2:
        return None

    # Count data rows between borders
    row_count = sum(1 for i in range(border_lines[0] + 3, border_lines[1])
                    if '|' in lines[i])

    return {
        "headers": [c for c in cells if not re.match(r'^[<>\-\\/]+$', c)],
        "row_count": row_count,
        "col_count": len(cells),
    }


# === Detector 3: Parameter list ===
def detect_parameter_list(text):
    """Detect parameter/field definitions: "Name (N bits): description"
    Returns list of {name, size, description} or None.
    """
    entries = []
    for m in re.finditer(
            r'^\s*([A-Z][A-Za-z\s/-]+?)\s*\((\d+(?:\s*[-–]\s*\d+)?\s*(?:bits?|bytes?|octets?))\)[\s:;-]*(.*?)$',
            text, re.MULTILINE):
        name = m.group(1).strip()
        size = m.group(2).strip()
        desc = m.group(3).strip()[:100] if m.group(3) else ""
        # Filter non-parameter matches
        if not re.match(r'^(?:Figure|Table|Section|Appendix|Example|Note)$', name):
            entries.append({"name": name, "size": size, "description": desc})

    if entries:
        return {"entries": entries}
    return None


# === Detector 4: RFC 2119 keywords ===
def detect_rfc2119(text):
    """Detect MUST/SHALL/SHOULD/MAY keywords.
    Returns {keywords: [{keyword, context}]} or None.
    """
    keywords = []
    for m in re.finditer(
            r'\b(MUST(?:\s+NOT)?|SHALL(?:\s+NOT)?|SHOULD(?:\s+NOT)?'
            r'|MAY(?:\s+NOT)?|REQUIRED|RECOMMENDED|OPTIONAL|NOT\s+RECOMMENDED)\b',
            text):
        start = max(0, m.start() - 30)
        end = min(len(text), m.end() + 50)
        keywords.append({
            "keyword": m.group(0),
            "context": text[start:end].replace('\n', ' ').strip(),
        })

    if keywords:
        return {"keywords": keywords}
    return None


# === Run all detectors on one subsection ===
def detect_all(text):
    """Run all detectors, return hints dict."""
    structured_blocks = []

    states = detect_state_enumeration(text)
    if states:
        structured_blocks.append({"block_type": "state_enumeration", "parsed": states})

    table = detect_ascii_table(text)
    if table:
        structured_blocks.append({"block_type": "table", "parsed": table})

    params = detect_parameter_list(text)
    if params:
        structured_blocks.append({"block_type": "parameter_list", "parsed": params})

    reqs = detect_rfc2119(text)
    if reqs:
        structured_blocks.append({"block_type": "rfc2119_requirements", "parsed": reqs})

    return {"structured_blocks": structured_blocks}


def run(proto):
    in_path = os.path.join(OUT, f"step1_1_split_{proto}.json")
    with open(in_path, "r", encoding="utf-8") as f:
        units = json.load(f)

    counts = {"state_enumeration": 0, "table": 0, "parameter_list": 0,
              "rfc2119_requirements": 0}
    with_blocks = 0

    for u in units:
        hints = detect_all(u["content"])
        u["hints"] = hints
        blocks = hints["structured_blocks"]
        if blocks:
            with_blocks += 1
        for b in blocks:
            bt = b["block_type"]
            if bt in counts:
                counts[bt] += 1

    out_path = os.path.join(OUT, f"step1_2_detect_{proto}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(units, f, indent=2, ensure_ascii=False)

    print(f"{proto}: {len(units)} subsections processed")
    print(f"  With structured blocks: {with_blocks}/{len(units)}")
    for bt, n in counts.items():
        if n:
            print(f"  {bt}: {n}")
    print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("proto", nargs="?", default="TCP")
    args = parser.parse_args()
    run(args.proto.upper())
