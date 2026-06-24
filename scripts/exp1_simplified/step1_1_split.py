"""
Step 1-1: Subsection splitting.
Input:  PSMBench _segments.json
Output: outputs/step1_1_split_{protocol}.json

Splits sections at "N.N. Title" and "Appendix X. Title" boundaries.
No content detection — that's step1_2.
"""
import json, os, sys, re, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(HERE, "..")
sys.path.insert(0, SCRIPTS)

from exp1_kg.config import load_protocol_data

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "exp1", "simplified")
os.makedirs(OUT, exist_ok=True)

# Subsection headers: "3.1. Title", "3.3.2. Title", "Appendix B. Title"
SUBSECTION_RE = re.compile(
    r"^\s*(\d+(?:\.\d+)+\.?)\s+([A-Z][^\n]+)$", re.MULTILINE)
APPENDIX_RE = re.compile(
    r"^\s*(Appendix\s+[A-Z]\.)\s+([^\n]+)$", re.MULTILINE)

# Also detect state headers like "Idle state:" that the old splitter missed
STATE_HEADER_RE = re.compile(
    r"^([A-Z][a-zA-Z_-]*(?:\s+[A-Z][a-zA-Z_-]*){0,2})\s+state\s*:?\s*$",
    re.MULTILINE | re.IGNORECASE)


def split_into_subsections(text):
    """Split text at subsection boundaries. Returns list of {header, content}."""
    boundaries = []
    for pat in [SUBSECTION_RE, APPENDIX_RE, STATE_HEADER_RE]:
        for m in pat.finditer(text):
            boundaries.append((m.start(), m.group(0).strip()))

    if len(boundaries) < 2:
        # Can't split — return as single unit
        return [{"header": "", "content": text, "char_offset": 0}]

    boundaries.sort(key=lambda x: x[0])
    subs = []
    for i, (pos, header) in enumerate(boundaries):
        next_pos = boundaries[i + 1][0] if i + 1 < len(boundaries) else len(text)
        content = text[pos:next_pos]
        subs.append({"header": header, "content": content, "char_offset": pos})
    return subs


def run(proto):
    data = load_protocol_data(proto)
    segments = data["segments"]

    units = []
    for seg in segments:
        tag = seg.get("tag", "")
        content = seg.get("content", "")

        if len(content) > 10000:
            subs = split_into_subsections(content)
            for ss in subs:
                if len(ss["content"].strip()) >= 50:
                    sub_tag = f"{tag} > {ss['header']}" if ss["header"] else tag
                    units.append({
                        "section_tag": sub_tag,
                        "content": ss["content"],
                        "char_offset": ss.get("char_offset", 0),
                    })
        elif len(content.strip()) >= 50:
            units.append({
                "section_tag": tag,
                "content": content,
                "char_offset": 0,
            })

    out_path = os.path.join(OUT, f"step1_1_split_{proto}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(units, f, indent=2, ensure_ascii=False)

    print(f"{proto}: {len(segments)} sections -> {len(units)} subsections")
    print(f"  Saved: {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("proto", nargs="?", default="TCP")
    args = parser.parse_args()
    run(args.proto.upper())
