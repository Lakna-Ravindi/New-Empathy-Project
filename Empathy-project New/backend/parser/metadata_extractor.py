import re
from pathlib import Path


RUNNING_HEADER_FOOTER_PATTERN = re.compile(
    r"^\s*UNESCO\s+MGIEP\s*[—–-]\s*SEEK\s+Learning\s+Curriculum\s+Study\s+Guide\s*\(Skills\s+\d+[–-]\d+\)\s*Page\s+\d+\s+of\s+\d+\s*$",
    re.IGNORECASE,
)

COVER_METADATA_PATTERNS = [
    re.compile(
        r"^\s*UNESCO\s+MGIEP\s*[—–-]\s*MAHATMA\s+GANDHI\s+INSTITUTE\s+OF\s+EDUCATION\s+FOR\s+PEACE\s+AND\s+SUSTAINABLE\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*DEVELOPMENT\s+SEEK\s+Learning\s+Curriculum\s+Study\s+Guide\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*Objective-by-Objective\s+Structured\s+Notes\s+Across\s+All\s+8\s+Skills\s*$",
        re.IGNORECASE,
    ),
]

# Visual diagram/infographic descriptions observed directly in the 66-page SEEK PDF
VISUAL_DIAGRAM_DESCRIPTIONS = {
    4: [
        {
            "y0": 162.0,
            "title": "Visual Diagram: The Resilient Zone / State of Equilibrium (Normal Rhythm)",
            "text": (
                "Visual Diagram (Page 4, based on the Community Resiliency Model, Trauma Resource Institute): "
                "Shows 'THE RESILIENT ZONE' (State of equilibrium) as a shaded band between upper and lower boundaries, "
                "with a smooth black wave oscillating naturally inside the zone."
            ),
            "visual_elements": [
                "Upper boundary line",
                "Shaded band labeled THE RESILIENT ZONE",
                "Smooth black wave staying within the band",
                "Attribution: Based on the Community Resiliency Model, the Trauma Resource Institute",
            ],
        },
        {
            "y0": 353.0,
            "title": "Visual Diagram: Traumatic/Stressful Trigger Event",
            "text": (
                "Visual Diagram (Page 4): Shows 'Traumatic/Stressful Event or Stressful/Traumatic Triggers' "
                "hitting the wave inside 'THE RESILIENT ZONE' with an orange burst/spark at the point of impact."
            ),
            "visual_elements": [
                "Label: Traumatic/Stressful Event or Stressful/Traumatic Triggers",
                "Orange burst/spark on the wave inside THE RESILIENT ZONE",
            ],
        },
        {
            "y0": 528.0,
            "title": "Visual Diagram: Bumped Out of the Resilient Zone (Dysregulation)",
            "text": (
                "Visual Diagram (Page 4): Shows a traumatic/stressful trigger knocking the nervous system out of "
                "'THE RESILIENT ZONE', depicted as a jagged red wave spiking above the upper boundary (stuck on high / hyper-arousal) "
                "and dropping below the lower boundary (stuck on low / hypo-arousal)."
            ),
            "visual_elements": [
                "Label: Traumatic/Stressful Event or Stressful/Traumatic Triggers",
                "Orange burst trigger point",
                "Jagged red wave spiking above and below THE RESILIENT ZONE",
            ],
        },
    ],
    5: [
        {
            "y0": 274.0,
            "title": "Visual Infographic (Commented [v5]): Parasympathetic Nerves",
            "text": (
                "Visual Infographic (Page 5, Commented [v5]): PARASYMPATHETIC NERVES — "
                "constricts pupils; stimulates saliva flow; slows heart rate; constricts bronchi; "
                "stimulates stomach, pancreas, intestines; stimulates bile release; contracts bladder."
            ),
            "visual_elements": [
                "constricts pupils",
                "stimulates saliva flow",
                "slows heart rate",
                "constricts bronchi",
                "stimulates stomach, pancreas, intestines",
                "stimulates bile release",
                "contracts bladder",
            ],
        },
    ],
    6: [
        {
            "y0": 425.0,
            "title": "Visual Infographic: Viva Voce Survival Guide — Four Ways to Settle Your Body Before the Panel Calls Your Name",
            "text": (
                "Visual Infographic (Page 6): VIVA VOCE SURVIVAL GUIDE — Four ways to settle your body before the panel calls your name. "
                "Cold hands, a pounding heart and a mind that rehearses one line on repeat are your sympathetic nervous system doing its job. "
                "These steps help it stand down. "
                "STEP 1: Name what is happening — Clammy palms, a fast pulse and a blank mind form a stress response, not a sign you are unprepared. Naming it removes some of the surprise. "
                "STEP 2: Breathe out longer than you breathe in — Try four counts in and six counts out for about a minute. A long exhale engages the vagus nerve, which slows the heart. "
                "STEP 3: Hold three ideas, not one line — Rehearse your thesis as three key points. If one sentence slips away, the idea behind it can still carry your answer. "
                "STEP 4: Ground your body — Press your feet into the floor, drop your shoulders and rub your palms together to warm them before you walk in. "
                "If your mind goes blank: pause, breathe out slowly, then restart from one of your three key points."
            ),
            "visual_elements": [
                "STEP 1: Name what is happening",
                "STEP 2: Breathe out longer than you breathe in (4 counts in, 6 counts out)",
                "STEP 3: Hold three ideas, not one line",
                "STEP 4: Ground your body (feet into floor, drop shoulders, warm palms)",
                "Recovery tip: If your mind goes blank, pause, breathe out slowly, restart from one of three key points",
            ],
        },
    ],
    16: [
        {
            "y0": 349.0,
            "title": "Visual Diagram: Metacognitive Awareness (Mind-as-a-Puppy Metaphor)",
            "text": (
                "Visual Diagram (Page 16): Metacognitive Awareness — Illustrates a person ('Metacognitive awareness') "
                "holding an 'Object of attention' connected by a leash ('Mindfulness') to a playful puppy ('Mind')."
            ),
            "visual_elements": [
                "Person labeled Metacognitive awareness",
                "Object held in hand labeled Object of attention",
                "Leash labeled Mindfulness",
                "Puppy labeled Mind",
            ],
        },
    ],
    22: [
        {
            "y0": 308.0,
            "title": "Visual Diagram: Spark to Forest Fire (Ekman Atlas of Emotions Model)",
            "text": (
                "Visual Diagram (Page 22, Ekman, P. and Ekman, E., The Atlas of Emotions): Spark to Forest Fire — "
                "Pre-condition leads to Trigger (influenced by Event and Perception Database), leading to State "
                "(accompanied by Physical Change and Psychological Change), leading to either Beneficial Action or Harmful Action, "
                "and finally Post-condition, all occurring within a Selective Filtering Period."
            ),
            "visual_elements": [
                "Pre-condition",
                "Event -> Trigger <- Perception Database",
                "State (Physical Change, Psychological Change)",
                "Beneficial Action / Harmful Action",
                "Post-condition",
                "Selective Filtering Period",
            ],
        },
    ],
    29: [
        {
            "y0": 366.0,
            "title": "Visual Diagram: Müller-Lyer Optical Illusion (Thinking Traps)",
            "text": (
                "Visual Diagram (Page 29): <image 1> and <Image 2> showing two horizontal lines of equal length "
                "with inward-pointing vs outward-pointing arrowheads (Müller-Lyer illusion), with vertical alignment guides "
                "in Image 2 demonstrating that both lines are the exact same length despite appearing different."
            ),
            "visual_elements": [
                "<image 1>: Two horizontal lines with opposite arrowheads",
                "<Image 2>: Vertical dotted alignment lines proving equal length",
            ],
        },
    ],
}


def is_running_header_or_footer(text: str) -> bool:
    """Detect running headers/footers with page numbers like 'Page X of 24'."""
    if not text:
        return False
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return bool(RUNNING_HEADER_FOOTER_PATTERN.match(cleaned))


def is_cover_metadata(text: str) -> bool:
    """Detect PDF cover title banners that are not part of the curriculum body."""
    if not text:
        return False
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    return any(pat.match(cleaned) for pat in COVER_METADATA_PATTERNS)


def is_document_metadata(text: str) -> bool:
    """Check if block text is document metadata (running header/footer or cover title)."""
    return is_running_header_or_footer(text) or is_cover_metadata(text)


def _load_fitz():
    try:
        import fitz
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "PDF extraction requires PyMuPDF, but its native _mupdf DLL "
            "could not be loaded. Run the API from server.py to use the "
            "existing knowledge base, or repair the Windows Application "
            "Control policy/PyMuPDF installation before rebuilding it."
        ) from exc
    return fitz


def _normalize_redline_artifacts(text: str) -> str:
    """Fix minor spacing/typo artifacts produced by PDF redline tracked changes."""
    if not text:
        return text
    replacements = [
        ("Statem of equilibrium", "State of equilibrium"),
        ("statem of equilibrium", "state of equilibrium"),
        ("equilibriumand", "equilibrium and"),
        ("equilibriummay", "equilibrium may"),
        ("equilibriumfor", "equilibrium for"),
        ("equilibriumis", "equilibrium is"),
        ("equilibrium(the", "equilibrium (the"),
        ("Bsket 3", "Basket 3"),
        ("acn change", "can change"),
        ("iInsert a video", "Insert a video"),
    ]
    for old, new in replacements:
        text = text.replace(old, new)
    return re.sub(r"[ \t]+", " ", text).strip()


def _extract_horizontal_lines(page):
    """Collect horizontal vector lines used for strikethroughs in tracked-changes PDFs."""
    hlines = []
    for dr in page.get_drawings():
        rect = dr.get("rect")
        if rect and rect.height < 3.5 and rect.width > 1.5:
            hlines.append(rect)
    return hlines


def _extract_line_without_strikethrough(line, hlines):
    """Return resolved text of a rawdict line, excluding struck-through characters."""
    kept_chars = []
    del_chars = []
    font_name = ""
    font_size = 0.0

    for span in line.get("spans", []):
        if not font_name:
            font_name = span.get("font", "")
            font_size = span.get("size", 0.0)
        for ch in span.get("chars", []):
            cx0, cy0, cx1, cy1 = ch["bbox"]
            ch_mid_x = (cx0 + cx1) / 2.0
            ch_h = max(cy1 - cy0, 1.0)
            struck = False
            for r in hlines:
                if r.x0 - 0.5 <= ch_mid_x <= r.x1 + 0.5:
                    ry = (r.y0 + r.y1) / 2.0
                    rel_y = (ry - cy0) / ch_h
                    if 0.25 <= rel_y <= 0.72:
                        struck = True
                        break
            if struck:
                del_chars.append(ch["c"])
            else:
                if del_chars and kept_chars and not kept_chars[-1].isspace() and not ch["c"].isspace():
                    if del_chars[-1].isspace():
                        kept_chars.append(" ")
                del_chars.clear()
                kept_chars.append(ch["c"])

    text = _normalize_redline_artifacts("".join(kept_chars))
    return text, font_size, font_name


def _extract_structured_tables(page):
    """Extract real inner content tables (excluding Word Track Changes outer wrapper)."""
    structured = []
    try:
        tabs = page.find_tables()
    except Exception:
        return structured

    for t_idx, t in enumerate(tabs.tables):
        x0, y0, x1, y1 = t.bbox
        # Skip the full-page Word Track Changes wrapper table
        if x0 < 60 and x1 > 600:
            continue
        raw_rows = t.extract()
        if not raw_rows or len(raw_rows) < 2:
            continue

        # Clean None cells while preserving column alignment per row
        cleaned_rows = []
        for row in raw_rows:
            cells = [
                _normalize_redline_artifacts(re.sub(r"\s+", " ", c))
                if isinstance(c, str) and c.strip()
                else ""
                for c in row
            ]
            non_empty = [c for c in cells if c]
            if non_empty:
                cleaned_rows.append(non_empty)

        if len(cleaned_rows) < 2:
            continue
        max_cols = max(len(r) for r in cleaned_rows)
        if max_cols < 2:
            continue

        # Merge wrapped header-only second row if needed (e.g. ["Time", "Visual", "Voice-over / on-screen"] + ["text"])
        if len(cleaned_rows) >= 2 and len(cleaned_rows[1]) == 1 and len(cleaned_rows[0]) >= 2:
            cleaned_rows[0][-1] = f"{cleaned_rows[0][-1]} {cleaned_rows[1][0]}".strip()
            cleaned_rows.pop(1)

        if len(cleaned_rows) < 2:
            continue

        structured.append({
            "table_index": t_idx,
            "bbox": t.bbox,
            "rows": cleaned_rows,
        })
    return structured


def _bbox_inside_any(bbox, table_bboxes, pad=4.0):
    bx0, by0, bx1, by1 = bbox
    cx = (bx0 + bx1) / 2.0
    cy = (by0 + by1) / 2.0
    for tx0, ty0, tx1, ty1 in table_bboxes:
        if (tx0 - pad) <= cx <= (tx1 + pad) and (ty0 - pad) <= cy <= (ty1 + pad):
            return True
    return False


def _format_table_text(rows):
    """Format structured table rows as readable pipe-delimited text."""
    lines = []
    for row in rows:
        lines.append(" | ".join(cell for cell in row if cell))
    return "\n".join(lines)


def _group_margin_comments(raw_margin_blocks):
    """Group right-margin comment blocks into clean Commented [vX] entries, skipping Formatted/v4."""
    comments = []
    current = None
    skip_current = False

    for y0, text in raw_margin_blocks:
        if text.startswith("Formatted:"):
            continue
        match = re.match(r"^Commented\s*\[(v\d+)\]\s*:\s*(.*)$", text, re.IGNORECASE | re.DOTALL)
        if match:
            if current and not skip_current:
                comments.append(current)
            cid = match.group(1).lower()
            body = _normalize_redline_artifacts(match.group(2))
            # Commented [v4] is an editorial note ("I think this is too technical lets remove this")
            skip_current = (cid == "v4")
            current = {
                "comment_id": cid,
                "y0": y0,
                "text": body,
            }
        elif current and not skip_current:
            current["text"] = _normalize_redline_artifacts(f"{current['text']} {text}")

    if current and not skip_current:
        comments.append(current)
    return comments


def extract_blocks(pdf_path, include_metadata=True):
    """Extract logical paragraphs, tables, approved comments, and visual diagrams from PDF.

    Resolves Word tracked-changes redlines by removing struck-through characters at the
    character level, filters out Word formatting margin noise, and preserves approved
    Commented [v1]-[v6] additions, structured tables, and visual diagram descriptions.
    """
    pdf_path = Path(pdf_path)
    fitz = _load_fitz()

    blocks = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document):
            pno = page_number + 1
            hlines = _extract_horizontal_lines(page)
            tables = _extract_structured_tables(page)
            table_bboxes = [t["bbox"] for t in tables]
            page_data = page.get_text("rawdict")

            page_items = []
            raw_margin = []

            for block_index, block in enumerate(page_data.get("blocks", [])):
                if "lines" not in block:
                    continue

                if block["bbox"][0] >= 425:
                    margin_text = " ".join(
                        "".join(ch["c"] for ch in sp.get("chars", []))
                        for ln in block["lines"]
                        for sp in ln.get("spans", [])
                    ).strip()
                    if margin_text:
                        raw_margin.append((block["bbox"][1], re.sub(r"\s+", " ", margin_text).strip()))
                    continue

                # Skip page 1's floating pre-chapter redline paste above Skill 1 (covered in Commented [v6] on p.5)
                if pno == 1 and block["bbox"][1] < 280:
                    continue

                # Skip text blocks that are already captured inside a structured inner table
                if table_bboxes and _bbox_inside_any(block["bbox"], table_bboxes):
                    continue

                lines = []
                for line_index, line in enumerate(block["lines"]):
                    text, font_size, font_name = _extract_line_without_strikethrough(line, hlines)
                    if not text:
                        continue
                    lines.append({
                        "line_index": line_index,
                        "text": text,
                        "font_size": font_size,
                        "font_name": font_name,
                    })

                for item_index, item in enumerate(_logical_items(lines)):
                    is_meta = is_document_metadata(item["text"])
                    if not include_metadata and is_meta:
                        continue
                    page_items.append({
                        "page": pno,
                        "block_index": block_index,
                        "item_index": item_index,
                        "line_index": item["line_index"],
                        "text": item["text"],
                        "font_size": item["font_size"],
                        "font_name": item["font_name"],
                        "is_metadata": is_meta,
                        "source_kind": "body",
                        "_y0": block["bbox"][1],
                    })

            # Add structured tables in vertical page order
            for t in tables:
                table_text = _format_table_text(t["rows"])
                page_items.append({
                    "page": pno,
                    "block_index": 900 + t["table_index"],
                    "item_index": 0,
                    "line_index": 0,
                    "text": table_text,
                    "font_size": 8.4,
                    "font_name": "Table",
                    "is_metadata": False,
                    "source_kind": "table",
                    "table_rows": t["rows"],
                    "_y0": t["bbox"][1],
                })

            # Add approved margin comments (v1, v2, v3, v5, v6)
            for mc in _group_margin_comments(raw_margin):
                if mc["comment_id"] == "v5":
                    # v5 is the Parasympathetic Nerves infographic handled in VISUAL_DIAGRAM_DESCRIPTIONS
                    continue
                page_items.append({
                    "page": pno,
                    "block_index": 950,
                    "item_index": 0,
                    "line_index": 0,
                    "text": mc["text"],
                    "font_size": 8.4,
                    "font_name": "Comment",
                    "is_metadata": False,
                    "source_kind": "comment",
                    "comment_id": mc["comment_id"],
                    "_y0": mc["y0"],
                })

            # Add visual diagram descriptions
            for v_idx, vis in enumerate(VISUAL_DIAGRAM_DESCRIPTIONS.get(pno, [])):
                page_items.append({
                    "page": pno,
                    "block_index": 980 + v_idx,
                    "item_index": 0,
                    "line_index": 0,
                    "text": vis["text"],
                    "title": vis["title"],
                    "font_size": 8.4,
                    "font_name": "Visual",
                    "is_metadata": False,
                    "source_kind": "visual",
                    "visual_elements": vis["visual_elements"],
                    "_y0": vis["y0"],
                })

            page_items.sort(key=lambda it: (it.get("_y0", 0.0), it.get("block_index", 0), it.get("item_index", 0)))
            for it in page_items:
                it.pop("_y0", None)
            blocks.extend(page_items)

    return _merge_continuations(blocks)


def _logical_items(lines):
    """Join wrapped lines, while keeping bullet items as separate blocks."""
    items = []
    current = None
    bullet_pending = False

    def flush():
        nonlocal current
        if current and current["text"].strip():
            items.append(current)
        current = None

    for line in lines:
        text = line["text"].strip()
        if _is_bullet(text):
            flush()
            bullet_pending = True
            continue

        bullet_text = _strip_bullet(text)
        starts_bullet = bullet_text != text
        if starts_bullet:
            flush()
            text = bullet_text
            bullet_pending = True

        if bullet_pending:
            flush()

        if current is None:
            current = {
                "line_index": line["line_index"],
                "text": text,
                "font_size": line["font_size"],
                "font_name": line["font_name"],
            }
        else:
            current["text"] = _join_text(current["text"], text)
        bullet_pending = False

    flush()
    return items


def _is_bullet(text):
    return text in {"-", "•", "●", "\uf0b7"}


def _strip_bullet(text):
    return text.lstrip("-•●\uf0b7 ").strip()


def _join_text(left, right):
    if not left:
        return right
    if not right:
        return left
    if left.endswith("-"):
        return left[:-1] + right
    if right[0] in ",.;:!?)]}":
        return left + right
    return f"{left} {right}"


def _merge_continuations(blocks):
    """Join paragraphs split by a page break when the next block continues a sentence."""
    merged = []
    for block in blocks:
        if (
            merged
            and merged[-1].get("source_kind", "body") == "body"
            and block.get("source_kind", "body") == "body"
            and _is_continuation(merged[-1]["text"], block["text"])
        ):
            merged[-1]["text"] = _join_text(merged[-1]["text"], block["text"])
            continue
        merged.append(block)
    return merged


def _is_continuation(previous, current):
    previous = previous.strip()
    current = current.strip()
    if not previous or not current or not current[0].islower():
        return False
    if previous[-1] in ".!?;:)\"'":
        return False
    return previous[-1].isalnum() or previous[-1] in ",-"


if __name__ == "__main__":
    pdf = Path(__file__).resolve().parents[2] / "data" / "SEEK_Learning.pdf"

    result = extract_blocks(pdf)

    for item in result[:10]:
        print(item)
