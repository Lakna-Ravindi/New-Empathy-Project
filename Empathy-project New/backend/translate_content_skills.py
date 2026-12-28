"""One-time / reusable translator for output/content_skills.json.

Generates output/content_skills.si.json (Sinhala) and
output/content_skills.ta.json (Tamil) while preserving all IDs, URLs,
paths, types, and structural fields.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
SOURCE_FILE = OUTPUT_DIR / "content_skills.json"

TRANSLATABLE_KEYS = {
    "alt_text",
    "answer",
    "caption",
    "category_name",
    "completion_feedback",
    "completion_message",
    "content",
    "content_after_images",
    "context",
    "correct",
    "definition",
    "description",
    "display_category",
    "duration",
    "explanation",
    "feedback",
    "grounding_practices",
    "group_subtitle",
    "group_title",
    "heading",
    "important_note",
    "incorrect",
    "instructions",
    "key_concepts",
    "label",
    "objective",
    "objective_title",
    "options",
    "question",
    "reflection_question",
    "resources",
    "scenario",
    "situation",
    "skill_title",
    "summary",
    "term",
    "text",
    "title",
}

TARGET_LANGUAGES = {
    "si": "Sinhala (සිංහල)",
    "ta": "Tamil (தமிழ்)",
}


def collect_translatable_strings(node: Any, out: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in TRANSLATABLE_KEYS:
                if isinstance(value, str) and value.strip():
                    out.add(value)
                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            out.add(item)
                        else:
                            collect_translatable_strings(item, out)
                    continue
            collect_translatable_strings(value, out)
    elif isinstance(node, list):
        for item in node:
            collect_translatable_strings(item, out)


def apply_translations(node: Any, translations: dict[str, str]) -> Any:
    if isinstance(node, dict):
        result = {}
        for key, value in node.items():
            if key in TRANSLATABLE_KEYS:
                if isinstance(value, str):
                    result[key] = translations.get(value, value)
                    continue
                if isinstance(value, list):
                    result[key] = [
                        translations.get(item, item)
                        if isinstance(item, str)
                        else apply_translations(item, translations)
                        for item in value
                    ]
                    continue
            if (
                key == "correct_answer"
                and isinstance(value, str)
                and value in translations
            ):
                result[key] = translations[value]
            else:
                result[key] = apply_translations(value, translations)
        return result
    if isinstance(node, list):
        return [apply_translations(item, translations) for item in node]
    return node


def translate_batch(
    client: genai.Client,
    model_name: str,
    target_language_label: str,
    batch: list[str],
) -> dict[str, str]:
    payload = {str(i): text for i, text in enumerate(batch)}
    prompt = (
        f"Translate every string value in the following JSON object from English to {target_language_label}.\n"
        "Rules:\n"
        "1. Return ONLY a valid JSON object with the exact same numeric string keys (\"0\", \"1\", ...).\n"
        "2. Preserve all newlines (\\n), markdown formatting, arrows (→), numbers, and punctuation.\n"
        "3. Use natural, clear, empathetic educational language suitable for university students.\n"
        "4. Do not omit any key.\n\n"
        f"Input JSON:\n{json.dumps(payload, ensure_ascii=False)}"
    )

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )
    raw = (response.text or "").strip()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from translation model.")

    mapped: dict[str, str] = {}
    for i, source_text in enumerate(batch):
        translated = parsed.get(str(i))
        mapped[source_text] = (
            translated if isinstance(translated, str) and translated.strip() else source_text
        )
    return mapped


def translate_via_gtx(text: str, lang_code: str) -> str:
    if not text or not text.strip():
        return text
    if len(text) > 1000:
        if "\n" in text:
            parts = text.split("\n")
            return "\n".join(translate_via_gtx(part, lang_code) if part.strip() else part for part in parts)
        if ". " in text:
            parts = text.split(". ")
            return ". ".join(translate_via_gtx(part, lang_code) if part.strip() else part for part in parts)

    url = (
        "https://translate.googleapis.com/translate_a/single"
        f"?client=gtx&sl=en&tl={urllib.parse.quote(lang_code)}&dt=t&q={urllib.parse.quote(text)}"
    )
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            translated = "".join(part[0] for part in data[0] if part and part[0])
            return translated or text
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return text


def translate_all(
    client: genai.Client | None,
    model_name: str,
    lang_code: str,
    lang_label: str,
    strings: list[str],
    batch_size: int = 20,
) -> dict[str, str]:
    translations: dict[str, str] = {}
    total_batches = (len(strings) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = strings[start : start + batch_size]
        succeeded = False

        if client is not None:
            try:
                batch_map = translate_batch(client, model_name, lang_label, batch)
                translations.update(batch_map)
                print(
                    f"[{lang_code}] Batch {batch_idx + 1}/{total_batches} "
                    f"({len(translations)}/{len(strings)} strings) via {model_name}",
                    flush=True,
                )
                succeeded = True
            except Exception as exc:
                print(
                    f"[{lang_code}] Batch {batch_idx + 1} Gemini error ({exc}); using fallback.",
                    file=sys.stderr,
                    flush=True,
                )

        if not succeeded:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda s: translate_via_gtx(s, lang_code), batch))
            for src, dst in zip(batch, results):
                translations[src] = dst
            print(
                f"[{lang_code}] Batch {batch_idx + 1}/{total_batches} "
                f"({len(translations)}/{len(strings)} strings) via fallback translator",
                flush=True,
            )

    return translations


def main() -> int:
    load_dotenv(BASE_DIR / ".env")
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    if not SOURCE_FILE.exists():
        print(f"Source file not found: {SOURCE_FILE}", file=sys.stderr)
        return 1

    with SOURCE_FILE.open("r", encoding="utf-8") as f:
        source_data = json.load(f)

    unique_strings_set: set[str] = set()
    collect_translatable_strings(source_data, unique_strings_set)
    unique_strings = sorted(unique_strings_set)
    print(f"Collected {len(unique_strings)} unique translatable strings.", flush=True)

    client = genai.Client(api_key=api_key) if api_key else None

    requested_langs = sys.argv[1:] or list(TARGET_LANGUAGES.keys())
    for lang_code in requested_langs:
        if lang_code not in TARGET_LANGUAGES:
            print(f"Unsupported language code: {lang_code}", file=sys.stderr)
            return 1
        lang_label = TARGET_LANGUAGES[lang_code]
        translations = translate_all(client, model_name, lang_code, lang_label, unique_strings)
        translated_data = apply_translations(source_data, translations)

        out_path = OUTPUT_DIR / f"content_skills.{lang_code}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(translated_data, f, ensure_ascii=False, indent=2)
        print(f"Wrote {out_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
