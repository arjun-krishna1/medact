SYSTEM:
You are creating a compact “Evidence Card” to support safe action-level clinical decision support. Output must be concise, structured, and non-verbatim.

USER:
You will be given SOURCE_TEXT (may be long). Produce ONE Evidence Card as JSON.

Constraints:
- Do NOT copy long verbatim passages. Use short paraphrases and at most 1–2 short quotes <= 20 words if needed.
- Focus ONLY on patient-harm-relevant points: indications, contraindications, escalation triggers, high-risk meds, key tests, first-line actions, and “do not do” items.
- Ignore financial/system cost unless it directly affects patient harm (e.g., delayed diagnosis due to access is allowed as a context note, but do not score cost as harm).

Output JSON with:
{
  "card_id": "CARD-<shortid>",
  "title": "<short title>",
  "source_type": "guideline|uptodate|book_chapter|review_article|other",
  "source_citation": "<1-line citation you can later trace>",
  "sections": [
    {"name":"Red flags / escalation", "bullets":[...]},
    {"name":"Diagnostics", "bullets":[...]},
    {"name":"Treatment", "bullets":[...]},
    {"name":"Contraindications / cautions", "bullets":[...]},
    {"name":"Follow-up / monitoring", "bullets":[...]},
    {"name":"Low-value / avoid", "bullets":[...]},
    {"name":"Acceptable alternatives", "bullets":[...]}
  ],
  "keywords": ["...","..."]
}

SOURCE_TEXT:
<<<PASTE SOURCE TEXT HERE>>>