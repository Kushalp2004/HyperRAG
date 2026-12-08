import json
import re
from typing import Any

import requests

TRIPLE_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "triples": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "predicate": {"type": "string"},
                    "object": {"type": "string"},
                },
                "required": ["subject", "predicate", "object"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["triples"],
    "additionalProperties": False,
}

_PREDICATES = (
    "replaced",
    "replaces",
    "caused",
    "causes",
    "reduced",
    "reduces",
    "uses",
    "used",
    "improves",
    "improved",
    "accelerates",
    "accelerated",
    "compresses",
    "compressed",
    "enables",
    "enabled",
    "stores",
    "stored",
    "requires",
    "required",
    "runs on",
    "powered by",
    "prevents",
    "prevented",
)

_CLAUSE_PATTERN = re.compile(
    r"^\s*(?P<subject>.+?)\s+"
    r"(?P<predicate>" + "|".join(re.escape(p) for p in _PREDICATES) + r")"
    r"\s+(?P<object>.+?)\s*$",
    flags=re.IGNORECASE,
)


def _clean_phrase(phrase: str) -> str:
    cleaned = re.sub(r"\s+", " ", phrase.strip(" \t\r\n.,;:!?\"'"))
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def validate_triples(raw: Any) -> list[dict[str, str]]:
    """Validates and normalizes extracted triples into {subject, predicate, object}."""
    if isinstance(raw, dict) and "triples" in raw:
        items = raw["triples"]
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Expected a list of triples or a dict with 'triples'.")

    validated: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        subj = str(item.get("subject", "")).strip()
        pred = str(item.get("predicate", "")).strip()
        obj = str(item.get("object", "")).strip()
        if subj and pred and obj:
            validated.append({"subject": subj, "predicate": pred, "object": obj})
    return validated


class TripleExtractor:
    """Neuro-symbolic (subject, predicate, object) triple extractor.

    Uses Ollama structured JSON output as primary backend, with deterministic
    regex/clause pattern extraction as an offline fallback.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        ollama_url: str = "http://localhost:11434/api/chat",
        backend: str = "auto",
        timeout: float = 5.0,
    ):
        if backend not in ("auto", "ollama", "rule"):
            raise ValueError("backend must be 'auto', 'ollama', or 'rule'.")
        self.model = model
        self.ollama_url = ollama_url
        self.backend = backend
        self.timeout = timeout
        self.last_backend_used: str = ""

    def extract(self, text: str) -> list[dict[str, str]]:
        """Extracts structured (subject, predicate, object) triples from text."""
        if self.backend == "rule":
            self.last_backend_used = "rule"
            return self._extract_rule_based(text)

        try:
            triples = self._extract_ollama(text)
            self.last_backend_used = "ollama"
            return triples
        except (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            requests.exceptions.RequestException,
            ValueError,
            json.JSONDecodeError,
        ):
            if self.backend == "ollama":
                raise
            self.last_backend_used = "rule"
            return self._extract_rule_based(text)

    def _extract_ollama(self, text: str) -> list[dict[str, str]]:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0},
            "format": TRIPLE_JSON_SCHEMA,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Extract factual (subject, predicate, object) triples from the "
                        "input text. Return JSON matching the schema."
                    ),
                },
                {"role": "user", "content": text},
            ],
        }
        resp = requests.post(self.ollama_url, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        parsed = json.loads(content)
        return validate_triples(parsed)

    def _extract_rule_based(self, text: str) -> list[dict[str, str]]:
        triples: list[dict[str, str]] = []
        clauses = re.split(r"[.;\n]+", text)
        for clause in clauses:
            clause = clause.strip()
            if not clause:
                continue
            match = _CLAUSE_PATTERN.match(clause)
            if not match:
                continue
            subj = _clean_phrase(match.group("subject"))
            pred = re.sub(r"\s+", " ", match.group("predicate").strip().lower())
            obj = _clean_phrase(match.group("object"))
            if subj and pred and obj:
                triples.append({"subject": subj, "predicate": pred, "object": obj})
        return validate_triples(triples)
