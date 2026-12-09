"""Offline guards over LLM-generated SPARQL.

All helpers here are pure and network-free:

- :func:`normalise_sparql` strips stray markdown fences / labels from raw output.
- :func:`validate_syntax` parses a prefixed query locally with rdflib (advisory).
- :func:`build_known_vocabulary` / :func:`find_unknown_uris` check that the
  ``oeo:``/``obo:`` CURIEs used actually exist in the vocabulary.
- :func:`build_relation_schema` / :func:`find_range_violations` /
  :func:`summarise_predicate_schema` add schema (domain/range) awareness.
- :func:`extract_literal_mentions` pulls the string literals a query filters on
  (used to fetch real near-miss labels on empty results).
- :func:`existing_values_probe` turns a query that found nothing into one that
  lists the values its string constraints could have matched.

``oekg:`` is intentionally never validated as vocabulary: that prefix namespaces
concrete instance identifiers (scenario/bundle UUIDs), not closed terms.
"""

from __future__ import annotations

import contextlib
import difflib
import io
import re
import warnings
from typing import Any, Iterable

# CURIEs for any prefix we know about (used when harvesting prompt/vocab terms).
_CURIE_RE = re.compile(r"\b(?:oeo|obo|oekg|dc):[A-Za-z0-9_\-]+")
# String literals, so a colon inside FILTER CONTAINS("a:b") is never matched.
_STRING_RE = re.compile(r"\"[^\"]*\"|'[^']*'")
# Only these prefixes are validated against the closed vocabulary.
_VALIDATED_PREFIXES = ("oeo:", "obo:")

# A direct triple of the form ``<pred-curie> <object-curie> .`` (object in a
# real object position, terminated by . ; or }). Used for range validation.
# The predicate must follow a real subject position (a variable, ``<iri>``,
# CURIE subject, or a ``;`` predicate-list continuation) so property paths
# (``oeo:a/oeo:b``) and ``VALUES`` lists are not mistaken for triples.
_DIRECT_TRIPLE_RE = re.compile(
    r"(?:[?$]\w+|<[^>]+>|;|(?:oeo|obo|oekg|dc):[A-Za-z0-9_]+)\s+"
    r"((?:oeo|obo|oekg|dc):[A-Za-z0-9_]+)\s+"
    r"((?:oeo|obo|oekg|dc):[A-Za-z0-9_]+)\s*(?=[.;}])"
)

# Markdown fences / leading labels the model may emit despite instructions.
_FENCE_OPEN_RE = re.compile(r"^```[A-Za-z]*[ \t]*\r?\n?")
_FENCE_CLOSE_RE = re.compile(r"\r?\n?```\s*$")
_LABEL_RE = re.compile(r"^(?:SPARQL|Query)\s*:\s*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Output normalisation + local syntax validation (feature #3)
# ---------------------------------------------------------------------------


def normalise_sparql(text: str) -> str:
    """Strip markdown fences and a leading ``SPARQL:``/``Query:`` label.

    Deliberately does NOT require a leading query keyword, so a
    ``<bot-information>`` reply passes through unchanged.
    """
    cleaned = text.strip()
    if not cleaned:
        return cleaned
    if cleaned.startswith("```"):
        cleaned = _FENCE_OPEN_RE.sub("", cleaned)
        cleaned = _FENCE_CLOSE_RE.sub("", cleaned)
        cleaned = cleaned.strip()
    cleaned = _LABEL_RE.sub("", cleaned)
    return cleaned.strip()


def validate_syntax(prefixed_query: str) -> str | None:
    """Return a parser error string if the (prefixed) query is invalid, else None.

    Advisory only: rdflib may reject queries the OEP would accept, so callers
    must never hard-block on a non-None result. Returns ``None`` (no-op) if
    rdflib is not installed. The query MUST already carry its PREFIX block, or
    every ``oeo:``/``obo:`` term raises an "unknown prefix" error.
    """
    try:
        from rdflib.plugins.sparql import prepareQuery
    except ImportError:
        return None

    # Some literals (e.g. xsd:dateTime) make rdflib's parser warn to stderr;
    # keep it quiet so logs stay clean.
    try:
        with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter("ignore")
            prepareQuery(prefixed_query)
        return None
    except Exception as exc:  # noqa: BLE001 - any parse failure is advisory
        return str(exc)


# ---------------------------------------------------------------------------
# Vocabulary existence check (feature: URI validation)
# ---------------------------------------------------------------------------


def build_known_vocabulary(resources: Any) -> set[str]:
    """Return every controlled-vocabulary CURIE the model may legitimately use."""
    known: set[str] = set(resources.ids)
    for doc in resources.documents_dict.values():
        if not isinstance(doc, dict):
            continue
        for key in ("domain", "range"):
            for entry in doc.get(key, []) or []:
                uri = entry.get("uri") if isinstance(entry, dict) else None
                if uri:
                    known.add(uri)
    known.update(_CURIE_RE.findall(resources.sparql_system_prompt))
    return known


def build_label_index(resources: Any) -> dict[str, str]:
    """Map every vocabulary CURIE with a known label to that label."""
    labels: dict[str, str] = {}
    for doc_id, doc in resources.documents_dict.items():
        if not isinstance(doc, dict):
            continue
        for key in ("domain", "range"):
            for entry in doc.get(key, []) or []:
                if isinstance(entry, dict) and entry.get("uri") and entry.get("label"):
                    labels.setdefault(entry["uri"], entry["label"])
        if doc.get("label"):
            labels[doc_id] = doc["label"]
    return labels


def query_term_labels(query: str, labels: dict[str, str]) -> dict[str, str]:
    """Return ``{curie: label}`` for each labelled vocabulary term used in ``query``."""
    return {term: labels[term] for term in dict.fromkeys(_CURIE_RE.findall(query)) if term in labels}


def find_unknown_uris(
    query: str,
    known: Iterable[str],
    documents: dict | None = None,
    max_suggestions: int = 1,
) -> dict[str, tuple[str | None, str | None]]:
    """Map each unknown ``oeo:``/``obo:`` CURIE to ``(suggestion, label)``."""
    known_set = set(known)
    candidates = [k for k in known_set if k.startswith(_VALIDATED_PREFIXES)]
    stripped = _STRING_RE.sub('""', query)

    unknown: dict[str, tuple[str | None, str | None]] = {}
    for match in _CURIE_RE.finditer(stripped):
        term = match.group(0)
        if not term.startswith(_VALIDATED_PREFIXES):
            continue
        if term in known_set or term in unknown:
            continue
        close = difflib.get_close_matches(term, candidates, n=max_suggestions, cutoff=0.7)
        suggestion = close[0] if close else None
        label = None
        if suggestion and documents:
            doc = documents.get(suggestion)
            if isinstance(doc, dict):
                label = doc.get("label")
        unknown[term] = (suggestion, label)
    return unknown


# ---------------------------------------------------------------------------
# Schema (domain/range) awareness (feature #4)
# ---------------------------------------------------------------------------


def build_relation_schema(resources: Any) -> dict[str, dict[str, Any]]:
    """Index relation predicates -> their declared domain/range.

    ``closed`` is True only when the range is a non-empty list of class CURIEs
    with no ``Literal`` sentinel; those are the predicates whose direct object
    we can validate offline without subclass closure.
    """
    pred_uris = set(getattr(resources, "relation_ids", set()))
    if not pred_uris:
        pred_uris = {
            k for k, v in resources.documents_dict.items()
            if isinstance(v, dict) and "range" in v
        }

    schema: dict[str, dict[str, Any]] = {}
    for uri in pred_uris:
        doc = resources.documents_dict.get(uri)
        if not isinstance(doc, dict):
            continue
        range_entries = [e for e in doc.get("range", []) or [] if isinstance(e, dict)]
        has_literal = any(e.get("uri") == "Literal" for e in range_entries)
        range_pairs = [
            (e["uri"], e.get("label") or e["uri"])
            for e in range_entries
            if e.get("uri") and e["uri"] != "Literal"
        ]
        domain = [
            e.get("label") or e.get("uri")
            for e in doc.get("domain", []) or []
            if isinstance(e, dict)
        ]
        schema[uri] = {
            "label": doc.get("label") or uri,
            "domain": domain,
            "range_uris": frozenset(u for u, _ in range_pairs),
            "range_labels": [lbl for _, lbl in range_pairs],
            "range_label_map": dict(range_pairs),
            "closed": bool(range_pairs) and not has_literal,
        }
    return schema


def find_range_violations(
    query: str, schema: dict[str, dict[str, Any]], max_suggestions: int = 1
) -> dict[str, dict[str, Any]]:
    """Flag direct ``?s PRED oeo:CLASS .`` objects outside PRED's closed range."""
    stripped = _STRING_RE.sub('""', query)
    violations: dict[str, dict[str, Any]] = {}
    for match in _DIRECT_TRIPLE_RE.finditer(stripped):
        pred, obj = match.group(1), match.group(2)
        info = schema.get(pred)
        if not info or not info["closed"]:
            continue
        if not obj.startswith(_VALIDATED_PREFIXES):
            continue
        if obj in info["range_uris"] or pred in violations:
            continue
        close = difflib.get_close_matches(
            obj, list(info["range_uris"]), n=max_suggestions, cutoff=0.6
        )
        suggestion = close[0] if close else None
        violations[pred] = {
            "object": obj,
            "pred_label": info["label"],
            "range_labels": info["range_labels"],
            "suggestion": (suggestion, info["range_label_map"].get(suggestion) if suggestion else None),
        }
    return violations


def summarise_predicate_schema(
    query: str, schema: dict[str, dict[str, Any]], max_range_labels: int = 40
) -> dict[str, dict[str, Any]]:
    """Return domain/range labels for every known predicate used in the query."""
    stripped = _STRING_RE.sub('""', query)
    used: dict[str, dict[str, Any]] = {}
    for match in _CURIE_RE.finditer(stripped):
        curie = match.group(0)
        info = schema.get(curie)
        if info is None or curie in used:
            continue
        used[curie] = {
            "label": info["label"],
            "domain": info["domain"],
            "range_labels": info["range_labels"][:max_range_labels],
        }
    return used


# ---------------------------------------------------------------------------
# Literal extraction for near-miss repair (feature #5)
# ---------------------------------------------------------------------------


def extract_literal_mentions(query: str) -> list[str]:
    """Return the de-quoted contents of every string literal in the query."""
    mentions: list[str] = []
    seen: set[str] = set()
    for match in _STRING_RE.finditer(query):
        inner = match.group(0)[1:-1].strip()
        if not inner or inner in seen:
            continue
        seen.add(inner)
        mentions.append(inner)
    return mentions


# ---------------------------------------------------------------------------
# What an empty query's string constraints could have matched
# ---------------------------------------------------------------------------

# Fresh variables that stand in for string literals in a triple's object position.
PROBE_VARIABLE = "oekgValue"
_SELECT_RE = re.compile(r"\bSELECT\b", re.IGNORECASE)
_FILTER_OPEN_RE = re.compile(r"\bFILTER\s*\(", re.IGNORECASE)
_VARIABLE_RE = re.compile(r"[?$](\w+)")
# A string literal (group 1) with its optional language tag or datatype.
_LITERAL_TERM_RE = re.compile(
    r"(\"[^\"]*\"|'[^']*')(?:@[A-Za-z][A-Za-z0-9-]*|\^\^(?:<[^>]*>|[A-Za-z][\w-]*:[\w-]*))?"
)
# What may follow an object: the end of a triple or group, or a keyword.
_AFTER_OBJECT_RE = re.compile(r"\s*(?:[.;,}]|[A-Za-z])")
_VALUES_BLOCK_RE = re.compile(r"\bVALUES\s+(?:[?$]\w+|\([^)]*\))\s*\{[^}]*\}", re.IGNORECASE)


def _past_string(text: str, i: int) -> int:
    """Index just past the string literal whose opening quote is ``text[i]``."""
    end = text.find(text[i], i + 1)
    return len(text) if end == -1 else end + 1


def _find_outside_strings(text: str, chars: str, start: int) -> int | None:
    """Index of the first of ``chars`` at or after ``start`` outside string literals."""
    i = start
    while i < len(text):
        if text[i] in "\"'":
            i = _past_string(text, i)
        elif text[i] in chars:
            return i
        else:
            i += 1
    return None


def _closing_bracket(text: str, start: int) -> int | None:
    """Index of the bracket that closes the ``(`` or ``{`` at ``start``."""
    opening = text[start]
    closing = ")" if opening == "(" else "}"
    depth = 0
    pos: int | None = start
    while pos is not None:
        if text[pos] == opening:
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                return pos
        pos = _find_outside_strings(text, opening + closing, pos + 1)
    return None


def _paren_depth(text: str, end: int) -> int:
    """How many ``(`` are open just before ``end`` (string literals skipped)."""
    depth = 0
    pos = _find_outside_strings(text, "()", 0)
    while pos is not None and pos < end:
        depth += 1 if text[pos] == "(" else -1
        pos = _find_outside_strings(text, "()", pos + 1)
    return depth


def _neutralise_string_filters(body: str) -> tuple[str, dict[str, list[str]]]:
    """Replace every FILTER that tests a string literal by ``FILTER(true)``.

    Returns the new text and, per variable those filters tested, the strings it
    was tested against.
    """
    constrained: dict[str, list[str]] = {}
    parts: list[str] = []
    pos = 0
    for match in _FILTER_OPEN_RE.finditer(body):
        if match.start() < pos:
            continue  # nested in a filter already replaced
        close = _closing_bracket(body, match.end() - 1)
        if close is None:
            break
        clause = body[match.start() : close + 1]
        strings = extract_literal_mentions(clause)
        if not strings:
            continue
        for var in dict.fromkeys(_VARIABLE_RE.findall(_STRING_RE.sub('""', clause))):
            known = constrained.setdefault(var, [])
            known.extend(s for s in strings if s not in known)
        parts += [body[pos : match.start()], "FILTER(true)"]
        pos = close + 1
    parts.append(body[pos:])
    return "".join(parts), constrained


def _variabilise_object_literals(body: str, constrained: dict[str, list[str]]) -> str:
    """Replace every string literal in a triple's object position by a fresh variable."""
    inline_data = [m.span() for m in _VALUES_BLOCK_RE.finditer(body)]
    parts: list[str] = []
    pos = 0
    fresh = 0
    for match in _LITERAL_TERM_RE.finditer(body):
        start, end = match.span()
        if (
            any(a <= start < b for a, b in inline_data)
            or _paren_depth(body, start) != 0
            or not _AFTER_OBJECT_RE.match(body, end)
        ):
            continue
        fresh += 1
        var = f"{PROBE_VARIABLE}{fresh}"
        constrained[var] = [match.group(1)[1:-1].strip()]
        parts += [body[pos:start], f"?{var}"]
        pos = end
    parts.append(body[pos:])
    return "".join(parts)


def existing_values_probe(query: str, limit: int) -> tuple[str, dict[str, list[str]]] | None:
    """Turn a query that found nothing into one that lists what it could have found.

    The names a user writes (an abbreviation, a translation, another spelling)
    often differ from the labels in the graph, so a query that matches the
    user's wording finds nothing. The probe keeps the query's graph pattern but
    drops its string constraints: each FILTER that tests a string literal
    becomes ``FILTER(true)``, each string literal in a triple's object position
    a fresh variable. It selects the distinct values of the variables those
    constraints were on, which lets the model map the wording onto real values.

    Returns the probe and, per probed variable, the strings that constrained it;
    ``None`` when the query is no ``SELECT ... { }`` or constrains no string.
    """
    select = _SELECT_RE.search(query)
    if select is None:
        return None
    open_brace = _find_outside_strings(query, "{", select.end())
    close_brace = None if open_brace is None else _closing_bracket(query, open_brace)
    if open_brace is None or close_brace is None:
        return None
    body, constrained = _neutralise_string_filters(query[open_brace : close_brace + 1])
    body = _variabilise_object_literals(body, constrained)
    if not constrained:
        return None
    projection = " ".join(f"?{var}" for var in constrained)
    # GROUP BY, ORDER BY and LIMIT belonged to the old projection and go with it.
    probe = f"{query[: select.start()]}SELECT DISTINCT {projection} WHERE {body} LIMIT {int(limit)}"
    return probe, constrained
