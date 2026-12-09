from dataclasses import replace

import pandas as pd

from oekg.cache import CacheEntry
from oekg.config import get_config
from oekg.disambiguation import Clarification, Option
from oekg.oep import _EMPTY_RESULT, ExecutionResult
from oekg.pipeline import GENERATION_ERROR_MESSAGE, RagPipeline
from oekg.resources import Resources


def _resources(documents_dict=None, ids=None, relation_ids=frozenset()):
    return Resources(
        faiss_index=None,
        documents_dict=documents_dict or {},
        ids=ids or [],
        sparql_system_prompt="",
        summary_system_prompt="",
        relation_ids=relation_ids,
    )


class FakeCache:
    def __init__(self, entry=None):
        self._entry = entry
        self.hits = []
        self.looked_up = []

    def get(self, question):
        self.looked_up.append(question)
        return self._entry

    def record_hit(self, question):
        self.hits.append(question)


class FakeRetriever:
    def __init__(self, documents=None):
        self.documents = documents or []

    def top_k(self, query, k=None):
        return list(self.documents)


class FakeLLM:
    def __init__(self, sparql="SELECT ?s WHERE { ?s ?p ?o }", raise_gen=False, outputs=None):
        self.sparql = sparql
        self.raise_gen = raise_gen
        self.outputs = list(outputs) if outputs else None
        self.generate_calls = 0
        self.last_prompt = None
        self.last_grounding = None
        # What find_ambiguity() returns; the real client returns None for a clear question.
        self.ambiguity = None
        self.ambiguity_calls = []

    def generate_sparql(self, query, documents, grounding=None):
        self.generate_calls += 1
        self.last_prompt = query
        self.last_grounding = grounding
        if self.raise_gen:
            raise RuntimeError("model unavailable")
        if self.outputs:
            return self.outputs.pop(0)
        return self.sparql

    def summarise(self, sparql_results, nl_query):
        self.summarised = (sparql_results, nl_query)
        return "A short summary."

    def explain_sparql(self, query, term_labels=None, question=""):
        self.explained = (query, term_labels)
        self.explained_question = question
        return "explanation"

    def find_ambiguity(self, dialogue, candidates):
        self.ambiguity_calls.append((dialogue, list(candidates)))
        return self.ambiguity


class FakeOEP:
    def __init__(self, df, repaired=False, near_miss=None, grounding_bindings=None, existing=None):
        self.df = df
        self.received = None
        self.repaired = repaired
        self.near_miss = [] if near_miss is None else list(near_miss)
        self.near_miss_calls = 0
        self.existing = existing or {}
        self.grounding_bindings = grounding_bindings or dict(_EMPTY_RESULT)
        self.grounding_called = False

    def execute(self, sparql_query, on_empty=None, on_error=None):
        self.received = sparql_query
        return ExecutionResult(
            results_df=self.df,
            full_query="PREFIX rdf: <...>\n" + sparql_query,
            sparql_used=sparql_query,
            repaired=self.repaired,
        )

    def run_sparql(self, query, strict=False):
        self.grounding_called = True
        return self.grounding_bindings

    def build_full_query(self, query):
        return "PREFIX ...\n" + query

    def find_near_miss_labels(self, mentions, limit):
        self.near_miss_calls += 1
        return list(self.near_miss)

    def find_existing_values(self, query, limit):
        return dict(self.existing)


def _build(cache, llm, oep, config=None, resources=None, retriever=None):
    return RagPipeline(
        resources or _resources(),
        cache,
        config or get_config(),
        embedding_client=object(),
        chat_client=object(),
        retriever=retriever or FakeRetriever(),
        llm=llm,
        oep=oep,
    )


# -- core flow ---------------------------------------------------------------


def test_normal_query_returns_structured_table():
    df = pd.DataFrame([{"s": "x"}, {"s": "y"}])
    oep = FakeOEP(df)
    result = _build(FakeCache(), FakeLLM(), oep).answer("list things")
    assert not result.is_bot_message
    assert not result.error
    assert result.results_df is not None
    assert result.row_count == 2
    assert result.answer == "A short summary."


def test_empty_results_message():
    result = _build(FakeCache(), FakeLLM(), FakeOEP(pd.DataFrame())).answer("q")
    assert result.results_df is None
    assert "No results" in result.answer


def test_bot_information_short_circuits():
    llm = FakeLLM(sparql="<bot-information>Hi, I answer OEKG questions.")
    result = _build(FakeCache(), llm, FakeOEP(pd.DataFrame())).answer("hello")
    assert result.is_bot_message
    assert result.answer == "Hi, I answer OEKG questions."
    assert result.sparql is None


def test_generation_error_is_surfaced_not_executed():
    oep = FakeOEP(pd.DataFrame())
    result = _build(FakeCache(), FakeLLM(raise_gen=True), oep).answer("q")
    assert result.error
    assert result.answer == GENERATION_ERROR_MESSAGE
    assert oep.received is None


def test_cache_hit_skips_generation():
    entry = CacheEntry(question="q", sparql="SELECT 1", created_at="", last_used="", hit_count=0)
    llm = FakeLLM()
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    result = _build(FakeCache(entry), llm, oep).answer("q")
    assert result.cache_hit
    assert llm.generate_calls == 0
    assert oep.received == "SELECT 1"


def test_forced_sparql_executes_given_query_without_generation():
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    llm = FakeLLM()
    result = _build(FakeCache(), llm, oep).answer("q", forced_sparql="SELECT FORCED")
    assert result.cache_hit
    assert llm.generate_calls == 0
    assert oep.received == "SELECT FORCED"


def test_corrected_flag_set_when_query_was_repaired():
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]), repaired=True)
    result = _build(FakeCache(), FakeLLM(), oep).answer("q")
    assert result.corrected


# -- entity grounding (#1) ---------------------------------------------------


def test_grounding_fragment_reaches_generation():
    bindings = {
        "results": {
            "bindings": [
                {
                    "needle": {"value": "messageix"},
                    "label": {"value": "MESSAGEix v1.2"},
                    "s": {"value": "http://x"},
                }
            ]
        }
    }
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]), grounding_bindings=bindings)
    llm = FakeLLM()
    _build(FakeCache(), llm, oep).answer("bundles for MESSAGEix")
    assert oep.grounding_called
    assert llm.last_grounding and "MESSAGEix v1.2" in llm.last_grounding


def test_grounding_skipped_when_disabled():
    cfg = replace(get_config(), entity_grounding_enabled=False)
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    _build(FakeCache(), FakeLLM(), oep, config=cfg).answer("bundles for MESSAGEix")
    assert oep.grounding_called is False


# -- schema (domain/range) validation (#4) -----------------------------------

_SCHEMA_DOCS = {
    "oeo:PRED": {
        "uri": "oeo:PRED",
        "label": "has thing",
        "domain": [{"uri": "oeo:D", "label": "dom"}],
        "range": [{"uri": "oeo:INRANGE", "label": "in range"}],
    },
    "oeo:OUTOFRANGE": {"class": "oeo:OUTOFRANGE", "label": "out of range"},
    "oeo:INRANGE": {"class": "oeo:INRANGE", "label": "in range"},
}


def _schema_resources():
    return _resources(
        documents_dict=_SCHEMA_DOCS,
        ids=list(_SCHEMA_DOCS),
        relation_ids=frozenset({"oeo:PRED"}),
    )


def test_schema_validation_repairs_out_of_range_object():
    cfg = replace(get_config(), entity_grounding_enabled=False)
    llm = FakeLLM(
        outputs=[
            "SELECT ?s WHERE { ?s oeo:PRED oeo:OUTOFRANGE . }",
            "SELECT ?s WHERE { ?s oeo:PRED oeo:INRANGE . }",
        ]
    )
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    result = _build(FakeCache(), llm, oep, config=cfg, resources=_schema_resources()).answer("q")
    assert llm.generate_calls == 2
    assert result.corrected
    assert "oeo:INRANGE" in oep.received


def test_schema_validation_ignores_in_range_object():
    cfg = replace(get_config(), entity_grounding_enabled=False)
    llm = FakeLLM(sparql="SELECT ?s WHERE { ?s oeo:PRED oeo:INRANGE . }")
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    result = _build(FakeCache(), llm, oep, config=cfg, resources=_schema_resources()).answer("q")
    assert llm.generate_calls == 1
    assert not result.corrected


def test_schema_validation_skipped_when_disabled():
    cfg = replace(get_config(), entity_grounding_enabled=False, schema_validation_enabled=False)
    llm = FakeLLM(sparql="SELECT ?s WHERE { ?s oeo:PRED oeo:OUTOFRANGE . }")
    oep = FakeOEP(pd.DataFrame([{"s": "x"}]))
    _build(FakeCache(), llm, oep, config=cfg, resources=_schema_resources()).answer("q")
    assert llm.generate_calls == 1


# -- near-miss empty-result repair (#5) --------------------------------------


def test_on_empty_uses_near_miss_labels():
    llm = FakeLLM()
    oep = FakeOEP(pd.DataFrame(), near_miss=["Germany 2030"])
    pipeline = _build(FakeCache(), llm, oep)
    pipeline._on_empty("DIALOGUE\n", [], "")('SELECT ?s WHERE { ?s rdfs:label "Deutschlnd" }')
    assert oep.near_miss_calls == 1
    assert "Germany 2030" in llm.last_prompt


def test_on_empty_falls_back_without_labels():
    llm = FakeLLM()
    oep = FakeOEP(pd.DataFrame(), near_miss=[])
    pipeline = _build(FakeCache(), llm, oep)
    pipeline._on_empty("DIALOGUE\n", [], "")('SELECT ?s WHERE { ?s rdfs:label "X" }')
    assert "returned no results" in llm.last_prompt


def test_on_empty_lists_the_values_the_query_finds_without_its_strings():
    # An abbreviation shares no spelling with the label it stands for, so only the
    # real values let the model map "bmwk" onto the ministry's name.
    llm = FakeLLM()
    funders = (["bmwk"], ["Umweltbundesamt", "Bundesministerium für Wirtschaft und Klimaschutz"])
    oep = FakeOEP(pd.DataFrame(), near_miss=[], existing={"funderLabel": funders})
    pipeline = _build(FakeCache(), llm, oep)
    query = 'SELECT ?s WHERE { ?s oeo:OEO_00000509 ?f . ?f rdfs:label ?fl . FILTER(CONTAINS(?fl, "bmwk")) }'
    pipeline._on_empty("DIALOGUE\n", [], "")(query)
    assert '?funderLabel (required "bmwk"):' in llm.last_prompt
    assert '"Bundesministerium für Wirtschaft und Klimaschutz"' in llm.last_prompt
    assert "abbreviation" in llm.last_prompt


def test_on_empty_respects_disabled_flag():
    cfg = replace(get_config(), near_miss_enabled=False)
    llm = FakeLLM()
    oep = FakeOEP(pd.DataFrame(), near_miss=["L"])
    pipeline = _build(FakeCache(), llm, oep, config=cfg)
    pipeline._on_empty("DIALOGUE\n", [], "")('SELECT ?s WHERE { ?s rdfs:label "X" }')
    assert oep.near_miss_calls == 0
    assert "returned no results" in llm.last_prompt


# -- OEP data integration (#1/#3) + ontology term links (#9) ------------------


def test_dataset_references_extracts_distinct_tables():
    df = pd.DataFrame(
        [{"x": "https://openenergyplatform.org/database/tables/foo", "y": "a label"}]
    )
    refs = _build(FakeCache(), FakeLLM(), FakeOEP(df)).dataset_references(df)
    assert refs == [("https://openenergyplatform.org/database/tables/foo", "foo")]


def test_ontology_links_from_results():
    docs = {"oeo:OEO_00000064": {"label": "author"}}
    df = pd.DataFrame([{"t": "https://openenergyplatform.org/ontology/oeo/OEO_00000064"}])
    pipeline = _build(FakeCache(), FakeLLM(), FakeOEP(df), resources=_resources(documents_dict=docs))
    links = pipeline.ontology_links(df)
    assert links[0]["label"] == "author"
    assert links[0]["url"].endswith("/OEO_00000064/")


# -- client construction ----------------------------------------------------


def test_missing_llm_api_key_never_falls_back_to_the_openai_key(monkeypatch):
    import pytest

    # The SDK would pick this up for api_key=None and send it to the gateway.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    cfg = replace(get_config(), llm_api_key=None)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        RagPipeline(_resources(), FakeCache(), cfg, embedding_client=object())


def test_chat_client_targets_the_configured_endpoint_with_a_retry_cap():
    cfg = replace(
        get_config(),
        llm_api_key="gateway-test-key",
        llm_base_url="https://llm.example.org/v1",
        llm_timeout=42.0,
        llm_max_retries=1,
    )
    pipeline = RagPipeline(
        _resources(), FakeCache(), cfg,
        embedding_client=object(), retriever=FakeRetriever(), llm=FakeLLM(), oep=FakeOEP(pd.DataFrame()),
    )
    client = pipeline._chat_client
    assert client.api_key == "gateway-test-key"
    assert str(client.base_url).rstrip("/") == "https://llm.example.org/v1"
    assert client.max_retries == 1
    assert client.timeout == 42.0


def test_explain_sparql_passes_labels_of_the_terms_used_in_the_query():
    docs = {
        "oeo:OEO_00020227": {"class": "oeo:OEO_00020227", "label": "scenario bundle"},
        "oeo:OEO_99999999": {"class": "oeo:OEO_99999999", "label": "unused class"},
    }
    llm = FakeLLM()
    pipeline = _build(FakeCache(), llm, FakeOEP(pd.DataFrame()), resources=_resources(docs, list(docs)))
    assert pipeline.explain_sparql("SELECT (COUNT(?s) AS ?n) { ?s a oeo:OEO_00020227 . }") == "explanation"
    assert llm.explained[1] == {"oeo:OEO_00020227": "scenario bundle"}


def test_explain_sparql_hands_the_question_to_the_model():
    llm = FakeLLM()
    pipeline = _build(FakeCache(), llm, FakeOEP(pd.DataFrame()))
    pipeline.explain_sparql("SELECT 1", question="Wie viele Bundles gibt es?")
    assert llm.explained_question == "Wie viele Bundles gibt es?"


def test_summary_input_states_the_row_count():
    # The summary runs with the model's reasoning off, so it must not have to count.
    df = pd.DataFrame([{"a": i} for i in range(3)])
    llm = FakeLLM()
    _build(FakeCache(), llm, FakeOEP(df)).answer("q")
    assert llm.summarised[0].startswith("Query Results (3 rows):")


def test_embedding_client_targets_the_configured_endpoint():
    cfg = replace(
        get_config(),
        embedding_api_key="gateway-test-key",
        embedding_base_url="https://embed.example.org/v1",
        llm_timeout=42.0,
        llm_max_retries=1,
    )
    pipeline = RagPipeline(
        _resources(), FakeCache(), cfg,
        chat_client=object(), retriever=FakeRetriever(), llm=FakeLLM(), oep=FakeOEP(pd.DataFrame()),
    )
    client = pipeline._embedding_client
    assert client.api_key == "gateway-test-key"
    assert str(client.base_url).rstrip("/") == "https://embed.example.org/v1"
    assert client.max_retries == 1
    assert client.timeout == 42.0


def test_missing_embedding_key_never_falls_back_to_the_openai_key(monkeypatch):
    import pytest

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    cfg = replace(get_config(), embedding_api_key=None)
    with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
        RagPipeline(_resources(), FakeCache(), cfg, chat_client=object())


# -- disambiguation ------------------------------------------------------------

BUNDLE = Option("oeo:OEO_00000368", "scenario bundle", "A collection of scenarios.")
FACTSHEET = Option("oeo:OEO_00000365", "scenario factsheet", "Describes a single scenario.")
CLASS_DOCS = [
    {"class": BUNDLE.uri, "label": BUNDLE.label, "description": BUNDLE.definition},
    {"class": FACTSHEET.uri, "label": FACTSHEET.label, "description": FACTSHEET.definition},
    {"uri": "oeo:has_part", "label": "has part", "description": "a relation"},
]


def _ambiguity_pipeline(llm=None, cache=None, config=None):
    llm = llm or FakeLLM()
    llm.ambiguity = Clarification((BUNDLE, FACTSHEET), ask="Welchen meinen Sie?")
    pipeline = _build(
        cache or FakeCache(), llm, FakeOEP(pd.DataFrame({"n": [1]})),
        config=config, retriever=FakeRetriever(CLASS_DOCS),
    )
    return pipeline, llm


def test_an_ambiguous_question_returns_the_options_instead_of_an_answer():
    pipeline, llm = _ambiguity_pipeline()
    result = pipeline.answer("How many scenarios are there?")
    assert result.clarification.options == (BUNDLE, FACTSHEET)
    assert result.clarification.ask == "Welchen meinen Sie?"  # passed through untouched
    assert llm.generate_calls == 0  # nothing was generated or run yet
    assert result.sparql is None and result.answer == ""


def test_only_class_definitions_are_offered_not_relations():
    pipeline, llm = _ambiguity_pipeline()
    pipeline.answer("How many scenarios are there?")
    (_dialogue, candidates), = llm.ambiguity_calls
    assert [c.uri for c in candidates] == [BUNDLE.uri, FACTSHEET.uri]


def test_the_chosen_term_travels_into_generation_and_the_question():
    pipeline, llm = _ambiguity_pipeline()
    result = pipeline.answer("How many scenarios are there?", clarification=BUNDLE)
    assert result.clarification is None
    assert llm.ambiguity_calls == []  # already settled, so not asked again
    assert llm.generate_calls == 1
    assert "How many scenarios are there? (scenario bundle)" in llm.last_prompt
    assert BUNDLE.uri in llm.last_grounding and BUNDLE.definition in llm.last_grounding


def test_the_choice_is_part_of_the_cache_key():
    cache = FakeCache()
    pipeline, _ = _ambiguity_pipeline(cache=cache)
    pipeline.answer("How many scenarios are there?", clarification=FACTSHEET)
    pipeline.answer("How many scenarios are there?", clarification=BUNDLE)
    # FakeCache.get records nothing; the stored/looked-up key is the clarified text
    assert clarified_keys(cache) == [
        "How many scenarios are there? (scenario factsheet)",
        "How many scenarios are there? (scenario bundle)",
    ]


def clarified_keys(cache):
    return cache.looked_up


def test_skipping_the_question_lets_the_model_decide():
    pipeline, llm = _ambiguity_pipeline()
    result = pipeline.answer("How many scenarios are there?", skip_clarification=True)
    assert result.clarification is None
    assert llm.ambiguity_calls == [] and llm.generate_calls == 1


def test_a_saved_answer_is_never_second_guessed():
    entry = CacheEntry("q", "SELECT ?s WHERE { ?s ?p ?o }", "", "", 0)
    pipeline, llm = _ambiguity_pipeline(cache=FakeCache(entry))
    result = pipeline.answer("q")
    assert result.cache_hit and result.clarification is None
    assert llm.ambiguity_calls == []


def test_a_clear_question_is_just_answered():
    pipeline, llm = _ambiguity_pipeline()
    llm.ambiguity = None
    result = pipeline.answer("Which scenario bundle uses MESSAGEix?")
    assert result.clarification is None and llm.generate_calls == 1


def test_disambiguation_can_be_switched_off():
    cfg = replace(get_config(), disambiguation_enabled=False)
    pipeline, llm = _ambiguity_pipeline(config=cfg)
    result = pipeline.answer("How many scenarios are there?")
    assert result.clarification is None
    assert llm.ambiguity_calls == []


def test_a_question_that_names_its_term_is_answered_without_asking():
    pipeline, llm = _ambiguity_pipeline()
    result = pipeline.answer("How many scenario bundles are there?")
    assert result.clarification is None
    assert llm.ambiguity_calls == []  # not even the model was consulted
    assert llm.generate_calls == 1


def test_every_class_is_weighed_best_matches_first():
    org = {"class": "oeo:ORG", "label": "organisation", "description": "o"}
    pipeline, llm = _ambiguity_pipeline()
    pipeline._resources = _resources({d["class"]: d for d in [*CLASS_DOCS[:2], org]})
    pipeline.answer("Which institutions are involved?")
    (_dialogue, candidates), = llm.ambiguity_calls
    # Retrieval ranked bundle and factsheet; organisation is still shown, after them.
    assert [c.uri for c in candidates] == [BUNDLE.uri, FACTSHEET.uri, "oeo:ORG"]


def test_choosing_all_options_asks_for_each_of_them():
    cache = FakeCache()
    pipeline, llm = _ambiguity_pipeline(cache=cache)
    result = pipeline.answer("How many scenarios are there?", clarification=(BUNDLE, FACTSHEET))
    assert result.clarification is None and llm.ambiguity_calls == []
    assert cache.looked_up == ["How many scenarios are there? (scenario bundle, scenario factsheet)"]
    assert BUNDLE.uri in llm.last_grounding and FACTSHEET.uri in llm.last_grounding


def test_an_everyday_name_is_resolved_without_asking():
    # The real classes.json says "scenario" is what users call a scenario factsheet.
    docs = [
        {"class": BUNDLE.uri, "label": BUNDLE.label, "description": "b", "aliases": ["bundles", "studies"]},
        {"class": FACTSHEET.uri, "label": FACTSHEET.label, "description": "f", "aliases": ["scenarios"]},
    ]
    llm = FakeLLM()
    llm.ambiguity = Clarification((BUNDLE, FACTSHEET))
    pipeline = _build(
        FakeCache(), llm, FakeOEP(pd.DataFrame({"n": [1]})),
        resources=_resources({d["class"]: d for d in docs}), retriever=FakeRetriever(docs),
    )
    result = pipeline.answer("How many scenarios are there?")
    assert result.clarification is None and llm.ambiguity_calls == []
    assert llm.generate_calls == 1  # the model resolves the name from the also_called list
