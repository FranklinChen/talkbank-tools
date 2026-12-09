"""Verify that hand-written Python Pydantic models conform to generated Rust schemas.

This test catches Rust/Python IPC type drift at CI time. When a Rust type
changes shape, the generated schemas update (via ``scripts/generate_ipc_types.sh``)
and this test fails until the hand-written Python model is updated to match.

This is not a bridge to generated Python models; that plan was retired on
2026-08-14 because generation would have cost the domain types and validators
the hand-written models carry. See ``ipc-schema/`` for the JSON Schema files
and the "Rust to Python IPC Type Sync" developer page for why one
representation per language, held to one schema, beats a generated mirror.

Cross-language contract note: this is the Python half of the schema conformance
gate. The Rust half lives in ``crates/batchalign/tests/worker_protocol_v2_compat.rs``.
Both sides must pass independently, a change to the wire format must update both.
The ``Cmd2Task`` constant map (formerly tested in ``test_runtime.py``) is also
covered by the IPC schema drift check in CI (``scripts/check_ipc_type_drift.sh``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

# Find project root by looking for Cargo.toml
_here = Path(__file__).resolve().parent
ROOT = _here
while ROOT != ROOT.parent:
    if (ROOT / "Cargo.toml").exists() and (ROOT / "ipc-schema").exists():
        break
    ROOT = ROOT.parent
SCHEMA_DIR = ROOT / "ipc-schema"


def _load_schema(layer: str, type_name: str) -> dict:
    """Load a JSON Schema file for an IPC type."""
    path = SCHEMA_DIR / layer / f"{type_name}.json"
    if not path.exists():
        # Not a skip. A missing schema means the Rust type was renamed or
        # dropped without this test being updated, which is exactly the drift
        # the test exists to catch; skipping would report it as a pass.
        pytest.fail(
            f"Schema not found: {path}. Run 'bash scripts/generate_ipc_types.sh', "
            "or update this test if the Rust type was renamed."
        )
    return json.loads(path.read_text())


def _assert_fields_match(
    schema: dict, model_cls: type, *, known_extra_python: frozenset[str] = frozenset()
) -> None:
    """Assert that the schema's required/optional fields match the Pydantic model."""
    props = schema.get("properties", {})
    required = set(schema.get("required", []))

    model_fields = set(model_cls.model_fields.keys())
    schema_fields = set(props.keys())

    # Every schema field must exist in the Python model
    missing_from_python = schema_fields - model_fields
    assert not missing_from_python, (
        f"{model_cls.__name__} is missing fields defined in Rust schema: {missing_from_python}"
    )

    # Required-ness must agree on the fields both sides define. Without this the
    # helper compared only field NAMES, so a field the Rust schema demands and
    # the Python model defaults could round-trip a missing value silently.
    python_required = {
        name for name in schema_fields if model_cls.model_fields[name].is_required()
    }
    assert python_required == required, (
        f"{model_cls.__name__} required-field mismatch vs the Rust schema: "
        f"required only in Python={sorted(python_required - required)}, "
        f"required only in Rust={sorted(required - python_required)}"
    )

    # Extras must be NAMED, not merely permitted. A boolean here allows any
    # field at all, which is how a dead `lang` on UtsegBatchItem survived
    # unnoticed: the flag that admitted the legitimate extra admitted it too.
    unexpected_in_python = model_fields - schema_fields - known_extra_python
    assert not unexpected_in_python, (
        f"{model_cls.__name__} has fields not in the Rust schema and not "
        f"declared as known extras: {unexpected_in_python}"
    )
    stale_allowances = known_extra_python & schema_fields
    assert not stale_allowances, (
        f"{model_cls.__name__} declares {sorted(stale_allowances)} as Python-only, "
        "but the Rust schema now has them: drop the allowance"
    )


def _schema_variants(schema: dict) -> list[dict]:
    """The variant schemas of a generated tagged enum, with ``$ref`` resolved.

    A newtype variant of an internally tagged enum (``Relation(UdRelationRepairV2)``)
    is written as the tag property beside a ``$ref`` to the record, so the
    reference is merged into the variant rather than replacing it: the tag
    stays, and the record's fields and required-ness join it.
    """
    variants = schema.get("oneOf") or schema.get("anyOf")
    assert variants, f"{schema.get('title')} is not a tagged union in the Rust schema"
    defs = schema.get("$defs", {})
    resolved: list[dict] = []
    for variant in variants:
        if "$ref" in variant:
            referenced = defs[variant["$ref"].rsplit("/", 1)[-1]]
            variant = {
                **referenced,
                **{key: value for key, value in variant.items() if key != "$ref"},
                "properties": {
                    **referenced.get("properties", {}),
                    **variant.get("properties", {}),
                },
                "required": [
                    *referenced.get("required", []),
                    *variant.get("required", []),
                ],
            }
        resolved.append(variant)
    return resolved


def _schema_enum_values(schema: dict) -> set[str]:
    """The string values a generated enum admits, in any schemars spelling.

    A single value is a bare ``const`` (how an internally tagged variant's
    ``kind`` is written); several are an ``enum`` or a union of ``const``s.
    """
    if "const" in schema:
        return {schema["const"]}
    if "enum" in schema:
        return set(schema["enum"])
    return {
        value
        for variant in _schema_variants(schema)
        for value in ([variant["const"]] if "const" in variant else variant["enum"])
    }


def _assert_tagged_union_matches(
    schema: dict, python_union: object, *, tag: str = "kind"
) -> None:
    """Assert a Rust internally tagged enum and a pydantic discriminated union agree.

    Both directions: the same set of ``tag`` values, and for each tag the same
    fields and required-ness. The Python variants are read off the union
    alias itself (``Annotated[A | B | C, Field(discriminator=tag)]``), so
    there is no second hand-kept list of variants here to drift. The tag is
    compared as the tag, not as a field: Rust requires it on every variant,
    while each pydantic variant defaults it to its own literal. The tag is
    ``kind`` unless the Rust enum names another (``UdRepairV2`` is tagged
    ``field``, because each of its variants carries a ``kind`` of its own).
    """
    (union, *_metadata) = get_args(python_union)
    python_by_tag = {
        variant.model_fields[tag].default: variant for variant in get_args(union)
    }
    schema_by_tag = {
        _schema_enum_values(variant["properties"][tag]).pop(): variant
        for variant in _schema_variants(schema)
    }
    assert python_by_tag.keys() == schema_by_tag.keys(), (
        f"tag mismatch vs the Rust schema: only in Python="
        f"{sorted(python_by_tag.keys() - schema_by_tag.keys())}, only in Rust="
        f"{sorted(schema_by_tag.keys() - python_by_tag.keys())}"
    )
    for value, variant_schema in schema_by_tag.items():
        without_tag = {
            "properties": {
                name: field
                for name, field in variant_schema.get("properties", {}).items()
                if name != tag
            },
            "required": [
                name for name in variant_schema.get("required", []) if name != tag
            ],
        }
        _assert_fields_match(
            without_tag, python_by_tag[value], known_extra_python=frozenset({tag})
        )


class TestBatchItemConformance:
    """Verify batch item types match Rust schemas."""

    def test_morphosyntax_batch_item(self) -> None:
        from batchalign.inference.morphosyntax import MorphosyntaxBatchItem

        schema = _load_schema("batch_items", "MorphosyntaxBatchItem")
        _assert_fields_match(schema, MorphosyntaxBatchItem)

    def test_utseg_batch_item(self) -> None:
        from batchalign.inference.utseg import UtsegBatchItem

        schema = _load_schema("batch_items", "UtsegBatchItem")
        _assert_fields_match(schema, UtsegBatchItem)

    def test_translate_batch_item(self) -> None:
        from batchalign.inference.translate import TranslateBatchItem

        schema = _load_schema("batch_items", "TranslateBatchItem")
        _assert_fields_match(schema, TranslateBatchItem)

    def test_coref_batch_item(self) -> None:
        from batchalign.inference.coref import CorefBatchItem

        schema = _load_schema("batch_items", "CorefBatchItem")
        _assert_fields_match(schema, CorefBatchItem)

    def test_chain_ref(self) -> None:
        from batchalign.inference.coref import ChainRef

        schema = _load_schema("batch_items", "ChainRef")
        _assert_fields_match(schema, ChainRef)


class TestWorkerV2Conformance:
    """Verify selected V2 protocol types match Rust schemas."""

    def test_whisper_window_ownership(self) -> None:
        """Guards: Window and onset wire fields and requiredness agree across languages.
        Kind: wire
        Not a type: Independent Rust and Python declarations can disagree on the serialized fields.
        State: Reads committed Rust schema and the live Pydantic declarations.
        Concurrency: All schema inputs are immutable.
        """
        from batchalign.worker._types_v2 import (
            WhisperWindowsV2,
            WhisperWindowV2,
            WhisperWordOnsetV2,
        )

        for model in (WhisperWindowV2, WhisperWindowsV2, WhisperWordOnsetV2):
            _assert_fields_match(_load_schema("worker_v2", model.__name__), model)

    def test_execute_request(self) -> None:
        from batchalign.worker._types_v2 import ExecuteRequestV2

        schema = _load_schema("worker_v2", "ExecuteRequestV2")
        _assert_fields_match(schema, ExecuteRequestV2)

    def test_execute_response(self) -> None:
        from batchalign.worker._types_v2 import ExecuteResponseV2

        schema = _load_schema("worker_v2", "ExecuteResponseV2")
        _assert_fields_match(schema, ExecuteResponseV2)

    def test_morphosyntax_item_result(self) -> None:
        from batchalign.worker._types_v2 import MorphosyntaxItemResultV2

        schema = _load_schema("worker_v2", "MorphosyntaxItemResultV2")
        _assert_tagged_union_matches(schema, MorphosyntaxItemResultV2)

    def test_translation_item_result(self) -> None:
        from batchalign.worker._types_v2 import TranslationItemResultV2

        schema = _load_schema("worker_v2", "TranslationItemResultV2")
        _assert_tagged_union_matches(schema, TranslationItemResultV2)

    def test_coref_item_result(self) -> None:
        from batchalign.worker._types_v2 import CorefItemResultV2

        schema = _load_schema("worker_v2", "CorefItemResultV2")
        _assert_tagged_union_matches(schema, CorefItemResultV2)

    def test_morphosyntax_model_identity(self) -> None:
        from batchalign.worker._types_v2 import (
            MorphosyntaxModelIdentityV2,
            MorphosyntaxPipelineV2,
        )

        schema = _load_schema("worker_v2", "MorphosyntaxModelIdentityV2")
        _assert_fields_match(schema, MorphosyntaxModelIdentityV2)
        # The variant vocabulary is a closed set on both sides; a variant
        # added to one language only would be refused by the other at runtime.
        pipeline = schema.get("$defs", {}).get("MorphosyntaxPipelineV2")
        assert pipeline is not None, "schema lost the MorphosyntaxPipelineV2 definition"
        assert _schema_enum_values(pipeline) == {
            variant.value for variant in MorphosyntaxPipelineV2
        }

    def test_qwen_recognition_policy(self) -> None:
        """The policy a Qwen worker receives at spawn reads the same on both sides.

        Rust decides it once per language; a field, punctuation fate or window
        kind known to one side only would be refused by the other at load.
        """
        from batchalign.worker._types_v2 import (
            DecodeWindowV2,
            QwenRecognitionV2,
            RecognitionPunctuationV2,
        )

        _assert_fields_match(
            _load_schema("worker_v2", "QwenRecognitionV2"), QwenRecognitionV2
        )
        punctuation = _load_schema("worker_v2", "RecognitionPunctuationV2")
        assert _schema_enum_values(punctuation) == {
            variant.value for variant in RecognitionPunctuationV2
        }
        _assert_tagged_union_matches(
            _load_schema("worker_v2", "DecodeWindowV2"), DecodeWindowV2
        )

    def test_whisper_decode_language(self) -> None:
        """The decode language a stock Whisper worker receives at spawn reads
        the same on both sides, and its tokens are exactly Whisper's.

        The Rust table is generated from transformers' Whisper ``LANGUAGES``
        (``scripts/generate_whisper_language_table.py``); a transformers
        upgrade that changes the tokens fails here until it is regenerated.
        """
        from transformers.models.whisper.tokenization_whisper import LANGUAGES

        from batchalign.worker._types_v2 import WhisperDecodeLanguageV2

        schema = _load_schema("worker_v2", "WhisperDecodeLanguageV2")
        _assert_tagged_union_matches(schema, WhisperDecodeLanguageV2)
        tokens = _schema_enum_values(schema["$defs"]["WhisperLanguageToken"])
        assert tokens == set(LANGUAGES)

    def test_ud_repair(self) -> None:
        """The one repair list an analyzed item carries reads the same on both sides.

        Closed in two steps on each side: the ``field`` tag (which field of
        the word was repaired) and, inside each field's record, its ``kind``
        (why). A kind added to one language only would be refused by the
        other at runtime, and a repair that could not be read is a repair the
        file's provenance would never count.
        """
        from batchalign.worker._types_v2 import (
            UdFeatureNameRepairKindV2,
            UdFeatureNameRepairV2,
            UdFeatureRepairKindV2,
            UdFeatureRepairV2,
            UdLemmaRepairKindV2,
            UdLemmaRepairV2,
            UdRelationRepairKindV2,
            UdRelationRepairV2,
            UdRepairV2,
        )

        _assert_tagged_union_matches(
            _load_schema("worker_v2", "UdRepairV2"), UdRepairV2, tag="field"
        )
        # Each field's record and its own reason vocabulary. The field tag is
        # a pydantic default here and a serde tag in Rust, so the record's
        # own schema (the enum variant's payload) does not list it.
        for record, kind_name, kind_enum in [
            (UdRelationRepairV2, "UdRelationRepairKindV2", UdRelationRepairKindV2),
            (UdFeatureRepairV2, "UdFeatureRepairKindV2", UdFeatureRepairKindV2),
            (
                UdFeatureNameRepairV2,
                "UdFeatureNameRepairKindV2",
                UdFeatureNameRepairKindV2,
            ),
            (UdLemmaRepairV2, "UdLemmaRepairKindV2", UdLemmaRepairKindV2),
        ]:
            schema = _load_schema("worker_v2", record.__name__)
            _assert_fields_match(
                schema, record, known_extra_python=frozenset({"field"})
            )
            kind = schema.get("$defs", {}).get(kind_name)
            assert kind is not None, f"schema lost the {kind_name} definition"
            assert _schema_enum_values(kind) == {variant.value for variant in kind_enum}
            assert _schema_enum_values(_load_schema("worker_v2", kind_name)) == {
                variant.value for variant in kind_enum
            }

    def test_utseg_request(self) -> None:
        """The segmenter a utseg request names reads the same on both sides.

        The Python ``UtsegSegmenterV2`` is a hand mirror of Rust's; a
        segmenter one side does not know would be refused by the other at
        dispatch, after the work that produced the request was done.
        """
        from batchalign.worker._types_v2 import UtsegRequestV2, UtsegSegmenterV2

        schema = _load_schema("worker_v2", "UtsegRequestV2")
        # `kind` is the tag the tagged payload enum adds at serialization.
        _assert_fields_match(
            schema, UtsegRequestV2, known_extra_python=frozenset({"kind"})
        )
        segmenter = schema.get("$defs", {}).get("UtsegSegmenterV2")
        assert segmenter is not None, "schema lost the UtsegSegmenterV2 definition"
        assert _schema_enum_values(segmenter) == {
            variant.value for variant in UtsegSegmenterV2
        }

    def test_ud_pieces_request_and_result(self) -> None:
        """Guards: the hand-written UD-pieces request and result models carry
        the Rust fields, and both sides spell the same dividing models.
        Kind: wire
        Not a type: the two languages each own their model of the wire; only
        the generated schema joins them.
        State: reads the generated schema files.
        Concurrency: none.
        """
        from batchalign.worker._types_v2 import (
            UdPiecesModelV2,
            UdPiecesRequestV2,
            UdPiecesResultPayloadV2,
            UdPieceV2,
        )

        request = _load_schema("worker_v2", "UdPiecesRequestV2")
        _assert_fields_match(
            request, UdPiecesRequestV2, known_extra_python=frozenset({"kind"})
        )
        model = request.get("$defs", {}).get("UdPiecesModelV2")
        assert model is not None, "schema lost the UdPiecesModelV2 definition"
        assert _schema_enum_values(model) == {v.value for v in UdPiecesModelV2}
        _assert_fields_match(
            _load_schema("worker_v2", "UdPiecesResultV2"),
            UdPiecesResultPayloadV2,
            known_extra_python=frozenset({"kind"}),
        )
        _assert_fields_match(_load_schema("worker_v2", "UdPieceV2"), UdPieceV2)

    def test_speaker_enums(self) -> None:
        """Guards: The Python mirrors of the speaker backend, the loaded diarization host's runtime and the pyannoteAI model name exactly the values the Rust schema does.
        Kind: wire
        Not a type: The Python enums are hand-written beside the Rust ones; their agreement crosses a language boundary no single type checker sees, so the generated schema is the referee.
        State: Reads the committed generated schema files under `ipc-schema/worker_v2`.
        Concurrency: none
        """
        from batchalign.worker._types_v2 import (
            PyannoteAiModelV2,
            SpeakerBackendV2,
            SpeakerRuntimeV2,
        )

        for mirror in (SpeakerBackendV2, SpeakerRuntimeV2, PyannoteAiModelV2):
            schema = _load_schema("worker_v2", mirror.__name__)
            assert _schema_enum_values(schema) == {member.value for member in mirror}

    def test_protocol_error_codes(self) -> None:
        """Every protocol error code reads the same on both sides: a code one
        side cannot read turns a classified failure into a protocol fault."""
        from batchalign.worker._types_v2 import ProtocolErrorCodeV2

        schema = _load_schema("worker_v2", "ProtocolErrorCodeV2")
        assert _schema_enum_values(schema) == {
            variant.value for variant in ProtocolErrorCodeV2
        }

    def test_whisper_chunk_span(self) -> None:
        from batchalign.worker._types_v2 import WhisperChunkSpanV2

        schema = _load_schema("worker_v2", "WhisperChunkSpanV2")
        _assert_fields_match(schema, WhisperChunkSpanV2)

    def test_asr_element(self) -> None:
        from batchalign.worker._types_v2 import AsrElementV2

        schema = _load_schema("worker_v2", "AsrElementV2")
        _assert_fields_match(schema, AsrElementV2)

    def test_indexed_word_timing(self) -> None:
        from batchalign.worker._types_v2 import IndexedWordTimingV2

        schema = _load_schema("worker_v2", "IndexedWordTimingV2")
        _assert_fields_match(schema, IndexedWordTimingV2)

    def test_speaker_segment(self) -> None:
        from batchalign.worker._types_v2 import SpeakerSegmentV2

        schema = _load_schema("worker_v2", "SpeakerSegmentV2")
        _assert_fields_match(schema, SpeakerSegmentV2)

    def test_interval_bounds_match_the_rust_range(self) -> None:
        """The Python interval bound admits exactly the schema's range.

        Rust's `AdmittedInterval` bounds are 0..=MAX_MS; the hand-written
        Python bound must refuse the same values, or an out-of-range segment
        passes Python and is refused by Rust as a runtime failure.
        """
        from annotated_types import Ge, Le

        from batchalign.worker._types_v2 import SpeakerSegmentV2

        schema = _load_schema("worker_v2", "SpeakerSegmentV2")
        for field in ("start_ms", "end_ms"):
            bound = schema["properties"][field]
            metadata = SpeakerSegmentV2.model_fields[field].metadata
            ge = next(m.ge for m in metadata if isinstance(m, Ge))
            le = next(m.le for m in metadata if isinstance(m, Le))
            assert (ge, le) == (bound["minimum"], bound["maximum"]), field

    def test_morphosyntax_request(self) -> None:
        from batchalign.worker._types_v2 import MorphosyntaxRequestV2

        schema = _load_schema("worker_v2", "MorphosyntaxRequestV2")
        # Python adds `kind` for Pydantic discrimination; Rust schema doesn't
        # include it (added by the tagged enum wrapper at serialization time).
        _assert_fields_match(
            schema, MorphosyntaxRequestV2, known_extra_python=frozenset({"kind"})
        )

    def test_forced_alignment_request(self) -> None:
        from batchalign.worker._types_v2 import ForcedAlignmentRequestV2

        schema = _load_schema("worker_v2", "ForcedAlignmentRequestV2")
        _assert_fields_match(
            schema, ForcedAlignmentRequestV2, known_extra_python=frozenset({"kind"})
        )

    def test_whisper_attention_capture(self) -> None:
        from batchalign.worker._types_v2 import (
            WhisperAttentionCaptureReceiptV2,
            WhisperAttentionCaptureRequestV2,
        )

        for model in (
            WhisperAttentionCaptureRequestV2,
            WhisperAttentionCaptureReceiptV2,
        ):
            _assert_fields_match(_load_schema("worker_v2", model.__name__), model)

    def test_asr_request(self) -> None:
        from batchalign.worker._types_v2 import AsrRequestV2

        schema = _load_schema("worker_v2", "AsrRequestV2")
        _assert_fields_match(
            schema, AsrRequestV2, known_extra_python=frozenset({"kind"})
        )

    def test_provider_diarization(self) -> None:
        """The two states of "separate speakers?" must agree across the wire.

        This union is what the bridge hands a provider adapter, so a tag spelled
        differently on one side would be a request the other cannot read. It was
        unwitnessed here until 2026-09-16, when the same question stopped being
        an integer on the Python half of the boundary.
        """
        from batchalign.worker._types_v2 import ProviderDiarizationV2

        schema = _load_schema("worker_v2", "ProviderDiarizationV2")
        _assert_tagged_union_matches(schema, ProviderDiarizationV2)

    def test_progress_event(self) -> None:
        """A progress event's scope and measure read the same on both sides.

        The supervisor's stall window takes the load scope and the
        request-progress ledger the request scope, each matching on the
        variant, so a scope, kind or field known to one side only would be an
        event the other refuses, or a number read as the wrong thing.
        """
        from batchalign.worker._types_v2 import (
            LoadMeasureV2,
            PhaseEdgeV2,
            ProgressEventV2,
            UnitProgressV2,
        )

        _assert_tagged_union_matches(
            _load_schema("worker_v2", "ProgressEventV2"),
            ProgressEventV2,
            tag="scope",
        )
        _assert_tagged_union_matches(
            _load_schema("worker_v2", "LoadMeasureV2"), LoadMeasureV2
        )
        _assert_fields_match(
            _load_schema("worker_v2", "UnitProgressV2"), UnitProgressV2
        )
        assert _schema_enum_values(_load_schema("worker_v2", "PhaseEdgeV2")) == {
            edge.value for edge in PhaseEdgeV2
        }

    def test_decode_budget_realtime_factor_matches_rust(self) -> None:
        """Pin Python's realtime factor to Rust's copy of the same constant.

        The two are hand-written in different languages (see the module
        docstring: Python V2 models are deliberately hand-written, so there
        is no codegen seam that would carry a bare numeric constant across
        the boundary the way a schema field carries a type shape). This
        test is the conformance check the field's own doc comments on both
        sides point at; if either constant changes, this fails until the
        other is updated to match.
        """
        from batchalign.inference.languages.cantonese._qwen_chunking import (
            DEADLINE_REALTIME_FACTOR,
        )

        # Mirrors `DEADLINE_REALTIME_FACTOR` in
        # `crates/batchalign-types/src/worker_v2/requests.rs`. Update both
        # together.
        rust_deadline_realtime_factor = 12.8
        assert DEADLINE_REALTIME_FACTOR == rust_deadline_realtime_factor, (
            "Python's DEADLINE_REALTIME_FACTOR "
            f"({DEADLINE_REALTIME_FACTOR}) has drifted from Rust's "
            f"({rust_deadline_realtime_factor}); the two ceilings this "
            "factor drives (Python's decode budget, Rust's transport "
            "ceiling) must be computed from the same number."
        )


def _stub_literal(alias: str) -> tuple[object, ...]:
    """The values the extension stub's ``Literal`` alias ``alias`` spells."""
    import ast

    stub = ROOT / "stubs" / "batchalign_core" / "batchalign_core.pyi"
    tree = ast.parse(stub.read_text())
    literal = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == alias
            for target in node.targets
        )
    )
    assert isinstance(literal, ast.Subscript)
    assert isinstance(literal.slice, ast.Tuple)
    return tuple(
        element.value
        for element in literal.slice.elts
        if isinstance(element, ast.Constant)
    )


def test_worker_error_kinds_match_rust() -> None:
    """The stub's ``WorkerErrorKind`` spells exactly Rust's error kinds.

    Rust's list (``batchalign_types::worker_v2::WorkerErrorKind::ALL``) is
    exported as ``batchalign_core.WORKER_ERROR_KINDS``; the stub's ``Literal``
    is the one Python spelling, which mypy checks every use against.
    """
    import batchalign_core

    assert _stub_literal("WorkerErrorKind") == tuple(batchalign_core.WORKER_ERROR_KINDS)


def test_stanza_names_match_rust() -> None:
    """The stub's ``StanzaProcessorName`` and ``StanzaRequirementName`` spell
    exactly Rust's closed sets, in Rust's order.

    Rust exports ``StanzaProcessor::ALL`` as ``STANZA_PROCESSORS`` and
    ``StanzaRequirement::ALL`` (with processors) as ``STANZA_REQUIREMENTS``;
    the worker reads both at runtime, and mypy reads the stub's ``Literal``.
    They used to be hand-written ``Literal`` copies in the worker modules.
    """
    import batchalign_core

    assert _stub_literal("StanzaProcessorName") == tuple(
        batchalign_core.STANZA_PROCESSORS
    )
    assert _stub_literal("StanzaRequirementName") == tuple(
        name for name, _ in batchalign_core.STANZA_REQUIREMENTS
    )
