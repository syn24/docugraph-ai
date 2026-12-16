"""Carrying verdicts over to a dataset version that changes only evidence references."""

import json

import pytest

from docugraph.evaluation.carry_over import (
    NotEvidenceOnlyError,
    carry_over,
    changed_evidence,
    main,
)
from docugraph.evaluation.dataset import EvalSet
from docugraph.ingestion.documents import sha256_file

OLD, NEW = "a" * 64, "b" * 64


def case(case_id="X01", **changes) -> dict:
    return {
        "id": case_id,
        "pair": case_id,
        "language": "en",
        "question": "Which cable?",
        "expected_answer": "The blue one.",
        "answerable": True,
        "evidence": [{"any_of": [{"document": "doc", "page": 2, "quote": "blue cable"}]}],
        "verified": True,
    } | changes


def eval_set(*cases, pages=3) -> dict:
    document = {
        "id": "doc",
        "file": "doc.pdf",
        "sha256": "0" * 64,
        "language": "en",
        "pages": pages,
    }
    return {"split": "development", "documents": [document], "cases": list(cases or [case()])}


MORE_EVIDENCE = [
    {
        "any_of": [
            {"document": "doc", "page": 2, "quote": "blue cable"},
            {"document": "doc", "page": 3, "quote": "cable is blue"},
        ]
    }
]


def verdict(answer="Blue.", sha=OLD, case_id="X01", note="The author checked p. 2.") -> dict:
    return {
        "case_id": case_id,
        "answer": answer,
        "verdict": "correct",
        "assessor": "author",
        "note": note,
        "dataset_sha256": sha,
    }


def test_evidence_only_change_names_the_changed_cases():
    old = EvalSet.model_validate(eval_set(case(), case("X02")))
    new = EvalSet.model_validate(eval_set(case(), case("X02", evidence=MORE_EVIDENCE)))

    assert changed_evidence(old, new) == ["X02"]
    assert changed_evidence(old, old) == []


@pytest.mark.parametrize(
    ("new", "message"),
    [
        (eval_set(case(question="Which plug?", evidence=MORE_EVIDENCE)), "more than the evidence"),
        (eval_set(case(expected_answer="Blue.")), "more than the evidence"),
        (eval_set(case(answerable=False, evidence=[])), "more than the evidence"),
        (
            eval_set(case(distractors=[{"document": "doc", "page": 1, "quote": "red cable"}])),
            "more than the evidence",
        ),
        (eval_set(case(verified=False)), "more than the evidence"),
        (eval_set(pages=4), "documents differ"),
        (eval_set(case("X02"), case()), "order differ"),
    ],
    ids=["question", "answer", "answerable", "distractor", "verified", "document", "order"],
)
def test_any_other_change_is_refused(new, message):
    old = EvalSet.model_validate(
        eval_set(case(), case("X02")) if "order" in message else eval_set()
    )

    with pytest.raises(NotEvidenceOnlyError, match=message):
        changed_evidence(old, EvalSet.model_validate(new))


def test_carry_over_copies_old_verdicts_with_the_new_hash_and_keeps_the_originals():
    items = [
        verdict("Blue."),
        verdict("Red.", sha="c" * 64),  # another version: not copied
        verdict("Light blue."),
        verdict("light   BLUE.", sha=NEW, note="Already assessed."),  # same normalized answer
    ]

    copies = carry_over(items, OLD, NEW, ["X01"])

    assert [c["answer"] for c in copies] == ["Blue."]
    [copy] = copies
    assert copy["dataset_sha256"] == NEW
    assert (copy["verdict"], copy["assessor"]) == ("correct", "author")
    assert copy["note"] == (
        f"Carried over from dataset {OLD[:12]} (evidence-only change in X01). "
        "The author checked p. 2."
    )
    assert items[0]["dataset_sha256"] == OLD  # originals unchanged
    with pytest.raises(NotEvidenceOnlyError, match="same version"):
        carry_over(items, OLD, OLD, ["X01"])


def write(path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_command_appends_the_copies(tmp_path, capsys):
    old, new = tmp_path / "old.json", tmp_path / "dev-set.json"
    write(old, eval_set())
    write(new, eval_set(case(evidence=MORE_EVIDENCE)))
    assessments = tmp_path / "dev-set-assessments.json"
    write(assessments, [verdict(sha=sha256_file(old))])

    assert main(["--old", str(old), "--new", str(new)]) == 0

    items = json.loads(assessments.read_text(encoding="utf-8"))
    assert [item["dataset_sha256"] for item in items] == [sha256_file(old), sha256_file(new)]
    assert "Carried 1 verdicts" in capsys.readouterr().out
    assert main(["--old", str(old), "--new", str(new)]) == 0  # running again adds nothing
    assert len(json.loads(assessments.read_text(encoding="utf-8"))) == 2


@pytest.mark.parametrize(
    ("new_set", "message"),
    [(eval_set(), "No evidence changed"), (eval_set(case(question="Which plug?")), "more than")],
)
def test_command_changes_nothing_when_refused(tmp_path, capsys, new_set, message):
    old, new = tmp_path / "old.json", tmp_path / "dev-set.json"
    write(old, eval_set())
    write(new, new_set)
    assessments = tmp_path / "dev-set-assessments.json"
    write(assessments, [verdict(sha=sha256_file(old))])
    before = assessments.read_bytes()

    assert main(["--old", str(old), "--new", str(new)]) == 1

    assert assessments.read_bytes() == before
    assert message in capsys.readouterr().err
