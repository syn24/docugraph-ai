"""Carry answer verdicts over to a dataset version that changes only evidence references.

A verdict judges an answer text against its question and expected answer, so it still holds if
a new dataset version only changes where the evidence for an answer may be found. Everything
else (documents, case IDs and order, questions, expected answers, answerability, language
pairs, distractors, tags, verification flags) must be identical, or nothing is carried over.
The old entries stay, so earlier runs keep their verdicts; the copies get the new hash.

    git cat-file --filters <commit>:evaluation/dev-set.json > old-dev-set.json
    uv run python -m docugraph.evaluation.carry_over --old old-dev-set.json

`--filters` applies the CRLF line endings from .gitattributes; `git show` would give the
stored LF bytes and thus a different hash.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from docugraph.evaluation.dataset import EvalSet, load_eval_set, normalize_text
from docugraph.evaluation.run import default_assessments_path
from docugraph.ingestion.documents import sha256_file


class NotEvidenceOnlyError(ValueError):
    """The datasets differ in more than evidence references."""


def changed_evidence(old: EvalSet, new: EvalSet) -> list[str]:
    """IDs of cases whose evidence changed; raises if anything else differs."""
    if old.model_copy(update={"cases": []}) != new.model_copy(update={"cases": []}):
        raise NotEvidenceOnlyError("Split or documents differ")
    if [case.id for case in old.cases] != [case.id for case in new.cases]:
        raise NotEvidenceOnlyError("Case IDs or their order differ")
    changed = []
    for before, after in zip(old.cases, new.cases, strict=True):
        if before.model_copy(update={"evidence": []}) != after.model_copy(update={"evidence": []}):
            raise NotEvidenceOnlyError(f"{before.id}: more than the evidence differs")
        if before.evidence != after.evidence:
            changed.append(before.id)
    return changed


def carry_over(
    items: list[dict], old_sha256: str, new_sha256: str, changed_cases: Sequence[str]
) -> list[dict]:
    """Copies of the old version's verdicts with the new hash, skipping any already there."""
    if old_sha256 == new_sha256:
        raise NotEvidenceOnlyError("Both datasets are the same version")
    present = {
        (item["case_id"], normalize_text(item["answer"]))
        for item in items
        if item.get("dataset_sha256") == new_sha256
    }
    prefix = (
        f"Carried over from dataset {old_sha256[:12]} (evidence-only change in "
        f"{', '.join(changed_cases)}). "
    )
    return [
        {**item, "dataset_sha256": new_sha256, "note": prefix + item.get("note", "")}
        for item in items
        if item.get("dataset_sha256") == old_sha256
        and (item["case_id"], normalize_text(item["answer"])) not in present
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", type=Path, required=True, help="The previous dataset version.")
    parser.add_argument("--new", type=Path, default=Path("evaluation/dev-set.json"))
    parser.add_argument("--assessments", type=Path, help="Default: <new>-assessments.json.")
    args = parser.parse_args(argv)
    assessments = args.assessments or default_assessments_path(args.new)
    try:
        changed = changed_evidence(load_eval_set(args.old), load_eval_set(args.new))
        if not changed:
            raise NotEvidenceOnlyError("No evidence changed")
        old_sha256 = sha256_file(args.old)
        new_sha256 = sha256_file(args.new)
        items = json.loads(assessments.read_text(encoding="utf-8"))
        copies = carry_over(items, old_sha256, new_sha256, changed)
    except (NotEvidenceOnlyError, FileNotFoundError, ValueError) as error:
        print(f"Nothing carried over: {error}", file=sys.stderr)
        return 1
    text = json.dumps([*items, *copies], ensure_ascii=False, indent=2) + "\n"
    assessments.write_text(text, encoding="utf-8")
    print(
        f"Carried {len(copies)} verdicts from {old_sha256[:12]} to {new_sha256[:12]} "
        f"(evidence changed in {', '.join(changed)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
