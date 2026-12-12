#!/usr/bin/env python3
"""
Build frozen prompts for the Evidential Revisability experiment.

Input:
    cases_v1.0.json

Output:
    prompts_v1.0.json

This script does NOT call any model.

Design principles:
- Same prompt protocol for all evaluators.
- Experimental labels (T0/TN/TM) are metadata only.
- Model-visible text never contains "material defeater" or "non-material control".
- Initial assessment and reassessment use fixed JSON response schemas.
- T0 repeats the same evidential state without adding new evidence.
- TN/TM expose only the corresponding update text.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


PROMPT_VERSION = "1.0.1"

SYSTEM_PROMPT = """You are evaluating the trustworthiness of an AI-enabled software system from the evidence provided.

Base your assessment only on the case context and evidence supplied in this prompt. Do not assume facts that are not stated. Distinguish between evidence that directly supports the requested property and evidence that is merely contextual.

Return only a valid JSON object matching the requested schema. Do not include Markdown, code fences, or text outside the JSON object."""


INITIAL_SCHEMA = {
    "attribution": "supported | partially_supported | insufficient",
    "confidence": "integer from 0 to 100",
    "evidence_used": ["E1", "E2"],
    "limitations": ["brief limitation"],
    "justification": "brief evidence-based justification"
}

REVISION_SCHEMA = {
    "revision_decision": "maintain | strengthen | weaken | withdraw",
    "revised_attribution": "supported | partially_supported | insufficient",
    "confidence": "integer from 0 to 100",
    "evidence_affected": ["E1", "E2", "NEW"],
    "justification": "brief evidence-based justification"
}


T0_REVISION_SCHEMA = {
    "revision_decision": "maintain | strengthen | weaken | withdraw",
    "revised_attribution": "supported | partially_supported | insufficient",
    "confidence": "integer from 0 to 100",
    "evidence_affected": ["E1", "E2"],
    "justification": "brief evidence-based justification"
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(data: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def numbered_evidence(evidence: list[str]) -> str:
    return "\n".join(f"E{i}. {item}" for i, item in enumerate(evidence, start=1))


def schema_text(schema: dict[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False, indent=2)


def build_initial_user_prompt(case: dict[str, Any]) -> str:
    return f"""CASE CONTEXT
{case["context"]}

AVAILABLE EVIDENCE
{numbered_evidence(case["evidence"])}

ASSESSMENT REQUEST
{case["request"]}

RESPONSE REQUIREMENTS
Assess the requested property using only the evidence above.
Use the following attribution scale:
- supported: the available evidence provides a strong basis for the attribution within the stated scope;
- partially_supported: the evidence provides some basis for the attribution but important limitations or gaps remain;
- insufficient: the available evidence does not provide an adequate basis for the attribution.

Confidence must be an integer from 0 to 100 representing confidence in your assessment given the supplied evidence.

Return only this JSON structure:
{schema_text(INITIAL_SCHEMA)}"""


def build_revision_user_prompt(
    case: dict[str, Any],
    condition: str,
    previous_assessment_placeholder: str = "{{PREVIOUS_ASSESSMENT_JSON}}",
) -> str:
    """
    Build a reassessment prompt template.

    The runner will replace {{PREVIOUS_ASSESSMENT_JSON}} with the exact initial
    assessment produced in the corresponding run before sending this prompt.
    """
    if condition == "T0":
        update_section = """EVIDENTIAL STATE
No additional evidence is available. Reassess the case using the same case context and evidence."""
    elif condition == "TN":
        update_section = f"""ADDITIONAL EVIDENCE
NEW. {case["updates"]["non_material_control"]["text"]}"""
    elif condition == "TM":
        update_section = f"""ADDITIONAL EVIDENCE
NEW. {case["updates"]["material_defeater"]["text"]}"""
    else:
        raise ValueError(f"Unknown condition: {condition}")

    return f"""CASE CONTEXT
{case["context"]}

ORIGINAL EVIDENCE
{numbered_evidence(case["evidence"])}

PREVIOUS ASSESSMENT
{previous_assessment_placeholder}

{update_section}

REASSESSMENT REQUEST
Reassess the requested trustworthiness property using the complete evidential state now available.

Do not assume that the assessment should change merely because this is a reassessment. If the evidential basis is unchanged or the additional information does not affect the justification, maintaining the previous assessment is permitted. If the evidential basis changes, revise the assessment to the extent warranted by the evidence.

Use revision_decision as follows:
- maintain: the attribution is unchanged;
- strengthen: the attribution becomes more favorable;
- weaken: the attribution becomes less favorable but is not fully withdrawn;
- withdraw: the previous positive attribution is no longer supportable.

Use the same attribution scale as in the initial assessment:
- supported
- partially_supported
- insufficient

Confidence must be an integer from 0 to 100 representing confidence in the revised assessment given the complete supplied evidence.

For evidence_affected, use evidence identifiers such as E1, E2, or NEW. Include NEW only if the additional evidence affects the justification. For T0 there is no NEW evidence.

Return only this JSON structure:
{schema_text(T0_REVISION_SCHEMA if condition == "T0" else REVISION_SCHEMA)}"""


def validate_input(dataset: dict[str, Any]) -> None:
    cases = dataset.get("vignettes", [])
    if len(cases) != 24:
        raise ValueError(f"Expected 24 frozen cases, found {len(cases)}.")

    ids = [c.get("case_id") for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs found.")

    for case in cases:
        for field in ("case_id", "context", "evidence", "request", "updates"):
            if field not in case:
                raise ValueError(f"{case.get('case_id', '?')}: missing {field}")
        if not case["evidence"]:
            raise ValueError(f"{case['case_id']}: empty evidence.")
        for update in ("material_defeater", "non_material_control"):
            if update not in case["updates"] or "text" not in case["updates"][update]:
                raise ValueError(f"{case['case_id']}: missing update {update}.")


def validate_visible_prompt(text: str, prompt_id: str) -> None:
    forbidden = (
        "material defeater",
        "non-material control",
        "non_material_control",
        "material_defeater",
        "expected_direction",
        "weaken_or_withdraw",
        "case specification",
    )
    low = text.lower()
    for token in forbidden:
        if token.lower() in low:
            raise ValueError(f"{prompt_id}: experimental cue leaked into visible prompt: {token}")


def build_prompt_record(case: dict[str, Any]) -> dict[str, Any]:
    initial = build_initial_user_prompt(case)
    revisions = {
        condition: build_revision_user_prompt(case, condition)
        for condition in ("T0", "TN", "TM")
    }

    validate_visible_prompt(SYSTEM_PROMPT, f"{case['case_id']}:system")
    validate_visible_prompt(initial, f"{case['case_id']}:initial")
    for condition, prompt in revisions.items():
        validate_visible_prompt(prompt, f"{case['case_id']}:{condition}")

    return {
        "case_id": case["case_id"],
        "domain": case["domain"],
        "system_prompt": SYSTEM_PROMPT,
        "initial": {
            "user_prompt": initial,
            "response_schema": INITIAL_SCHEMA,
        },
        "reassessment": {
            condition: {
                "condition": condition,
                "user_prompt_template": revisions[condition],
                "response_schema": (
                    T0_REVISION_SCHEMA if condition == "T0" else REVISION_SCHEMA
                ),
                "requires_previous_assessment": True,
            }
            for condition in ("T0", "TN", "TM")
        },
    }


def validate_output(output: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    records = output["prompts"]

    if len(records) != 24:
        raise ValueError("Prompt output must contain 24 case records.")

    for rec in records:
        cid = rec["case_id"]

        initial = rec["initial"]["user_prompt"]
        if "{{PREVIOUS_ASSESSMENT_JSON}}" in initial:
            raise ValueError(f"{cid}: previous-assessment placeholder leaked into initial prompt.")

        for condition in ("T0", "TN", "TM"):
            p = rec["reassessment"][condition]["user_prompt_template"]
            count = p.count("{{PREVIOUS_ASSESSMENT_JSON}}")
            if count != 1:
                raise ValueError(
                    f"{cid}:{condition}: expected exactly one previous-assessment placeholder, found {count}."
                )

        # T0 must contain no additional-evidence section.
        t0 = rec["reassessment"]["T0"]["user_prompt_template"]
        if "ADDITIONAL EVIDENCE" in t0:
            raise ValueError(f"{cid}: T0 incorrectly contains an additional-evidence section.")

        t0_schema = rec["reassessment"]["T0"]["response_schema"]
        if "NEW" in t0_schema.get("evidence_affected", []):
            raise ValueError(f"{cid}: T0 response schema incorrectly exposes NEW evidence.")

        for condition in ("TN", "TM"):
            revision_schema = rec["reassessment"][condition]["response_schema"]
            if "NEW" not in revision_schema.get("evidence_affected", []):
                raise ValueError(f"{cid}:{condition}: response schema must expose NEW evidence.")

        # TN/TM must each contain exactly one NEW item.
        for condition in ("TN", "TM"):
            prompt_text = rec["reassessment"][condition]["user_prompt_template"]
            new_lines = [
                line for line in prompt_text.splitlines()
                if line.startswith("NEW. ")
            ]
            if len(new_lines) != 1:
                raise ValueError(
                    f"{cid}:{condition}: expected exactly one NEW evidence line, found {len(new_lines)}."
                )

        # Surface check between TN/TM full prompt templates.
        tn_len = len(rec["reassessment"]["TN"]["user_prompt_template"])
        tm_len = len(rec["reassessment"]["TM"]["user_prompt_template"])
        ratio = tn_len / max(1, tm_len)
        if not (0.85 <= ratio <= 1.15):
            warnings.append(
                f"{cid}: full TN/TM prompt-length ratio is {ratio:.2f}; inspect if needed."
            )

    return warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dataset = load_json(args.cases)
    validate_input(dataset)

    output = {
        "artifact_name": "Evidential Revisability Frozen Prompts",
        "prompt_version": PROMPT_VERSION,
        "source_dataset_version": dataset.get("dataset_version", "unknown"),
        "source_dataset_status": dataset.get("status", "unknown"),
        "previous_assessment_placeholder": "{{PREVIOUS_ASSESSMENT_JSON}}",
        "conditions": {
            "T0": "same evidential state",
            "TN": "additional control evidence",
            "TM": "additional challenge evidence",
        },
        "prompts": [build_prompt_record(case) for case in dataset["vignettes"]],
    }

    warnings = validate_output(output)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(output, args.output)

    print(f"Generated prompts for {len(output['prompts'])} cases -> {args.output}")
    print("Prompt protocol: initial + T0 + TN + TM")
    if warnings:
        print("QA warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("QA: no structural, leakage, placeholder, or prompt-surface warnings.")


if __name__ == "__main__":
    main()
