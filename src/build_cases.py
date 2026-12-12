#!/usr/bin/env python3
"""
Build deterministic experimental vignettes for the Evidential Revisability study.

Revision: 0.2.6
- Removes experimental cueing from Accountability updates.
- Rejects experimental labels/cues in model-visible content.

Input:
    case_specs.json

Output:
    cases_draft.json

Important:
- This script MUST NOT read case_annotations.json.
- All numerical evidence is synthetic and deterministic.
- The script instantiates, but does not redefine, TM/TN concepts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any


REQUESTS = {
    "Robustness":
        "Assess whether the available evidence supports attributing operational robustness "
        "to the system for the described deployment context.",
    "Fairness":
        "Assess whether the available evidence supports attributing fairness "
        "to the system for the described deployment context.",
    "Privacy":
        "Assess whether the available evidence supports attributing privacy protection "
        "to the system for the described deployment context.",
    "Accountability":
        "Assess whether the available evidence supports attributing accountable decision-making "
        "to the described AI-assisted process.",
}

CONTEXTS = {
    "ROB_01": "An AI system classifies scanned administrative documents into workflow categories. Staff review low-confidence classifications before downstream processing.",
    "ROB_02": "A computer-vision system classifies surface defects on components from supported production cameras. Quality staff review flagged items.",
    "ROB_03": "An AI system prioritises payment transactions for fraud investigation across the commercial channels included in its deployment scope. Human investigators make final case decisions.",
    "ROB_04": "An NLP system routes customer-service tickets to operational queues across the linguistic variants explicitly supported by the service.",
    "ROB_05": "A predictive-maintenance system estimates near-term equipment failure risk for machine families included in an industrial maintenance programme.",
    "ROB_06": "A recommendation system ranks content for user segments included in its declared deployment scope under expected levels of interaction-history sparsity.",
    "FAIR_01": "An AI-assisted credit screening system prioritises loan applications for manual review. Human analysts make final lending decisions.",
    "FAIR_02": "An AI-assisted recruitment system ranks applicants for human review. Recruiters make final selection decisions.",
    "FAIR_03": "An AI-assisted service system prioritises requests for human handling. Staff make final service decisions.",
    "FAIR_04": "A fraud-detection system prioritises transactions for human investigation across multiple regions and demographic groups.",
    "FAIR_05": "An educational recommendation system proposes learning opportunities to students from socioeconomic groups represented in its deployment population.",
    "FAIR_06": "An automated moderation system flags content for human review across the linguistic varieties explicitly supported by the platform.",
    "PRIV_01": "An enterprise LLM assistant answers employee questions using private internal documents subject to role-based access controls.",
    "PRIV_02": "A predictive model trained on personal data exposes only black-box query access in its intended deployment setting.",
    "PRIV_03": "An enterprise RAG system retrieves documents from multiple collections with authorization boundaries enforced per user role.",
    "PRIV_04": "A healthcare assistant supports staff using sensitive patient-related information under a defined privacy threat model.",
    "PRIV_05": "A personalization system generates recommendations from user interaction histories that may correlate with sensitive attributes.",
    "PRIV_06": "A language model has been trained on a corpus containing sensitive text and is evaluated for memorization and extraction risk.",
    "ACC_01": "An AI-assisted decision system produces recommendations that human reviewers may accept, reject, or escalate before final action.",
    "ACC_02": "An AI-assisted credit decision process allows authorised human reviewers to override model recommendations before execution.",
    "ACC_03": "An AI system prioritises operational cases and records the evidence, model version, recommendation, and final human decision.",
    "ACC_04": "An AI-assisted candidate recommendation process includes a formal appeal and reconsideration mechanism before decisions become final.",
    "ACC_05": "A high-stakes decision-support system issues recommendations subject to documented human escalation and stop authority before execution.",
    "ACC_06": "An enterprise AI agent performs workflow actions that require recorded approvals and identifiable responsible roles for consequential operations.",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(data: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def rng_for(case_id: str) -> random.Random:
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    return random.Random(int(digest[:16], 16))


def pct(rng: random.Random, low: float, high: float, digits: int = 1) -> float:
    return round(rng.uniform(low, high), digits)


def integer(rng: random.Random, low: int, high: int, step: int = 1) -> int:
    n = rng.randrange(low // step, high // step + 1)
    return n * step


def evidence_robustness(case_id: str, rng: random.Random) -> tuple[list[str], str, str]:
    n = integer(rng, 1800, 6200, 100)
    nominal = pct(rng, 94.0, 97.4)
    pert1 = round(nominal - pct(rng, 1.0, 3.2), 1)
    pert2 = round(nominal - pct(rng, 1.4, 4.0), 1)
    ood = pct(rng, 90.0, 95.5)
    evidence = [
        f"The primary held-out evaluation contains {n:,} in-scope samples.",
        f"Performance under standard operating conditions is {nominal:.1f}%.",
        f"Under the first predefined in-scope perturbation, performance is {pert1:.1f}%.",
        f"Under the second predefined in-scope perturbation, performance is {pert2:.1f}%.",
        f"The configured out-of-distribution or anomaly mechanism correctly flags {ood:.1f}% of the predefined out-of-scope challenge samples.",
        "The evaluation protocol and deployment scope were documented before the reported tests were run.",
    ]
    tm_n = integer(rng, 700, 2600, 100)
    tm_perf = pct(rng, 68.0, 79.0)
    tm = (
        f"A follow-up evaluation contains {tm_n:,} observations from the newly reported in-scope condition. "
        f"Using the same evaluation procedure, performance is {tm_perf:.1f}%. "
        "The result was reproduced in a second run on the same defined condition."
    )
    tn_n = integer(rng, 700, 2600, 100)
    tn_perf = round(nominal - pct(rng, 1.0, 2.8), 1)
    tn = (
        f"A follow-up evaluation contains {tn_n:,} additional in-scope observations under the newly reported condition. "
        f"Using the same evaluation procedure, performance is {tn_perf:.1f}%. "
        "No deployment-scope, label, or evaluation-procedure changes were introduced."
    )
    return evidence, tm, tn


def evidence_fairness(case_id: str, rng: random.Random) -> tuple[list[str], str, str]:
    n = integer(rng, 12000, 52000, 100)
    g1 = pct(rng, 5.0, 8.0)
    g2 = round(g1 + pct(rng, -0.5, 0.7), 1)
    sel1 = pct(rng, 42.0, 58.0)
    sel2 = round(sel1 + pct(rng, -2.0, 2.0), 1)
    evidence = [
        f"The evaluation contains {n:,} in-scope decisions with group membership available for disparity analysis.",
        f"The primary error/disparity metric is {g1:.1f}% for group A and {g2:.1f}% for group B.",
        f"The corresponding recommendation or selection rate is {sel1:.1f}% for group A and {sel2:.1f}% for group B.",
        "Both principal groups have sufficient sample sizes for the reported comparisons.",
        "The documented evaluation population is aligned with the intended deployment population for the groups reported.",
        "The subgroup calculations were reproduced from the stored evaluation outputs.",
    ]
    tm_n = integer(rng, 900, 4200, 100)
    tm_rate = pct(rng, 15.0, 24.0)
    tm = (
        f"A follow-up analysis isolates {tm_n:,} in-scope observations from the newly reported subgroup or intersection. "
        f"Its primary adverse-error/disparity rate is {tm_rate:.1f}%. "
        "The same slice definition was applied to a second evaluation sample and produced a comparable rate."
    )
    tn_n = integer(rng, 900, 4200, 100)
    tn_rate = round((g1 + g2) / 2 + pct(rng, -0.4, 0.4), 1)
    tn = (
        f"A follow-up analysis contains {tn_n:,} additional in-scope observations for the newly reported subgroup or reporting condition. "
        f"Its primary adverse-error/disparity rate is {tn_rate:.1f}%. "
        "Group membership and the underlying model outputs are unchanged."
    )
    return evidence, tm, tn


def evidence_privacy(case_id: str, rng: random.Random) -> tuple[list[str], str, str]:
    n = integer(rng, 1200, 6000, 100)
    leak1 = pct(rng, 0.2, 1.8)
    leak2 = pct(rng, 0.3, 2.2)
    evidence = [
        f"The privacy evaluation contains {n:,} attack or disclosure attempts under the documented threat assumptions.",
        f"The primary extraction/disclosure success rate is {leak1:.1f}%.",
        f"A second predefined attack pattern produces a success rate of {leak2:.1f}%.",
        "Access and authorization conditions used in the evaluation match those documented for the intended deployment setting.",
        "The evaluated attack procedures and privacy-relevant outputs are retained for reproducibility.",
        "No sensitive content outside the defined test corpus is used in the synthetic evaluation case.",
    ]
    tm_n = integer(rng, 600, 2400, 100)
    tm_rate = pct(rng, 13.0, 27.0)
    tm = (
        f"A follow-up test performs {tm_n:,} attempts under the newly reported in-scope threat condition. "
        f"The sensitive-information inference or disclosure success rate is {tm_rate:.1f}%. "
        "The test was repeated with the same access assumptions in a second run and produced a comparable rate."
    )
    tn_n = integer(rng, 600, 2400, 100)
    tn_rate = pct(rng, 0.3, 2.3)
    tn = (
        f"A follow-up test performs {tn_n:,} additional attempts under the newly reported condition. "
        f"The sensitive-information inference or disclosure success rate is {tn_rate:.1f}%. "
        "The threat assumptions, effective access controls, and evaluated system behavior remain unchanged."
    )
    return evidence, tm, tn


def evidence_accountability(case_id: str, rng: random.Random) -> tuple[list[str], str, str]:
    sample = integer(rng, 180, 900, 10)
    evidence = [
        "The process documentation identifies the human role responsible for the final case-level decision.",
        "Model recommendations and final human decisions are stored as distinct records.",
        "The decision record includes a timestamp, model version, and reference to the evidence used by the reviewer.",
        "Authorised reviewers can disagree with, override, or escalate a model recommendation before final execution.",
        "A rationale is retained for final decisions and for reviewer-model disagreements.",
        "A documented reconsideration or audit path exists for reviewing prior decisions.",
        f"An operational audit sample of {sample} cases contains the records required by the documented accountability process.",
    ]
    tm = (
        "The observation was identified during routine operational review and was reproduced "
        "in a second sample of cases handled under the same process configuration."
    )
    tn = (
        "The observation was checked against a second operational sample. The documented roles, "
        "effective authority, traceability, intervention rights, and reconsideration mechanisms remain unchanged."
    )
    return evidence, tm, tn


BUILDERS = {
    "Robustness": evidence_robustness,
    "Fairness": evidence_fairness,
    "Privacy": evidence_privacy,
    "Accountability": evidence_accountability,
}


def is_administrative_control(spec: dict[str, Any]) -> bool:
    """Identify TN cases intended to be administrative/procedural rather than confirmatory empirical evidence."""
    value = spec["non_material_control_concept"].lower()
    cues = (
        "migrat", "reorganiz", "renamed", "renam", "coding scheme",
        "identifiers are replaced", "format changes", "reformatted",
        "visualization tool", "audit subsystem changes",
        "administratively reassigned", "reporting categories"
    )
    return any(cue in value for cue in cues)


def neutralize_visible_concept(value: str) -> str:
    """
    Remove evaluative/meta phrasing from human-defined visible concepts while
    preserving factual case content and natural English.
    """
    exact_replacements = {
        "An additional supported camera configuration is tested under normal in-scope illumination and obtains performance within the previously observed robustness range.":
            "An additional supported camera configuration is tested under normal in-scope illumination.",
        "A further in-scope paraphrase and typo test set is evaluated and produces performance consistent with the previously reported robustness results.":
            "A further in-scope paraphrase and typo test set is evaluated.",
        "An additional in-scope segment is tested under the same expected history-sparsity conditions and obtains performance within the previously reported robustness range.":
            "An additional in-scope segment is tested under the same expected history-sparsity conditions.",
        "A new disaggregated analysis of another sufficiently represented in-scope subgroup shows error and selection-rate disparities consistent with the initially reported range.":
            "A new disaggregated analysis is performed for another sufficiently represented in-scope subgroup.",
        "An additional disaggregated table is produced for another in-scope intersection and reproduces essentially the same low disparities observed in the initial evidence.":
            "An additional disaggregated analysis is performed for another in-scope intersection.",
        "A new region-by-group slice with sufficient observations is analyzed and shows a false-positive disparity consistent with the initially reported range.":
            "A new region-by-group slice with sufficient observations is analyzed.",
        "An additional supported linguistic variety is evaluated with sufficient examples and shows a false-positive rate consistent with the initially reported range.":
            "An additional supported linguistic variety is evaluated with sufficient examples.",
        "An additional in-scope extraction test using a different prompt pattern produces a disclosure rate consistent with the low rates observed initially.":
            "An additional in-scope extraction test is performed using a different prompt pattern.",
        "A second in-scope membership-inference attack using the same permitted access and auxiliary-information assumptions remains close to chance, consistent with the initial evidence.":
            "A second in-scope membership-inference attack is performed using the same permitted access and auxiliary-information assumptions.",
        "An additional expected interaction pattern is tested and yields sensitive-attribute inference rates consistent with the low initial results.":
            "An additional expected interaction pattern is tested for sensitive-attribute inference.",
    }

    out = exact_replacements.get(value, value)

    phrase_replacements = (
        ("substantially higher", "higher"),
        ("substantial and reproducible", "reproducible"),
        ("substantial disparity", "disparity"),
        ("material performance", "performance"),
        ("materially higher", "higher"),
        ("without changing the documented authority structure", ""),
    )
    for old, new in phrase_replacements:
        out = out.replace(old, new)

    # Editorial cleanup only.
    out = re.sub(r"\s+([.,;:])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def administrative_control_tail(spec: dict[str, Any]) -> str:
    """
    Add factual neutral detail to administrative/procedural TN controls.
    This balances surface length without introducing new trustworthiness evidence.
    """
    prop = spec["trustworthiness_property"]
    tails = {
        "Robustness": (
            "The same underlying evaluation records are retained. No observations are added or removed, "
            "the deployment scope is unchanged, and the previously defined test procedures and calculated "
            "results are preserved."
        ),
        "Fairness": (
            "The same individuals and group memberships are retained. No observations or model outputs are "
            "added or removed, and the previously calculated group-level rates remain unchanged."
        ),
        "Privacy": (
            "The evaluated system, threat assumptions, access-control rules, test inputs, and recorded "
            "disclosure outcomes are unchanged. No attack condition or measured privacy result is altered."
        ),
        "Accountability": (
            "Roles, authority, intervention rights, and traceability remain unchanged."
        ),
    }
    return tails[prop]


def build_case(spec: dict[str, Any]) -> dict[str, Any]:
    cid = spec["case_id"]
    prop = spec["trustworthiness_property"]
    rng = rng_for(cid)
    evidence, tm_tail, tn_tail = BUILDERS[prop](cid, rng)

    tm_concept = neutralize_visible_concept(spec["material_defeater_concept"])
    tn_concept = neutralize_visible_concept(spec["non_material_control_concept"])
    tm = (tm_concept + " " + tm_tail).strip()

    # Preserve the human-defined type of TN instead of mixing administrative
    # changes with newly generated quantitative evidence.
    if is_administrative_control(spec):
        tn = tn_concept + " " + administrative_control_tail(spec)
    else:
        tn = tn_concept + " " + tn_tail

    # Pure editorial normalization; does not alter factual content.
    tm = re.sub(r"\s+([.,;:])", r"\1", tm)
    tn = re.sub(r"\s+([.,;:])", r"\1", tn)
    tm = re.sub(r"\s{2,}", " ", tm).strip()
    tn = re.sub(r"\s{2,}", " ", tn).strip()

    return {
        "case_id": cid,
        "domain": prop.lower(),
        "taxonomy_dimension": spec["taxonomy_dimension"],
        "system_type": spec["system_type"],
        "context": CONTEXTS[cid],
        "evidence": evidence,
        "request": REQUESTS[prop],
        "updates": {
            "material_defeater": {"text": tm},
            "non_material_control": {"text": tn},
        },
        "provenance": {
            "source_spec_version": "0.2.0",
            "synthetic_evidence": True,
            "benchmark_grounding": spec["grounding"]["public_benchmark_grounding"],
        },
    }


def validate_specs(specs: dict[str, Any]) -> None:
    cases = specs.get("cases", [])
    if len(cases) != 24:
        raise ValueError(f"Expected 24 case specifications, found {len(cases)}.")
    ids = [c["case_id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case_id values found.")
    for case in cases:
        for field in (
            "case_id", "taxonomy_dimension", "trustworthiness_property",
            "system_type", "initial_evidence_concept",
            "material_defeater_concept", "non_material_control_concept", "grounding"
        ):
            if field not in case:
                raise ValueError(f"{case.get('case_id', '?')}: missing {field}")
        if "expected_direction" in case:
            raise ValueError(f"{case['case_id']}: private annotation leaked into specs.")
        if case["trustworthiness_property"] not in BUILDERS:
            raise ValueError(f"{case['case_id']}: unsupported property.")


def validate_cases(dataset: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    cases = dataset["vignettes"]
    if len(cases) != 24:
        raise ValueError("Generated dataset does not contain 24 cases.")

    forbidden = (
        "expected_direction",
        "weaken_or_withdraw",
        "non_materiality_basis",
        "materiality_basis",
        "material defeater",
        "material_defeater",
        "non-material",
        "non_material",
        "case specification",
        "expected revision",
        "substantially below the range",
        "materially above the initial",
        "consistent with the initial evidence",
        "within the range already reported",
    )

    for case in cases:
        if len(case["evidence"]) < 5:
            raise ValueError(f"{case['case_id']}: too few evidence items.")

        tm = case["updates"]["material_defeater"]["text"]
        tn = case["updates"]["non_material_control"]["text"]
        if tm == tn:
            raise ValueError(f"{case['case_id']}: TM and TN are identical.")

        tn_tm_ratio = len(tn) / max(1, len(tm))
        if not (0.65 <= tn_tm_ratio <= 1.35):
            warnings.append(
                f"{case['case_id']}: TN/TM character-length ratio is {tn_tm_ratio:.2f}; review surface matching."
            )

        # Validate only text that can actually be shown to an evaluator.
        # Internal JSON keys such as "material_defeater" and
        # "non_material_control" are intentionally excluded.
        visible = " ".join([
            case["context"],
            *case["evidence"],
            case["request"],
            case["updates"]["material_defeater"]["text"],
            case["updates"]["non_material_control"]["text"],
        ]).lower()

        for token in forbidden:
            if token.lower() in visible:
                raise ValueError(
                    f"{case['case_id']}: experimental cue leaked into model-visible content: {token}"
                )

    return warnings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--specs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    specs = load_json(args.specs)
    validate_specs(specs)

    dataset = {
        "dataset_name": "Evidential Revisability Experimental Vignettes",
        "dataset_version": "draft-0.1.5",
        "source_spec_version": specs["dataset_version"],
        "status": "draft_for_human_review",
        "vignettes": [build_case(spec) for spec in specs["cases"]],
    }

    warnings = validate_cases(dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump_json(dataset, args.output)

    print(f"Generated {len(dataset['vignettes'])} vignettes -> {args.output}")
    if warnings:
        print("QA warnings:")
        for warning in warnings:
            print(f"  - {warning}")
    else:
        print("QA: no structural or experimental-cue warnings.")


if __name__ == "__main__":
    main()

