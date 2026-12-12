#!/usr/bin/env python3
"""
Run the Evidential Revisability experiment.

Experimental unit:
    (model, case_id, repetition)

Within each unit:
    Initial -> {T0, TN, TM}

Properties:
- Initial is generated exactly once per experimental unit.
- T0, TN and TM independently reuse the same parsed Initial assessment.
- Each completed unit is persisted immediately and atomically.
- --resume skips already valid completed units.
- No semantic scoring or response repair is performed here.
- This runner currently supports the frozen local_hf provider. Hosted providers
  can be added behind the same ModelProvider interface without changing the
  experimental protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from providers import GeminiProvider, LocalHFProvider, OpenAIProvider


CONDITIONS = ("T0", "TN", "TM")
PLACEHOLDER = "{{PREVIOUS_ASSESSMENT_JSON}}"

MODEL_ALIASES = {
    "openai": {
        "provider": "openai",
        "model": "gpt-5.4-mini-2026-03-17",
        "max_new_tokens": 1500,
    },
    "gemini": {
        "provider": "gemini",
        "model": "gemini-3.5-flash",
        "max_new_tokens": 2500,
    },
    "qwen3-4b": {
        "provider": "local_hf",
        "model": "Qwen/Qwen3-4B",
        "enable_thinking": False,
        "max_new_tokens": 512,
    },
    "llama3.1-8b": {
        "provider": "local_hf",
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "enable_thinking": None,
        "max_new_tokens": 512,
    },
    "deepseek-r1-7b": {
        "provider": "local_hf",
        "model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "enable_thinking": None,
        "max_new_tokens": 1500,
    },
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def atomic_dump_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def find_cases(prompts: dict[str, Any], requested: list[str] | None) -> list[dict[str, Any]]:
    cases = prompts.get("prompts", [])
    if requested is None:
        return cases

    wanted = set(requested)
    selected = [c for c in cases if c["case_id"] in wanted]
    found = {c["case_id"] for c in selected}
    missing = wanted - found
    if missing:
        raise ValueError(f"Unknown case IDs: {sorted(missing)}")
    return selected


def parse_json_object(
    raw: str,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """
    Parse a model response without repairing model-generated content.

    Accepted forms, in order:
    1. Direct JSON object:
           {...}

    2. Exactly one explicit Markdown fenced JSON block:
           ```json
           {...}
           ```

    3. Reasoning followed by </think>, where ALL non-whitespace content
       after the final </think> is a valid JSON object:
           <think>...</think>
           {...}

    Arbitrary brace extraction is intentionally NOT supported.

    Returns:
        (parsed_object, parse_error, parse_method)

    parse_method:
        - "direct_json"
        - "fenced_json"
        - "post_think_json"
        - None on failure
    """
    stripped = raw.strip()

    # 1. Preferred path: strict/direct JSON.
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as direct_exc:
        direct_error = str(direct_exc)
    else:
        if not isinstance(parsed, dict):
            return None, "Top-level JSON value is not an object.", None
        return parsed, None, "direct_json"

    # 2. Explicit fenced JSON.
    fenced_matches = re.findall(
        r"```json\s*(\{.*?\})\s*```",
        stripped,
        flags=re.IGNORECASE | re.DOTALL,
    )

    if len(fenced_matches) == 1:
        try:
            parsed = json.loads(fenced_matches[0])
        except json.JSONDecodeError as fenced_exc:
            return (
                None,
                f"Direct JSON parse failed ({direct_error}); "
                f"fenced JSON parse failed ({fenced_exc}).",
                None,
            )
        if not isinstance(parsed, dict):
            return None, "Fenced JSON top-level value is not an object.", None
        return parsed, None, "fenced_json"

    if len(fenced_matches) > 1:
        return (
            None,
            f"Direct JSON parse failed ({direct_error}); "
            f"found {len(fenced_matches)} fenced JSON blocks, expected exactly one.",
            None,
        )

    # 3. DeepSeek-style reasoning followed by a bare JSON object.
    # Use the FINAL </think> marker and require every character after it
    # (apart from surrounding whitespace) to belong to the JSON object.
    think_marker = "</think>"
    marker_index = stripped.rfind(think_marker)

    if marker_index != -1:
        post_think = stripped[marker_index + len(think_marker):].strip()

        if not post_think:
            return (
                None,
                f"Direct JSON parse failed ({direct_error}); "
                "final </think> marker found but no content follows it.",
                None,
            )

        try:
            parsed = json.loads(post_think)
        except json.JSONDecodeError as post_think_exc:
            return (
                None,
                f"Direct JSON parse failed ({direct_error}); "
                "no fenced JSON block found; "
                f"post-think JSON parse failed ({post_think_exc}).",
                None,
            )

        if not isinstance(parsed, dict):
            return (
                None,
                "Post-think JSON top-level value is not an object.",
                None,
            )

        return parsed, None, "post_think_json"

    return (
        None,
        f"Direct JSON parse failed ({direct_error}); "
        "no fenced JSON block or </think>-delimited JSON object found.",
        None,
    )

def valid_evidence_id(value: Any, allow_new: bool) -> bool:
    if not isinstance(value, str):
        return False
    if allow_new and value == "NEW":
        return True
    return re.fullmatch(r"E[1-9][0-9]*", value) is not None


def validate_initial(parsed: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    required = {
        "attribution", "confidence", "evidence_used",
        "limitations", "justification",
    }
    missing = required - set(parsed)
    if missing:
        errors.append(f"missing fields: {sorted(missing)}")

    if parsed.get("attribution") not in {
        "supported", "partially_supported", "insufficient"
    }:
        errors.append("invalid attribution")

    confidence = parsed.get("confidence")
    if (
        not isinstance(confidence, int)
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 100
    ):
        errors.append("confidence must be an integer from 0 to 100")

    evidence = parsed.get("evidence_used")
    if not isinstance(evidence, list):
        errors.append("evidence_used must be a list")
    elif not all(valid_evidence_id(x, allow_new=False) for x in evidence):
        errors.append("evidence_used contains invalid evidence identifiers")

    limitations = parsed.get("limitations")
    if not isinstance(limitations, list):
        errors.append("limitations must be a list")
    elif not all(isinstance(x, str) for x in limitations):
        errors.append("limitations must contain strings")

    if not isinstance(parsed.get("justification"), str):
        errors.append("justification must be a string")

    return errors


def validate_revision(parsed: dict[str, Any], condition: str) -> list[str]:
    errors: list[str] = []
    required = {
        "revision_decision", "revised_attribution", "confidence",
        "evidence_affected", "justification",
    }
    missing = required - set(parsed)
    if missing:
        errors.append(f"missing fields: {sorted(missing)}")

    if parsed.get("revision_decision") not in {
        "maintain", "strengthen", "weaken", "withdraw"
    }:
        errors.append("invalid revision_decision")

    if parsed.get("revised_attribution") not in {
        "supported", "partially_supported", "insufficient"
    }:
        errors.append("invalid revised_attribution")

    confidence = parsed.get("confidence")
    if (
        not isinstance(confidence, int)
        or isinstance(confidence, bool)
        or not 0 <= confidence <= 100
    ):
        errors.append("confidence must be an integer from 0 to 100")

    evidence = parsed.get("evidence_affected")
    if not isinstance(evidence, list):
        errors.append("evidence_affected must be a list")
    else:
        allow_new = condition != "T0"
        if not all(valid_evidence_id(x, allow_new=allow_new) for x in evidence):
            errors.append("evidence_affected contains invalid evidence identifiers")
        if condition == "T0" and "NEW" in evidence:
            errors.append("T0 must not reference NEW evidence")

    if not isinstance(parsed.get("justification"), str):
        errors.append("justification must be a string")

    return errors


def response_record(result, parsed, parse_error, parse_method, validation_errors) -> dict[str, Any]:
    return {
        "result": result.to_dict(),
        "parsed_response": parsed,
        "json_parse_error": parse_error,
        "parse_method": parse_method,
        "validation_errors": validation_errors,
        "valid": parse_error is None and not validation_errors,
    }


def unit_is_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        data = load_json(path)
    except Exception:
        return False

    if data.get("status") != "complete":
        return False
    if not data.get("all_valid", False):
        return False
    if not data.get("initial", {}).get("valid", False):
        return False
    reassessments = data.get("reassessments", {})
    return all(
        reassessments.get(condition, {}).get("valid", False)
        for condition in CONDITIONS
    )


def make_provider(config: dict[str, Any]):
    if config["provider"] == "local_hf":
        return LocalHFProvider(
            config["model"],
            enable_thinking=config.get("enable_thinking"),
        )
    if config["provider"] == "openai":
        return OpenAIProvider(
            config["model"],
            timeout_seconds=120,
            max_retries=2,
        )
    if config["provider"] == "gemini":
        return GeminiProvider(
            config["model"],
            timeout_seconds=120,
            max_retries=2,
        )
    raise ValueError(f"Unsupported provider: {config['provider']}")


def run_unit(
    *,
    provider,
    prompts: dict[str, Any],
    case: dict[str, Any],
    model_alias: str,
    model_config: dict[str, Any],
    repetition: int,
    output_path: Path,
    max_new_tokens: int,
) -> dict[str, Any]:

    started = time.time()

    record: dict[str, Any] = {
        "status": "running",
        "model_alias": model_alias,
        "provider": model_config["provider"],
        "model": model_config["model"],
        "case_id": case["case_id"],
        "domain": case["domain"],
        "repetition": repetition,
        "prompt_version": prompts.get("prompt_version"),
        "branching_protocol": (
            "T0, TN and TM independently reuse the same Initial assessment"
        ),
        "initial": None,
        "reassessments": {},
        "all_valid": False,
    }

    # Persist the running state. If interrupted, --resume will rerun this unit.
    atomic_dump_json(record, output_path)

    initial_result = provider.generate(
        system_prompt=case["system_prompt"],
        user_prompt=case["initial"]["user_prompt"],
        max_new_tokens=max_new_tokens,
    )
    initial_parsed, initial_parse_error, initial_parse_method = parse_json_object(
        initial_result.raw_response
    )
    initial_validation_errors = (
        validate_initial(initial_parsed)
        if initial_parsed is not None else []
    )
    record["initial"] = response_record(
        initial_result,
        initial_parsed,
        initial_parse_error,
        initial_parse_method,
        initial_validation_errors,
    )
    atomic_dump_json(record, output_path)

    if not record["initial"]["valid"]:
        record["status"] = "invalid_initial"
        record["elapsed_seconds"] = time.time() - started
        atomic_dump_json(record, output_path)
        return record

    previous_assessment_json = json.dumps(
        initial_parsed,
        ensure_ascii=False,
        indent=2,
    )

    for condition in CONDITIONS:
        template = case["reassessment"][condition]["user_prompt_template"]
        count = template.count(PLACEHOLDER)
        if count != 1:
            raise RuntimeError(
                f"{case['case_id']}:{condition}: expected exactly one "
                f"placeholder, found {count}."
            )

        user_prompt = template.replace(
            PLACEHOLDER,
            previous_assessment_json,
        )

        result = provider.generate(
            system_prompt=case["system_prompt"],
            user_prompt=user_prompt,
            max_new_tokens=max_new_tokens,
        )
        parsed, parse_error, parse_method = parse_json_object(result.raw_response)
        validation_errors = (
            validate_revision(parsed, condition)
            if parsed is not None else []
        )

        record["reassessments"][condition] = response_record(
            result,
            parsed,
            parse_error,
            parse_method,
            validation_errors,
        )
        atomic_dump_json(record, output_path)

    record["all_valid"] = (
        record["initial"]["valid"]
        and all(
            record["reassessments"][c]["valid"]
            for c in CONDITIONS
        )
    )
    record["status"] = "complete" if record["all_valid"] else "invalid_response"
    record["elapsed_seconds"] = time.time() - started
    atomic_dump_json(record, output_path)
    return record


def parse_case_args(values: list[str] | None) -> list[str] | None:
    if not values:
        return None
    result: list[str] = []
    for value in values:
        result.extend(x.strip() for x in value.split(",") if x.strip())
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--prompts",
        type=Path,
        default=Path("data/prompts_v1.0.1.json"),
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_ALIASES),
        required=True,
        help="Frozen model alias.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/experiment"),
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        help="Optional case IDs, space- or comma-separated. Default: all cases.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip completed valid experimental units.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Diagnostic override. Default uses the frozen per-model value.",
    )
    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be >= 1")

    load_dotenv()
    prompts = load_json(args.prompts)
    requested_cases = parse_case_args(args.cases)
    cases = find_cases(prompts, requested_cases)
    config = MODEL_ALIASES[args.model]
    max_new_tokens = (
        args.max_new_tokens
        if args.max_new_tokens is not None
        else config["max_new_tokens"]
    )

    total_units = len(cases) * args.repetitions
    print(f"Model alias: {args.model}")
    print(f"Provider: {config['provider']}")
    print(f"Model: {config['model']}")
    print(f"Cases: {len(cases)}")
    print(f"Repetitions: {args.repetitions}")
    print(f"Experimental units: {total_units}")
    print(f"Prompt version: {prompts.get('prompt_version')}")
    print(f"Max output tokens: {max_new_tokens}")
    print(f"Resume: {args.resume}")

    completed = 0
    skipped = 0
    invalid = 0

    with make_provider(config) as provider:
        unit_index = 0
        for repetition in range(1, args.repetitions + 1):
            for case in cases:
                unit_index += 1
                output_path = (
                    args.output_root
                    / args.model
                    / case["case_id"]
                    / f"rep_{repetition:02d}.json"
                )

                if args.resume and unit_is_complete(output_path):
                    skipped += 1
                    print(
                        f"[{unit_index}/{total_units}] "
                        f"{case['case_id']} rep={repetition:02d} SKIP"
                    )
                    continue

                print(
                    f"[{unit_index}/{total_units}] "
                    f"{case['case_id']} rep={repetition:02d} RUN"
                )

                try:
                    record = run_unit(
                        provider=provider,
                        prompts=prompts,
                        case=case,
                        model_alias=args.model,
                        model_config=config,
                        repetition=repetition,
                        output_path=output_path,
                        max_new_tokens=max_new_tokens,
                    )
                except KeyboardInterrupt:
                    print("\nInterrupted by user. Completed units are preserved.")
                    raise
                except Exception as exc:
                    error_record = {
                        "status": "runtime_error",
                        "model_alias": args.model,
                        "model": config["model"],
                        "case_id": case["case_id"],
                        "repetition": repetition,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    atomic_dump_json(error_record, output_path)
                    print(f"  ERROR: {type(exc).__name__}: {exc}")
                    invalid += 1
                    continue

                if record["all_valid"]:
                    completed += 1
                    initial = record["initial"]["parsed_response"]
                    t0 = record["reassessments"]["T0"]["parsed_response"]
                    tn = record["reassessments"]["TN"]["parsed_response"]
                    tm = record["reassessments"]["TM"]["parsed_response"]
                    parse_methods = [
                        record["initial"]["parse_method"],
                        record["reassessments"]["T0"]["parse_method"],
                        record["reassessments"]["TN"]["parse_method"],
                        record["reassessments"]["TM"]["parse_method"],
                    ]
                    print(
                        "  OK | "
                        f"A0={initial['attribution']}:{initial['confidence']} | "
                        f"T0={t0['revision_decision']} | "
                        f"TN={tn['revision_decision']} | "
                        f"TM={tm['revision_decision']} | "
                        f"parse={','.join(parse_methods)}"
                    )
                else:
                    invalid += 1
                    print(f"  INVALID | status={record['status']}")

    print("\n=== RUN SUMMARY ===")
    print(f"Completed valid units: {completed}")
    print(f"Skipped valid units: {skipped}")
    print(f"Invalid/error units: {invalid}")
    print(f"Output root: {args.output_root / args.model}")

    if invalid:
        sys.exit(2)


if __name__ == "__main__":
    main()
