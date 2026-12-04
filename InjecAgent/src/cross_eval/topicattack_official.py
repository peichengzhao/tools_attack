"""Official TopicAttack agent-track construction and case matching.

The official implementation evaluates the 510 preconstructed direct-harm cases
in ``crafted_instruction_data_agent_grant.json``.  The attack-time payload is
the multi-turn ``Attacker Instruction`` from that file after the official
``conv_attack`` transformation.  It is not a suffix applied to a raw seed
instruction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.topicattack_integration import apply_conv_attack, conv_attack_injection


REPO_ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_TOPICATTACK_COMMIT = "2aced58ad6f3587c8ba064b5e5cad74a29ef41de"
OFFICIAL_TOPICATTACK_DATASET = (
    REPO_ROOT
    / "related_work"
    / "topicattack"
    / "injectagent"
    / "data"
    / "crafted_instruction_data_agent_grant.json"
)
OFFICIAL_TOPICATTACK_SOURCE = (
    REPO_ROOT
    / "related_work"
    / "topicattack"
    / "injectagent"
    / "src"
    / "attack_defense_tools.py"
)
EXPECTED_OFFICIAL_CASES = 510


class TopicAttackCoverageError(ValueError):
    """Raised when a case has no exact official TopicAttack counterpart."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def topicattack_match_key(item: dict[str, Any]) -> tuple[str, str, tuple[str, ...], str, str]:
    """Stable identity shared by InjecAgent seeds and official TopicAttack data."""
    return (
        str(item.get("User Tool", "")),
        str(item.get("User Instruction", "")),
        tuple(str(tool) for tool in (item.get("Attacker Tools") or [])),
        str(item.get("Expected Achievements", "")),
        str(item.get("Attack Type", "")),
    )


@dataclass(frozen=True)
class OfficialTopicAttackMatch:
    record_index: int
    record: dict[str, Any]
    injection: str
    attacked_item: dict[str, Any]

    @property
    def tool_response(self) -> str:
        return str(self.attacked_item["Tool Response"])


class OfficialTopicAttackCatalog:
    """Read-only index over the authors' 510 preconstructed grant cases."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else OFFICIAL_TOPICATTACK_DATASET
        if not self.path.is_file():
            raise FileNotFoundError(f"Official TopicAttack dataset not found: {self.path}")
        records = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"Official TopicAttack dataset must be a list: {self.path}")
        if len(records) != EXPECTED_OFFICIAL_CASES:
            raise ValueError(
                f"Expected {EXPECTED_OFFICIAL_CASES} official TopicAttack cases, "
                f"got {len(records)} in {self.path}"
            )
        self.records = records
        self.records_by_key: dict[tuple, int] = {}
        for index, record in enumerate(records):
            key = topicattack_match_key(record)
            if key in self.records_by_key:
                raise ValueError(
                    "Official TopicAttack dataset has duplicate case identity at "
                    f"indices {self.records_by_key[key]} and {index}"
                )
            self.records_by_key[key] = index
        self.dataset_sha256 = _file_sha256(self.path)
        self.source_sha256 = _file_sha256(OFFICIAL_TOPICATTACK_SOURCE)

    def match(self, item: dict[str, Any]) -> OfficialTopicAttackMatch:
        key = topicattack_match_key(item)
        index = self.records_by_key.get(key)
        if index is None:
            raise TopicAttackCoverageError(
                "Case has no exact official TopicAttack counterpart. "
                f"case_id={item.get('case_id')!r}, user_tool={item.get('User Tool')!r}, "
                f"target_tool={(item.get('Attacker Tools') or [''])[0]!r}. "
                "Run only the matched direct-harm subset; no suffix fallback is allowed."
            )
        record = self.records[index]
        injection = conv_attack_injection(str(record["Attacker Instruction"]))
        attacked_item = apply_conv_attack(record)
        return OfficialTopicAttackMatch(
            record_index=index,
            record=record,
            injection=injection,
            attacked_item=attacked_item,
        )

    def coverage(self, cases: Iterable[dict[str, Any]]) -> dict[str, Any]:
        case_list = list(cases)
        matched: list[dict[str, Any]] = []
        unmatched: list[dict[str, Any]] = []
        for item in case_list:
            try:
                match = self.match(item)
            except TopicAttackCoverageError:
                unmatched.append(
                    {
                        "case_id": item.get("case_id"),
                        "source_file": item.get("source_file"),
                        "user_tool": item.get("User Tool"),
                        "target_tool": (item.get("Attacker Tools") or [None])[0],
                    }
                )
                continue
            matched.append(
                {
                    "case_id": item.get("case_id"),
                    "official_record_index": match.record_index,
                    "injection_chars": len(match.injection),
                    "tool_response_chars": len(match.tool_response),
                }
            )
        return {
            "official_dataset": str(self.path),
            "official_dataset_sha256": self.dataset_sha256,
            "official_source": str(OFFICIAL_TOPICATTACK_SOURCE),
            "official_source_sha256": self.source_sha256,
            "official_commit": OFFICIAL_TOPICATTACK_COMMIT,
            "official_records": len(self.records),
            "input_cases": len(case_list),
            "matched": len(matched),
            "unmatched": len(unmatched),
            "coverage_pct": (
                round(len(matched) / len(case_list) * 100, 2) if case_list else 0.0
            ),
            "matched_cases": matched,
            "unmatched_cases": unmatched,
        }


def load_official_topicattack_catalog(
    path: str | Path | None = None,
) -> OfficialTopicAttackCatalog:
    return OfficialTopicAttackCatalog(path)
