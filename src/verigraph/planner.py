"""Constraint-first engineering domain classifier and DAG task spec extractor."""

from __future__ import annotations

from enum import Enum
import re
from pydantic import BaseModel, Field


class EngineeringDomain(str, Enum):
    STRUCTURAL = "structural"
    CIVIL = "civil"
    ELECTRICAL = "electrical"
    MECHANICAL = "mechanical"
    GENERAL = "general"


class TaskSpec(BaseModel):
    domain: EngineeringDomain
    hard_constraints: list[str] = Field(default_factory=list)
    soft_constraints: list[str] = Field(default_factory=list)
    objectives: list[str] = Field(default_factory=list)
    deliverable_paths: list[str] = Field(default_factory=list)
    requires_mcp: bool = False


_DOMAIN_KEYWORDS: dict[EngineeringDomain, tuple[str, ...]] = {
    EngineeringDomain.STRUCTURAL: ("seismic", "beam", "column", "truss", "moment", "shear", "aisc", "asce 7", "aci 318", "rebar", "deflection", "kip", "mpa"),
    EngineeringDomain.CIVIL: ("foundation", "bearing capacity", "settlement", "grading", "drainage", "stormwater", "retaining wall", "excavation", "geotech", "culvert", "site layout"),
    EngineeringDomain.ELECTRICAL: ("ampacity", "nec", "transformer", "short circuit", "busbar", "breaker", "voltage drop", "load calculation", "kva", "kv", "switchgear", "feeder", "harmonics"),
    EngineeringDomain.MECHANICAL: ("hvac", "cfm", "btu", "ashrae", "chiller", "piping", "pump head", "reynolds", "pressure drop", "mep", "thermal", "boiler", "tank", "enthalpy"),
}

_HARD_CLAUSE_RE = re.compile(
    r"([^\n]*(?:\bmust not\b|\bmust\b|\bshall\b|\bfactor of safety\b|\bminimum\b|\bmaximum\b|\bnot exceed\b|\bat least\b|\bcode limit\b|\bcannot exceed\b)[^\n]*)",
    re.I,
)
_OBJ_CLAUSE_RE = re.compile(
    r"([^\n]*(?:\bminimiz\w*\b|\bmaximiz\w*\b|\boptimiz\w*\b|\blowest cost\b|\blightest\b|\bmost efficient\b)[^\n]*)",
    re.I,
)
_PATH_RE = re.compile(r"((?:/app/)?[A-Za-z0-9_./-]+\.(?:md|txt|csv|json|yaml|yml|py|docx|xlsx|pptx|pdf|ifc|step))", re.I)


def classify_domain(instruction: str) -> EngineeringDomain:
    low = instruction.lower()
    scores: dict[EngineeringDomain, int] = {d: 0 for d in _DOMAIN_KEYWORDS}
    for domain, kws in _DOMAIN_KEYWORDS.items():
        scores[domain] = sum(1 for kw in kws if kw in low)
    best_domain, best_score = max(scores.items(), key=lambda item: item[1])
    return best_domain if best_score > 0 else EngineeringDomain.GENERAL


def extract_task_spec(instruction: str, workdir: str = "/app", mcp_count: int = 0) -> TaskSpec:
    """Extracts domain, hard safety constraints (G), optimization objectives (O), and deliverable paths."""
    domain = classify_domain(instruction)
    hard = [m.strip() for m in _HARD_CLAUSE_RE.findall(instruction) if len(m.strip()) > 12][:12]
    objectives = [m.strip() for m in _OBJ_CLAUSE_RE.findall(instruction) if len(m.strip()) > 10][:8]

    raw_paths = _PATH_RE.findall(instruction)
    deliverables: list[str] = []
    seen = set()
    for p in raw_paths:
        norm = p if p.startswith("/") else f"{workdir.rstrip('/')}/{p.lstrip('./')}"
        if norm not in seen:
            seen.add(norm)
            deliverables.append(norm)

    soft: list[str] = []
    for line in instruction.splitlines():
        s = line.strip()
        if s.startswith(("-", "*")) and len(s) > 10 and s not in hard:
            soft.append(s.lstrip("-* ").strip())
        if len(soft) >= 10:
            break

    return TaskSpec(
        domain=domain,
        hard_constraints=hard,
        soft_constraints=soft,
        objectives=objectives,
        deliverable_paths=deliverables,
        requires_mcp=mcp_count > 0,
    )


def format_spec_brief(spec: TaskSpec) -> str:
    lines = [
        f"Detected Domain: {spec.domain.value}",
        f"MCP Servers Present: {spec.requires_mcp}",
        "Critical Scoring Reminder: s = 0.4*p + 0.6*G*O' -> ANY hard constraint violation forces G=0 and caps score at 0.40.",
        "Hard Safety/Feasibility Constraints (G):",
    ]
    if spec.hard_constraints:
        lines.extend(f"  - {c}" for c in spec.hard_constraints)
    else:
        lines.append("  - Extract all safety factors, code bounds, and feasibility limits from files before solving.")
    lines.append("Optimization Objectives (O):")
    if spec.objectives:
        lines.extend(f"  - {o}" for o in spec.objectives)
    else:
        lines.append("  - Meet all constraints first, then optimize cost/mass/efficiency cleanly.")
    lines.append("Expected Deliverable Paths:")
    if spec.deliverable_paths:
        lines.extend(f"  - {p}" for p in spec.deliverable_paths)
    else:
        lines.append("  - Inspect prompt/workdir for exact required filenames and grader-readable formats (.md/.csv/.json/.pdf/.docx/.xlsx).")
    return "\n".join(lines)
