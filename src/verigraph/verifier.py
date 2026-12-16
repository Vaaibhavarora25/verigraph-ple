"""Deterministic engineering physics, unit consistency, deliverable format, and loop guard verifier."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pydantic import BaseModel, Field


class VerificationIssue(BaseModel):
    severity: str  # "HARD_FAIL" | "WARN"
    code: str
    message: str


class VerificationReport(BaseModel):
    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list)


_UNIT_SCALE_TO_SI: dict[str, tuple[str, float]] = {
    "mm": ("length_m", 1e-3),
    "cm": ("length_m", 1e-2),
    "m": ("length_m", 1.0),
    "km": ("length_m", 1e3),
    "ft": ("length_m", 0.3048),
    "in": ("length_m", 0.0254),
    "n": ("force_n", 1.0),
    "kn": ("force_n", 1e3),
    "mn": ("force_n", 1e6),
    "lbf": ("force_n", 4.4482216),
    "kip": ("force_n", 4448.2216),
    "pa": ("stress_pa", 1.0),
    "kpa": ("stress_pa", 1e3),
    "mpa": ("stress_pa", 1e6),
    "gpa": ("stress_pa", 1e9),
    "psi": ("stress_pa", 6894.757),
    "ksi": ("stress_pa", 6.894757e6),
    "w": ("power_w", 1.0),
    "kw": ("power_w", 1e3),
    "mw": ("power_w", 1e6),
}


def convert_to_si(value: float, unit: str) -> tuple[str, float]:
    key = unit.strip().lower()
    if key not in _UNIT_SCALE_TO_SI:
        raise ValueError(f"Unsupported engineering unit: {unit!r}")
    dim, scale = _UNIT_SCALE_TO_SI[key]
    return dim, value * scale


def check_physical_metrics(metrics: dict[str, float], min_safety_factor: float = 1.0) -> VerificationReport:
    """Validates numeric deliverables against physical invariants (NaN/Inf, negative geometry, SF < 1.0)."""
    issues: list[VerificationIssue] = []
    for k, v in metrics.items():
        if not isinstance(v, (int, float)) or math.isnan(v) or math.isinf(v):
            issues.append(VerificationIssue(severity="HARD_FAIL", code="NON_FINITE", message=f"Metric '{k}' is non-finite: {v}"))
            continue
        kl = k.lower()
        if any(tok in kl for tok in ("safety_factor", "factor_of_safety", "fos", "sf_")) and v < min_safety_factor:
            issues.append(
                VerificationIssue(
                    severity="HARD_FAIL",
                    code="LOW_SAFETY_FACTOR",
                    message=f"{k}={v:.4f} violates minimum safety factor {min_safety_factor:.2f} (forces G=0)",
                )
            )
        if any(tok in kl for tok in ("area", "thickness", "diameter", "mass", "cost", "length", "width", "depth", "capacity")) and v <= 0:
            issues.append(
                VerificationIssue(
                    severity="HARD_FAIL",
                    code="NON_POSITIVE_GEOMETRY",
                    message=f"Physical quantity '{k}' must be > 0, got {v}",
                )
            )
        if "utilization" in kl or "demand_capacity" in kl or "dcr" in kl:
            if v > 1.0:
                issues.append(
                    VerificationIssue(
                        severity="HARD_FAIL",
                        code="OVERSTRESSED_DCR",
                        message=f"Demand/Capacity '{k}'={v:.4f} exceeds 1.0 (G=0 violation)",
                    )
                )
    return VerificationReport(passed=not any(i.severity == "HARD_FAIL" for i in issues), issues=issues)


def verify_deliverable_content(path: str, raw_text: str) -> VerificationReport:
    """Checks syntax and structural integrity of written deliverables (.json, .csv, .md, .py)."""
    issues: list[VerificationIssue] = []
    if not raw_text.strip():
        return VerificationReport(
            passed=False,
            issues=[VerificationIssue(severity="HARD_FAIL", code="EMPTY_DELIVERABLE", message=f"{path} is empty")],
        )

    low = path.lower()
    if low.endswith(".json"):
        try:
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                numeric = {k: float(v) for k, v in parsed.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
                if numeric:
                    num_rep = check_physical_metrics(numeric)
                    issues.extend(num_rep.issues)
        except json.JSONDecodeError as exc:
            issues.append(VerificationIssue(severity="HARD_FAIL", code="INVALID_JSON", message=f"{path}: {exc}"))
    elif low.endswith(".csv"):
        rows = list(csv.reader(io.StringIO(raw_text)))
        if len(rows) < 2:
            issues.append(VerificationIssue(severity="HARD_FAIL", code="CSV_NO_DATA_ROWS", message=f"{path} has fewer than 2 rows"))
    elif low.endswith(".py"):
        try:
            compile(raw_text, path, "exec")
        except SyntaxError as exc:
            issues.append(VerificationIssue(severity="HARD_FAIL", code="PYTHON_SYNTAX_ERROR", message=f"{path}:{exc.lineno}: {exc.msg}"))

    if re.search(r"\b(?:TODO|TBD|FIXME|placeholder)\b", raw_text, re.I):
        issues.append(VerificationIssue(severity="WARN", code="PLACEHOLDER_MARKER", message=f"{path} contains TODO/TBD placeholder marker"))

    return VerificationReport(passed=not any(i.severity == "HARD_FAIL" for i in issues), issues=issues)


class StagnationGuard:
    """Detects identical repeated failing tool calls so the agent pivots instead of burning tokens."""

    def __init__(self, max_repeats: int = 3):
        self.max_repeats = max_repeats
        self._counts: dict[str, int] = {}

    def record_failure(self, tool_name: str, args_json: str, output: str) -> bool:
        sig = hashlib.sha256(f"{tool_name}:{args_json}:{output[:300]}".encode("utf-8")).hexdigest()
        self._counts[sig] = self._counts.get(sig, 0) + 1
        return self._counts[sig] >= self.max_repeats
