"""
Agentic Extraction -- multi-pass, self-correcting extraction pipeline.

Flow: extract -> validate -> retry (failed fields) -> cross-check -> merge
Each step is recorded in an AgentTrace for full auditability.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from llm.ollama import ask, extract_json
from extraction.invoice_extractor import (
    deterministic,
    extract_with_nemotron,
    merge,
    normalize_name,
    to_float,
    SCHEMA,
)
from context_engineering import DEFAULT_CONTEXT, prompt_context


# ---------------------------------------------------------------------------
# Validation rules
# ---------------------------------------------------------------------------

@dataclass
class ValidationRule:
    field: str
    rule_type: str  # "required" | "range" | "pattern" | "choices"
    params: Optional[Dict[str, Any]] = None

    def check(self, value) -> bool:
        if self.rule_type == "required":
            return value is not None and value != ""
        if self.rule_type == "range":
            if value is None:
                return True  # range only validates present values
            try:
                v = float(value)
                lo = self.params.get("min", float("-inf"))
                hi = self.params.get("max", float("inf"))
                return lo <= v <= hi
            except (TypeError, ValueError):
                return False
        if self.rule_type == "pattern":
            if value is None:
                return True
            pat = self.params.get("pattern", "")
            return bool(re.search(pat, str(value)))
        if self.rule_type == "choices":
            if value is None:
                return True
            return str(value).lower().strip() in [
                str(v).lower().strip() for v in self.params.get("values", [])
            ]
        return True


# ---------------------------------------------------------------------------
# Trace
# ---------------------------------------------------------------------------

@dataclass
class TraceStep:
    name: str
    duration_ms: float
    detail: str
    ok: bool = True


@dataclass
class AgentTrace:
    steps: List[TraceStep] = field(default_factory=list)

    def add(self, name: str, duration_ms: float, detail: str, ok: bool = True):
        self.steps.append(TraceStep(name, duration_ms, detail, ok))

    @property
    def total_passes(self):
        return len(self.steps)

    @property
    def retries(self):
        return sum(1 for s in self.steps if s.name == "retry")

    def summary(self) -> str:
        lines = [
            f"Agent trace: {self.total_passes} passes, "
            f"{self.retries} retries, "
            f"confidence={self.steps[-1].detail.split('confidence:')[-1].strip() if self.steps else '?'}"
        ]
        for i, s in enumerate(self.steps, 1):
            mark = "+" if s.ok else "x"
            lines.append(f"  {mark} Step {i}: {s.name} ({s.duration_ms:.0f}ms) {s.detail}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Agentic result
# ---------------------------------------------------------------------------

@dataclass
class AgenticResult:
    data: Dict[str, Any]
    confidence: float
    strategy_used: str
    warnings: List[str]
    trace: AgentTrace

    def to_json(self, indent=2):
        return json.dumps(self.data, indent=indent, ensure_ascii=False)

    def __repr__(self):
        return (
            f"AgenticResult(confidence={self.confidence:.2f}, "
            f"strategy='{self.strategy_used}', warnings={len(self.warnings)})"
        )


# ---------------------------------------------------------------------------
# Default validation rules for invoice template
# ---------------------------------------------------------------------------

INVOICE_RULES = [
    ValidationRule("invoice_number", "required"),
    ValidationRule("vendor", "required"),
    ValidationRule("customer", "required"),
    ValidationRule("balance_due", "required"),
    ValidationRule("balance_due", "range", {"min": 0, "max": 10_000_000}),
    ValidationRule("total", "range", {"min": 0, "max": 10_000_000}),
    ValidationRule("tax", "range", {"min": 0, "max": 10_000_000}),
]

TEMPLATE_RULES = {
    "invoice": INVOICE_RULES,
}


# ---------------------------------------------------------------------------
# Extraction Agent
# ---------------------------------------------------------------------------

class ExtractionAgent:
    """Multi-pass, self-correcting extraction agent.

    Pipeline:
        1. Extract  -- deterministic + LLM (RAG extraction)
        2. Validate -- check fields against rules
        3. Retry    -- re-extract only failed fields (up to max_retries)
        4. Cross-check -- LLM verifies extracted data against source
        5. Merge    -- combine all passes, compute confidence
    """

    def __init__(
        self,
        model: str = "nemotron-mini:latest",
        max_retries: int = 2,
        cross_check: bool = True,
        validation_rules: Optional[List[ValidationRule]] = None,
        context: Optional[Dict] = None,
    ):
        self.model = model
        self.max_retries = max_retries
        self.cross_check_enabled = cross_check
        self.custom_rules = validation_rules
        self.context = context or DEFAULT_CONTEXT
        self.trace = AgentTrace()

    def extract(
        self,
        text: str,
        template: Optional[str] = None,
        schema: Optional[Dict] = None,
        filename: str = "document",
    ) -> AgenticResult:
        """Run the full agentic extraction pipeline."""
        self.trace = AgentTrace()
        warnings = []

        rules = self.custom_rules or TEMPLATE_RULES.get(template, INVOICE_RULES)
        target_schema = schema or SCHEMA

        # -- Step 1: Extract --
        t0 = time.time()
        det = deterministic(text)
        try:
            llm_result = extract_with_nemotron(text, self.model, self.context)
            result = merge(det, llm_result)
            field_count = sum(1 for v in result.values() if v is not None and v != "")
            self.trace.add(
                "extract",
                (time.time() - t0) * 1000,
                f"RAG extraction: {field_count} fields",
            )
        except Exception as exc:
            result = det
            warnings.append(f"LLM extraction failed: {exc}")
            self.trace.add(
                "extract",
                (time.time() - t0) * 1000,
                f"Deterministic fallback: {exc}",
                ok=False,
            )

        # -- Step 2: Validate --
        t0 = time.time()
        failed = self._validate(result, rules)
        self.trace.add(
            "validate",
            (time.time() - t0) * 1000,
            f"{len(failed)} fields failed validation"
            if failed
            else "All fields passed",
        )

        # -- Step 3: Retry failed fields --
        retry_count = 0
        while failed and retry_count < self.max_retries:
            retry_count += 1
            t0 = time.time()
            fixed = self._retry_fields(text, result, failed)
            result = merge(result, fixed)
            new_failed = self._validate(result, rules)
            fixed_count = len(failed) - len(new_failed)
            self.trace.add(
                "retry",
                (time.time() - t0) * 1000,
                f"Attempt {retry_count}: retried {len(failed)}, fixed {fixed_count}",
            )
            if not new_failed:
                break
            failed = new_failed

        if failed:
            warnings.extend(f"Field '{f}' still invalid after retries" for f in failed)

        # -- Step 4: Cross-check --
        if self.cross_check_enabled:
            t0 = time.time()
            try:
                corrections = self._cross_check(text, result)
                if corrections:
                    result = merge(result, corrections)
                    warnings.append(
                        f"Cross-check corrected {len(corrections)} field(s)"
                    )
                self.trace.add(
                    "cross_check",
                    (time.time() - t0) * 1000,
                    "Cross-checked extraction",
                )
            except Exception as exc:
                warnings.append(f"Cross-check failed: {exc}")
                self.trace.add(
                    "cross_check",
                    (time.time() - t0) * 1000,
                    f"Cross-check error: {exc}",
                    ok=False,
                )

        # -- Step 5: Merge and score --
        t0 = time.time()
        confidence = self._confidence(result, target_schema, rules)
        self.trace.add(
            "merge",
            (time.time() - t0) * 1000,
            f"Final confidence: {confidence:.2f}",
        )

        # Clean output -- remove internal fields
        output = {k: v for k, v in result.items() if k in target_schema}

        return AgenticResult(
            data=output,
            confidence=confidence,
            strategy_used="agentic",
            warnings=warnings,
            trace=self.trace,
        )

    # ---- internal steps ----

    def _validate(self, data: Dict, rules: List[ValidationRule]) -> List[str]:
        """Return list of field names that failed validation."""
        failed = []
        for rule in rules:
            if not rule.check(data.get(rule.field)):
                if rule.field not in failed:
                    failed.append(rule.field)
        return failed

    def _retry_fields(
        self, text: str, current: Dict, failed_fields: List[str]
    ) -> Dict:
        """Re-extract only the failed fields with a targeted prompt."""
        fields_desc = ", ".join(failed_fields)
        prompt = f"""The following fields could not be extracted or failed validation: {fields_desc}

Re-read the document carefully and extract ONLY these fields.
Return JSON with only these keys: {json.dumps(failed_fields)}

DOCUMENT:
{text[:20000]}
"""
        raw = ask(
            prompt,
            system="Extract exact values from the document. Never invent missing data.",
            model=self.model,
            temperature=0,
        )
        try:
            data = extract_json(raw)
            out = {}
            for f in failed_fields:
                if f in data and data[f] is not None:
                    if f in ["subtotal", "tax", "total", "balance_due"]:
                        out[f] = to_float(data[f])
                    else:
                        out[f] = normalize_name(data[f])
            return out
        except Exception:
            return {}

    def _cross_check(self, text: str, result: Dict) -> Optional[Dict]:
        """LLM verifies the extracted data against the source text."""
        prompt = f"""Verify this extraction against the source document.
If any value is WRONG, return a JSON object with ONLY the corrected fields.
If everything is correct, return an empty JSON object {{}}.

EXTRACTED DATA:
{json.dumps({k: v for k, v in result.items() if k in SCHEMA}, indent=2)}

SOURCE DOCUMENT:
{text[:20000]}
"""
        raw = ask(
            prompt,
            system="You are a document verification agent. Only flag values that are clearly wrong in the source text.",
            model=self.model,
            temperature=0,
        )
        try:
            corrections = extract_json(raw)
            if not corrections:
                return None
            out = {}
            for k, v in corrections.items():
                if k in SCHEMA and v is not None:
                    if k in ["subtotal", "tax", "total", "balance_due"]:
                        out[k] = to_float(v)
                    else:
                        out[k] = normalize_name(v)
            return out if out else None
        except Exception:
            return None

    def _confidence(
        self, data: Dict, schema: Dict, rules: List[ValidationRule]
    ) -> float:
        """Compute extraction confidence from completeness and validation."""
        schema_keys = list(schema.keys())
        if not schema_keys:
            return 0.0
        filled = sum(
            1 for k in schema_keys if data.get(k) is not None and data.get(k) != ""
        )
        completeness = filled / len(schema_keys)

        # Validation pass rate
        total_rules = len(rules) or 1
        passed = sum(1 for r in rules if r.check(data.get(r.field)))
        validity = passed / total_rules

        return round(completeness * 0.6 + validity * 0.4, 2)
