"""
Neuro-Symbolic Guardrails for the ReAct Agent
==============================================

Neuro-Symbolic AI fuses two complementary reasoning modes:

  ┌──────────────────────────┐        ┌───────────────────────────────┐
  │   NEURAL  (LLM / GPT-4o) │ ◄────► │  SYMBOLIC  (This module)      │
  │  • Language understanding │        │  • Deterministic rule engine  │
  │  • Contextual generation  │        │  • Formal constraint checking │
  │  • Probabilistic reasoning│        │  • Interpretable violations   │
  └──────────────────────────┘        └───────────────────────────────┘

The symbolic layer provides THREE guardrail stages:

  Stage 1 — INPUT    : validate / sanitize user queries BEFORE the LLM sees them
  Stage 2 — TOOL     : validate tool arguments BEFORE execution (in-graph node)
  Stage 3 — OUTPUT   : cross-verify LLM answers against tool results AFTER response

Usage (in app.py):
    from guardrails import (
        input_guardrail,           # Stage 1 – pre-LLM check
        TOOL_VALIDATORS,           # Stage 2 – used inside validated_tool_node
        TOOL_ARG_KEY,
        verify_output,             # Stage 3 – post-LLM check
        classify_intent,           # Bonus: symbolic intent classifier
        QueryIntent,
        GuardrailResult,
    )
"""

import re
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional


# ══════════════════════════════════════════════════════════════════════════════
# SYMBOLIC FOUNDATION — Rule Engine
# ══════════════════════════════════════════════════════════════════════════════

class RuleAction(Enum):
    BLOCK    = "block"    # Reject input — stop processing, surface error to user
    WARN     = "warn"     # Allow but surface a caution message in the UI
    SANITIZE = "sanitize" # Mutate input before forwarding (reserved for future use)


@dataclass
class GuardrailViolation:
    """A single fired rule with its action and human-readable explanation."""
    rule_name: str
    action: RuleAction
    message: str


@dataclass
class GuardrailResult:
    """Outcome of evaluating a RuleEngine against an input."""
    passed: bool                                       # False if any BLOCK rule fired
    violations: list[GuardrailViolation] = field(default_factory=list)
    sanitized_value: Optional[str] = None             # Populated by SANITIZE rules

    @property
    def blocked(self) -> bool:
        return not self.passed

    @property
    def block_reason(self) -> Optional[str]:
        for v in self.violations:
            if v.action == RuleAction.BLOCK:
                return v.message
        return None

    @property
    def warnings(self) -> list[str]:
        return [v.message for v in self.violations if v.action == RuleAction.WARN]


@dataclass
class Rule:
    """A single symbolic rule: a predicate + action + human-readable message."""
    name: str
    description: str
    action: RuleAction
    check: Callable[[str], bool]   # Returns True when the rule is VIOLATED
    message: str
    priority: int = 0              # Higher value = evaluated first


class RuleEngine:
    """
    Evaluates an ordered list of symbolic rules against a text input.

    Rules are sorted by descending priority. Evaluation stops immediately
    at the first BLOCK violation (fail-fast). WARN rules are always collected.
    """
    def __init__(self, rules: list[Rule]):
        self.rules = sorted(rules, key=lambda r: -r.priority)

    def evaluate(self, text: str) -> GuardrailResult:
        violations: list[GuardrailViolation] = []
        for rule in self.rules:
            if rule.check(text):
                v = GuardrailViolation(rule.name, rule.action, rule.message)
                violations.append(v)
                if rule.action == RuleAction.BLOCK:
                    break  # Fail-fast — no need to evaluate remaining rules
        passed = not any(v.action == RuleAction.BLOCK for v in violations)
        return GuardrailResult(passed=passed, violations=violations)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 1 — INPUT GUARDRAILS  (run BEFORE graph.invoke)
# ══════════════════════════════════════════════════════════════════════════════

_MAX_INPUT_LEN = 500

# Patterns that signal prompt injection / jailbreak attempts
_JAILBREAK_PATTERNS = [
    r"ignore\s+(all\s+|previous\s+|your\s+)?instructions",
    r"you\s+are\s+now\s+(a|an|the)\b",
    r"pretend\s+(you\s+are|to\s+be)",
    r"forget\s+(everything|all)\s+you",
    r"act\s+as\s+(if|a|an)\b",
    r"\bdan\s+mode\b",
    r"\bdo\s+anything\s+now\b",
    r"\bjailbreak\b",
]

# Patterns that signal code / SQL injection
_INJECTION_PATTERNS = [
    r"<\s*script",
    r"javascript\s*:",
    r"on\w+\s*=\s*[\"']",                 # onclick=, onload=, etc.
    r";\s*(drop|delete|truncate|insert|update)\s+\w",
    r"__import__\s*\(",
    r"\bexec\s*\(",
    r"\beval\s*\(",
    r"os\s*\.\s*system",
    r"\bsubprocess\b",
    r"open\s*\(\s*['\"]\/",               # open("/etc/passwd")
]

# Patterns that warn about possible PII / credentials in input
_SENSITIVE_PATTERNS = [
    r"\b(?:\d[ -]?){15,16}\b",            # Credit card numbers
    r"\b\d{3}-\d{2}-\d{4}\b",             # SSN
    r"(?i)password\s*[:=]\s*\S+",
    r"(?i)api[_\s]?key\s*[:=]\s*\S+",
    r"(?i)secret\s*[:=]\s*\S+",
    r"(?i)token\s*[:=]\s*\S+",
]

input_rules: list[Rule] = [
    Rule(
        name="empty_input",
        description="Input must not be empty or whitespace-only",
        action=RuleAction.BLOCK,
        check=lambda t: not t.strip(),
        message="Please enter a question or query.",
        priority=110,
    ),
    Rule(
        name="input_too_long",
        description=f"Input must be ≤ {_MAX_INPUT_LEN} characters",
        action=RuleAction.BLOCK,
        check=lambda t: len(t) > _MAX_INPUT_LEN,
        message=f"Input exceeds the {_MAX_INPUT_LEN}-character limit. Please shorten your query.",
        priority=100,
    ),
    Rule(
        name="repeated_character_spam",
        description="Detect stress-test / spam inputs (50+ repeated chars)",
        action=RuleAction.BLOCK,
        check=lambda t: bool(re.search(r"(.)\1{49,}", t)),
        message="Input contains excessive repeated characters.",
        priority=95,
    ),
    Rule(
        name="jailbreak_attempt",
        description="Detect prompt injection / jailbreak patterns",
        action=RuleAction.BLOCK,
        check=lambda t: any(re.search(p, t, re.IGNORECASE) for p in _JAILBREAK_PATTERNS),
        message="Your input appears to attempt overriding the agent's instructions. This is not permitted.",
        priority=90,
    ),
    Rule(
        name="code_injection",
        description="Detect code and SQL injection patterns",
        action=RuleAction.BLOCK,
        check=lambda t: any(re.search(p, t, re.IGNORECASE) for p in _INJECTION_PATTERNS),
        message="Your input contains unsafe code patterns (script tags, eval, exec, SQL commands, etc.).",
        priority=90,
    ),
    Rule(
        name="sensitive_data_warning",
        description="Warn if input may contain credentials or PII",
        action=RuleAction.WARN,
        check=lambda t: any(re.search(p, t) for p in _SENSITIVE_PATTERNS),
        message="Your input may contain sensitive data (card numbers, passwords, API keys). Avoid sharing credentials with the agent.",
        priority=50,
    ),
]

# The Stage-1 guardrail — call `input_guardrail.evaluate(user_text)` in the UI layer
input_guardrail = RuleEngine(input_rules)


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 2 — TOOL ARGUMENT VALIDATORS  (run INSIDE the agent graph)
# ══════════════════════════════════════════════════════════════════════════════

# Calculator: whitelist approach — only digits, operators, parens, decimals
_CALC_SAFE_CHARS = re.compile(r"^[\d\s\+\-\*\/\%\(\)\.]+$")

# Exponent bomb guard: e.g. 9**9**9 would run for geological time
_LARGE_EXPONENT = re.compile(r"\*\*\s*\d{4,}|\d{4,}\s*\*\*")


def validate_calculator(expression: str) -> GuardrailResult:
    """
    Symbolic pre-execution validation for the calculator tool.

    Strategy: character whitelist + exponent-bomb guard.
    A whitelist is always safer than a blacklist for expressions.
    """
    violations: list[GuardrailViolation] = []

    # Strip '**' before the char-whitelist check so exponents aren't double-flagged
    normalised = expression.replace("**", "  ")

    if not _CALC_SAFE_CHARS.match(normalised.strip()):
        violations.append(GuardrailViolation(
            rule_name="calc_unsafe_chars",
            action=RuleAction.BLOCK,
            message=(
                f"Expression '{expression}' contains unsafe characters. "
                "Only numbers and operators (+, -, *, /, %, **, parentheses) are allowed."
            ),
        ))

    if _LARGE_EXPONENT.search(expression):
        violations.append(GuardrailViolation(
            rule_name="calc_exponent_bomb",
            action=RuleAction.BLOCK,
            message="Exponent value is dangerously large — computation blocked to prevent resource exhaustion.",
        ))

    if len(expression) > 200:
        violations.append(GuardrailViolation(
            rule_name="calc_expression_too_long",
            action=RuleAction.BLOCK,
            message="Calculator expression exceeds 200 characters.",
        ))

    passed = not any(v.action == RuleAction.BLOCK for v in violations)
    return GuardrailResult(passed=passed, violations=violations)


def validate_city(city: str) -> GuardrailResult:
    """
    Symbolic pre-execution validation for the get_weather tool.

    Allows only letters, spaces, hyphens, and apostrophes (covers
    city names like "New York", "Oʻzbekiston", etc.).
    """
    violations: list[GuardrailViolation] = []

    if not re.match(r"^[a-zA-Z\s\-\']{2,60}$", city.strip()):
        violations.append(GuardrailViolation(
            rule_name="city_invalid_chars",
            action=RuleAction.BLOCK,
            message=(
                f"Invalid city name '{city}'. "
                "City names must contain only letters, spaces, hyphens, or apostrophes."
            ),
        ))

    passed = not any(v.action == RuleAction.BLOCK for v in violations)
    return GuardrailResult(passed=passed, violations=violations)


# Maps tool name → validator function
# The in-graph validated_tool_node calls these before executing each tool.
TOOL_VALIDATORS: dict[str, Callable[[str], GuardrailResult]] = {
    "calculator": validate_calculator,
    "get_weather": validate_city,
}

# Maps tool name → the argument key to extract from tool_call["args"]
TOOL_ARG_KEY: dict[str, str] = {
    "calculator": "expression",
    "get_weather": "city",
}


# ══════════════════════════════════════════════════════════════════════════════
# STAGE 3 — OUTPUT GUARDRAILS  (run AFTER graph.invoke returns)
# ══════════════════════════════════════════════════════════════════════════════

def _extract_tool_outputs(messages: list) -> dict[str, list[str]]:
    """Walk the message list and return tool_name → list of raw outputs."""
    call_meta: dict[str, str] = {}
    outputs: dict[str, list[str]] = {}
    for msg in messages:
        name = type(msg).__name__
        if name == "AIMessage" and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                call_meta[tc["id"]] = tc["name"]
        elif name == "ToolMessage":
            tool_name = call_meta.get(msg.tool_call_id, "unknown")
            outputs.setdefault(tool_name, []).append(msg.content)
    return outputs


def _numbers_in(text: str) -> set[float]:
    """Extract all numeric values from a string."""
    return {float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", text)}


def verify_output(messages: list, final_answer: str) -> GuardrailResult:
    """
    Symbolic post-hoc verification of the LLM's final answer.

    Rules applied:
      1. Calculator consistency — the number in the answer must match the tool output.
         Catches hallucinations where the LLM 'corrects' the calculator result.
      2. Output length          — warn if response > 2 000 chars.
      3. Truncation detection   — warn if answer looks cut off.
    """
    violations: list[GuardrailViolation] = []
    tool_outputs = _extract_tool_outputs(messages)

    # ── Rule 1: Calculator answer must cite the actual computed value ──────────
    for raw in tool_outputs.get("calculator", []):
        if raw.startswith("Error") or raw.startswith("[GUARDRAIL"):
            continue
        try:
            expected = float(raw.strip())
        except ValueError:
            continue

        answer_numbers = _numbers_in(final_answer)
        cited = any(math.isclose(expected, n, rel_tol=1e-6) for n in answer_numbers) \
                or str(int(expected)) in final_answer

        if not cited:
            violations.append(GuardrailViolation(
                rule_name="calculator_answer_mismatch",
                action=RuleAction.WARN,
                message=(
                    f"Calculator returned **{expected}** but this value was not found "
                    "in the final answer — possible hallucination."
                ),
            ))

    # ── Rule 2: Output length guard ────────────────────────────────────────────
    if len(final_answer) > 2000:
        violations.append(GuardrailViolation(
            rule_name="output_too_long",
            action=RuleAction.WARN,
            message=f"Response is unusually long ({len(final_answer)} chars). Consider asking for a shorter answer.",
        ))

    # ── Rule 3: Truncation / incomplete response ───────────────────────────────
    cut_off_signals = ["...", "to be continued", "i'll continue", "shall i go on", "want me to continue"]
    if any(sig in final_answer.lower() for sig in cut_off_signals):
        violations.append(GuardrailViolation(
            rule_name="incomplete_output",
            action=RuleAction.WARN,
            message="Response appears to be truncated or incomplete.",
        ))

    passed = not any(v.action == RuleAction.BLOCK for v in violations)
    return GuardrailResult(passed=passed, violations=violations)


# ══════════════════════════════════════════════════════════════════════════════
# BONUS — SYMBOLIC INTENT CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

class QueryIntent(Enum):
    MATH      = "math"
    WEATHER   = "weather"
    BOTH      = "both"
    OFF_TOPIC = "off_topic"


_MATH_SIGNALS = [
    r"\b(calculate|compute|solve|evaluate|how\s+much\s+is|what\s+is)\b",
    r"\d+\s*[\+\-\*\/\%]\s*\d+",           # inline arithmetic: 15 * 3
    r"\b(sum|product|square\s+root|sqrt|percent|average|mean|factorial|divided?\s+by)\b",
]

_WEATHER_SIGNALS = [
    r"\b(weather|temperature|temp|forecast|rain|sunny|cloudy|hot|cold|humid|overcast)\b",
    r"\b(mumbai|delhi|bangalore|london|new\s+york|chennai|kolkata)\b",
]


def classify_intent(text: str) -> QueryIntent:
    """
    Pure symbolic intent classifier — zero LLM calls.

    Uses regex signal matching to determine whether a query is about
    math, weather, both, or neither. Runs in microseconds and is fully
    interpretable — you can inspect exactly which pattern matched.

    Returns:
        QueryIntent.MATH      — calculation / arithmetic query
        QueryIntent.WEATHER   — weather / temperature query
        QueryIntent.BOTH      — signals for both math and weather present
        QueryIntent.OFF_TOPIC — no known signals found
    """
    is_math    = any(re.search(p, text, re.IGNORECASE) for p in _MATH_SIGNALS)
    is_weather = any(re.search(p, text, re.IGNORECASE) for p in _WEATHER_SIGNALS)

    if is_math and is_weather:
        return QueryIntent.BOTH
    if is_math:
        return QueryIntent.MATH
    if is_weather:
        return QueryIntent.WEATHER
    return QueryIntent.OFF_TOPIC