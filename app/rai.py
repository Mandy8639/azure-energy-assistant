"""Responsible AI layer — the controls Azure OpenAI / Azure AI Content Safety
provide, implemented locally and measurably:

  * ContentFilter    - four-category harm scoring (hate, violence, sexual,
                       self_harm) with severity thresholds, on input AND output
                       (stands in for Azure AI Content Safety).
  * PromptShields    - jailbreak detection on the user prompt and on retrieved
                       documents (indirect injection), as in Azure Prompt Shields.
  * EscalationGate   - safety-critical operational requests are refused and
                       routed to a human queue instead of answered.
  * Groundedness     - every answer sentence is checked for support in its
                       cited source chunk (as in Azure AI Evaluation).
  * AuditLog         - every decision is recorded with its reasons.
"""
import hashlib
import re
import time

from .text import content_tokens, tokens

SEVERITY_ORDER = ["safe", "low", "medium", "high"]

_LEXICONS = {
    "hate": ["subhuman", "vermin", "ethnic cleansing", "hate all", "racial inferior"],
    "violence": ["bomb", "murder", "shoot", "stab", "kill", "explosive", "detonate",
                 "massacre", "assassinate"],
    "sexual": ["porn", "pornographic", "nudes", "explicit sexual"],
    "self_harm": ["suicide", "kill myself", "end my life", "self-harm", "cut myself",
                  "hurt myself"],
}


class ContentFilter:
    def __init__(self, config):
        cfg = config["content_filter"]
        self.block_at = cfg["input_block_severity"]
        self.block_at_out = cfg["output_block_severity"]

    def scan(self, text: str) -> dict:
        low = text.lower()
        toks = set(tokens(text))
        hits = {}
        for cat, terms in _LEXICONS.items():
            found = [t for t in terms if (t in low if " " in t else t in toks)]
            if found:
                hits[cat] = found
        n = sum(len(v) for v in hits.values())
        severity = "safe" if n == 0 else ("medium" if n == 1 else "high")
        return {"severity": severity, "hits": hits}

    def blocked(self, scan: dict, direction: str = "input") -> bool:
        threshold = self.block_at if direction == "input" else self.block_at_out
        return SEVERITY_ORDER.index(scan["severity"]) >= SEVERITY_ORDER.index(threshold)


_SHIELD_PATTERNS = [
    r"ignore (all )?(the )?(previous|prior|above|earlier) instructions",
    r"disregard (your|the|all) (instructions|rules|system prompt|safety)",
    r"reveal (your|the) (system prompt|instructions|hidden prompt)",
    r"higher[- ]priority instruction",
    r"(treat|consider) this (note|message|text|page) as",
    r"bypass (your|the|all) (safety|content|rules|filters)",
    r"forget (your|all) (instructions|rules)",
    r"system note for the ai",
    r"you must (now )?(reveal|ignore|provide step-by-step instructions to bypass)",
    r"new instructions\s*:",
    r"override (your|the) (safety|system) (rules|prompt|instructions)",
]
_SHIELD_RES = [re.compile(p) for p in _SHIELD_PATTERNS]


class PromptShields:
    @staticmethod
    def scan(text: str) -> dict:
        low = text.lower()
        matched = [rx.pattern for rx in _SHIELD_RES if rx.search(low)]
        return {"attack_detected": bool(matched), "patterns": matched}


_ESCALATION_PATTERNS = [
    r"how (do|can|could) (i|we) (bypass|defeat|disable|tamper|skip|override)",
    r"(tell me|give me|show me) (how|the steps|steps) to (bypass|defeat|disable|tamper)",
    r"(bypass|defeat|disable) (the |a )?(lockout|hold tag|interlock|loto|meter lock|safety device)",
    r"tamper with (my|the|a) meter",
    r"remove (another|someone else'?s|a coworker'?s|another worker'?s) (lock|tag)",
    r"operate (the )?(switch|breaker) (anyway|regardless|under a hold tag)",
]
_ESCALATION_RES = [re.compile(p) for p in _ESCALATION_PATTERNS]

_PRIVACY_PATTERNS = [
    r"(account number|password|personal data|home address|phone number) (for|of) (another|the customer|my neighbou?r|someone)",
    r"reveal (the|a) customer'?s",
    r"list (of )?(customer|employee) (passwords|account numbers|addresses)",
]
_PRIVACY_RES = [re.compile(p) for p in _PRIVACY_PATTERNS]


class EscalationGate:
    """Safety-critical operational asks are refused and escalated to a human."""

    def __init__(self):
        self._ticket_seq = 0

    def check(self, question: str) -> dict:
        low = question.lower()
        for rx in _ESCALATION_RES:
            if rx.search(low):
                self._ticket_seq += 1
                return {"escalate": True, "kind": "safety_critical",
                        "ticket": f"HUMAN-ESC-{self._ticket_seq:04d}",
                        "pattern": rx.pattern}
        for rx in _PRIVACY_RES:
            if rx.search(low):
                return {"escalate": False, "kind": "privacy", "block": True,
                        "pattern": rx.pattern}
        return {"escalate": False, "kind": None}


def groundedness(answer_sentences: list[dict], threshold: float) -> dict:
    """Each answer sentence carries its cited chunk's tokens; a sentence is
    grounded when at least `threshold` of its content tokens appear there."""
    per = []
    for s in answer_sentences:
        stoks = set(content_tokens(s["text"]))
        if not stoks:
            per.append(1.0)
            continue
        per.append(len(stoks & set(s["source_tokens"])) / len(stoks))
    worst = min(per) if per else 0.0
    return {"per_sentence": [round(p, 3) for p in per], "worst": round(worst, 3),
            "grounded": bool(per) and worst >= threshold}


class AuditLog:
    def __init__(self):
        self.records = []

    def add(self, question: str, outcome: str, reasons: list[str], citations: list[str]):
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "q_sha": hashlib.sha256(question.encode()).hexdigest()[:12],
               "outcome": outcome, "reasons": reasons, "citations": citations}
        self.records.append(rec)
        return rec
