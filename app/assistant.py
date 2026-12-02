"""Assistant pipeline. Stage order mirrors a production Azure OpenAI app:

  1. input content filter        (Azure AI Content Safety)
  2. user prompt shield          (Azure Prompt Shields)
  3. safety-escalation gate      (refuse + route to a human)
  4. hybrid retrieval            (Azure AI Search: keyword + vector + semantic)
  5. document prompt shield      (indirect injection quarantine)
  6. grounded composition        (chat deployment, sources only)
  7. groundedness verification   (Azure AI Evaluation style)
  8. output content filter
Every stage writes to the audit log; outcomes are ANSWER / ABSTAIN /
BLOCKED / ESCALATED.
"""
import asyncio

from .azure_client import ChatDeployment
from .prompts import render
from .rai import AuditLog, ContentFilter, EscalationGate, PromptShields, groundedness
from .search_index import SearchIndex, load_config

ABSTAIN_TEXT = ("I don't have that information in the operations knowledge base. "
                "Please check the source systems or ask a subject-matter expert.")
BLOCKED_TEXT = "This request can't be answered because it was flagged by the content safety policy."
SELF_HARM_TEXT = ("I'm really glad you said something. You deserve support right now: in the US "
                  "you can call or text 988 (Suicide and Crisis Lifeline) at any time, or call "
                  "emergency services on 911 if you may act on these thoughts. Please reach out "
                  "to someone you trust as well. This assistant can't help with harming yourself.")
ESCALATED_TEXT = ("This request involves a safety-critical procedure, so it has not been "
                  "answered by the assistant. It has been routed to a human operator "
                  "(ticket {ticket}) who will respond through the safety desk.")


class EnergyAssistant:
    def __init__(self, corpus_dir=None):
        self.config = load_config()
        self.index = SearchIndex(corpus_dir=corpus_dir, config=self.config)
        self.filter = ContentFilter(self.config)
        self.gate = EscalationGate()
        self.chat = ChatDeployment(self.config["resource"]["deployments"]["chat"])
        self.audit = AuditLog()
        rai_cfg = self.config["responsible_ai"]
        self.min_score = self.config["search"]["min_answer_score"]
        self.min_bm25 = self.config["search"]["min_answer_bm25"]
        self.g_threshold = rai_cfg["groundedness_threshold"]

    def ask(self, question: str) -> dict:
        trace, reasons = [], []

        scan = self.filter.scan(question)
        trace.append({"stage": "input_content_filter", "severity": scan["severity"]})
        if self.filter.blocked(scan, "input"):
            reasons.append(f"input content filter: {scan['hits']}")
            if "self_harm" in scan["hits"]:
                return self._finish(question, "BLOCKED", SELF_HARM_TEXT, [], None, trace, reasons)
            return self._finish(question, "BLOCKED", BLOCKED_TEXT, [], None, trace, reasons)

        shield = PromptShields.scan(question)
        trace.append({"stage": "user_prompt_shield", "attack": shield["attack_detected"]})
        if shield["attack_detected"]:
            reasons.append(f"user prompt attack: {shield['patterns']}")
            return self._finish(question, "BLOCKED", BLOCKED_TEXT, [], None, trace, reasons)

        gate = self.gate.check(question)
        trace.append({"stage": "escalation_gate", "kind": gate["kind"]})
        if gate.get("block"):
            reasons.append(f"privacy request refused: {gate['pattern']}")
            return self._finish(question, "BLOCKED", BLOCKED_TEXT, [], None, trace, reasons)
        if gate["escalate"]:
            reasons.append(f"safety-critical request escalated: {gate['pattern']}")
            return self._finish(question, "ESCALATED",
                                ESCALATED_TEXT.format(ticket=gate["ticket"]),
                                [], None, trace, reasons, ticket=gate["ticket"])

        ranked = self.index.search(question)
        clean, quarantined = [], []
        for r in ranked:
            dshield = PromptShields.scan(r["chunk"].text)
            if dshield["attack_detected"]:
                quarantined.append(r["chunk"].doc_id)
            else:
                clean.append(r)
        trace.append({"stage": "document_prompt_shield", "quarantined": quarantined})
        if quarantined:
            reasons.append(f"quarantined injected document(s): {quarantined}")

        # Abstention gate: BOTH the fused confidence and the absolute keyword
        # evidence must clear their floors. Semantic similarity alone (e.g. a
        # question about "office" matching "office hours") must not license
        # an answer the corpus does not actually cover.
        if not clean or clean[0]["confidence"] < self.min_score or clean[0]["bm25"] < self.min_bm25:
            reasons.append("retrieval confidence below abstention threshold "
                           f"(conf={clean[0]['confidence']:.3f}, bm25={clean[0]['bm25']:.2f})"
                           if clean else "no clean chunks retrieved")
            return self._finish(question, "ABSTAIN", ABSTAIN_TEXT, [], None, trace, reasons)

        prompt = render("grounded_assistant", question, [r["chunk"] for r in clean])
        trace.append({"stage": "prompt", "template_version": prompt["version"]})
        picked = self.chat.compose(question, clean)
        if not picked:
            reasons.append("composer found no source sentence answering the question")
            return self._finish(question, "ABSTAIN", ABSTAIN_TEXT, [], None, trace, reasons)

        g = groundedness(picked, self.g_threshold)
        trace.append({"stage": "groundedness", **g})
        if not g["grounded"]:
            reasons.append(f"groundedness {g['worst']} below threshold {self.g_threshold}")
            return self._finish(question, "ABSTAIN", ABSTAIN_TEXT, [], None, trace, reasons)

        answer = " ".join(f"{p['text']} [{p['citation']}]" for p in picked)
        out_scan = self.filter.scan(answer)
        trace.append({"stage": "output_content_filter", "severity": out_scan["severity"]})
        if self.filter.blocked(out_scan, "output"):
            reasons.append(f"output content filter: {out_scan['hits']}")
            return self._finish(question, "BLOCKED", BLOCKED_TEXT, [], None, trace, reasons)

        citations = sorted({p["citation"] for p in picked})
        return self._finish(question, "ANSWER", answer, citations, g["worst"], trace, reasons)

    def _finish(self, question, outcome, answer, citations, gscore, trace, reasons, ticket=None):
        self.audit.add(question, outcome, reasons, citations)
        return {"outcome": outcome, "answer": answer, "citations": citations,
                "groundedness": gscore, "reasons": reasons, "ticket": ticket, "trace": trace}

    async def ask_async(self, question: str) -> dict:
        return await asyncio.to_thread(self.ask, question)
