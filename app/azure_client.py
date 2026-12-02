"""Deployment-shaped client mirroring the Azure OpenAI surface, locally.

Production code would call an Azure OpenAI deployment for chat and one for
embeddings. Here the same call shape is preserved — deployment names come
from config/azure_config.json — but the backends are local and deterministic:
the embeddings deployment is the index's TF-IDF vector profile, and the chat
deployment is an extractive grounded composer that builds its answer ONLY
from retrieved source sentences, each carrying a citation. That constraint
is what makes the groundedness check in the RAI layer meaningful.
"""
from .text import content_tokens, sentences


class ChatDeployment:
    def __init__(self, deployment_name: str):
        self.deployment_name = deployment_name

    def compose(self, question: str, ranked_chunks: list[dict]) -> list[dict]:
        """Return answer sentences: [{text, citation, source_tokens}]."""
        qtoks = set(content_tokens(question))
        scored = []
        for r in ranked_chunks:
            for s in sentences(r["chunk"].text):
                stoks = set(content_tokens(s))
                if not stoks:
                    continue
                overlap = len(qtoks & stoks) / len(stoks)
                scored.append((overlap, r["chunk"], s))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked, used_docs = [], set()
        for overlap, chunk, s in scored:
            if overlap <= 0:
                continue
            picked.append({"text": s, "citation": chunk.doc_id,
                           "source_tokens": content_tokens(chunk.text)})
            used_docs.add(chunk.doc_id)
            if len(picked) >= 3:
                break
        return picked
