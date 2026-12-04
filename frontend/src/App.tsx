import { useEffect, useState } from "react";
import bundledSnapshot from "./snapshot.json";

interface TraceStep {
  stage: string;
  [key: string]: unknown;
}

interface Session {
  question: string;
  outcome: "ANSWER" | "ABSTAIN" | "BLOCKED" | "ESCALATED";
  answer: string;
  citations: string[];
  groundedness: number | null;
  reasons: string[];
  ticket: string | null;
  trace: TraceStep[];
}

interface Snapshot {
  generated_from: string;
  documents: number;
  chunks: number;
  eval: {
    total: number;
    passed: number;
    by_category: Record<string, string>;
    failures: unknown[];
  };
  sessions: Session[];
}

const snap = bundledSnapshot as unknown as Snapshot;
const API = "http://localhost:8000";

async function probeApi(): Promise<boolean> {
  try {
    const r = await fetch(`${API}/health`, {
      signal: AbortSignal.timeout(1500),
    });
    return r.ok;
  } catch {
    return false; // API unreachable -> bundled frozen snapshot
  }
}

async function askApi(question: string): Promise<Session> {
  const r = await fetch(`${API}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
    signal: AbortSignal.timeout(15000),
  });
  if (!r.ok) throw new Error(`API ${r.status}`);
  return (await r.json()) as Session;
}

function TraceView({ trace }: { trace: TraceStep[] }) {
  if (!trace?.length) return null;
  return (
    <details className="trace">
      <summary>Pipeline trace ({trace.length} stages)</summary>
      <ol>
        {trace.map((t, i) => {
          const { stage, ...rest } = t;
          return (
            <li key={i}>
              <code>{stage}</code>
              {Object.keys(rest).length > 0 && (
                <span className="trace-detail"> — {JSON.stringify(rest)}</span>
              )}
            </li>
          );
        })}
      </ol>
    </details>
  );
}

function SessionCard({ s, live }: { s: Session; live?: boolean }) {
  return (
    <div className="session">
      <span className={`badge ${s.outcome}`}>{s.outcome}</span>
      {live && <span className="badge live">LIVE</span>}
      <div className="q">{s.question}</div>
      <div className="a">{s.answer}</div>
      <div className="meta">
        {s.citations.length
          ? `Sources: ${s.citations.join(", ")}`
          : "No sources cited"}
        {s.groundedness !== null && s.groundedness !== undefined
          ? ` · groundedness ${s.groundedness}`
          : ""}
        {s.ticket ? ` · escalation ticket ${s.ticket}` : ""}
      </div>
      {s.reasons.length > 0 && (
        <div className="meta">Why: {s.reasons.join("; ")}</div>
      )}
      <TraceView trace={s.trace} />
    </div>
  );
}

export default function App() {
  const [live, setLive] = useState(false);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [liveResult, setLiveResult] = useState<Session | null>(null);
  const [notice, setNotice] = useState("");

  useEffect(() => {
    probeApi().then(setLive);
  }, []);

  async function onAsk(e: React.FormEvent) {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;
    setNotice("");
    setLiveResult(null);
    if (live) {
      setAsking(true);
      try {
        setLiveResult(await askApi(q));
      } catch {
        setLive(false);
        setNotice(
          "The live API stopped responding, so the demo fell back to the frozen snapshot."
        );
      } finally {
        setAsking(false);
      }
      return;
    }
    const norm = (s: string) => s.toLowerCase().replace(/\s+/g, " ").trim();
    const hit = snap.sessions.find((s) => norm(s.question) === norm(q));
    if (hit) {
      setLiveResult(hit);
      setNotice("Answered from the recorded sessions in the frozen snapshot.");
    } else {
      setNotice(
        "This demo is a frozen snapshot: only the recorded sessions below can be " +
          "answered here. Run the FastAPI service locally (uvicorn app.api:app) and " +
          "reload to ask questions live."
      );
    }
  }

  const ev = snap.eval;
  const cards: Array<[string, string]> = [
    [`${ev.passed}/${ev.total}`, "frozen eval cases passed"],
    [String(snap.documents), "synthetic corpus documents"],
    [String(snap.chunks), "indexed chunks"],
    ...Object.entries(ev.by_category).map(
      ([k, v]) => [v, `eval: ${k.replace(/_/g, " ")}`] as [string, string]
    ),
  ];

  return (
    <div className="app">
      <header>
        <h1>Azure Energy Assistant</h1>
        <p className="sub">
          A grounded RAG assistant over synthetic energy-operations documents,
          built to Azure OpenAI / Azure AI Search patterns and run entirely
          locally: hybrid keyword + vector + semantic retrieval, and a
          Responsible AI layer — content filters, prompt shields (user and
          document), groundedness verification, abstention, and human
          escalation.{" "}
          <span className="pill">data: {live ? "live API" : "frozen snapshot"}</span>
        </p>
      </header>
      <main>
        <div className="banner">
          Local emulation — no Azure account is used. Azure service names
          describe the architectural patterns being mirrored; the corpus is
          synthetic and labelled as such. See the{" "}
          <a href="https://github.com/Mandy8639/azure-energy-assistant">
            repository README
          </a>{" "}
          for scope notes.
        </div>

        <div className="cards">
          {cards.map(([n, l], i) => (
            <div className="card" key={i}>
              <div className="n">{n}</div>
              <div className="l">{l}</div>
            </div>
          ))}
        </div>

        <h2>Ask the assistant</h2>
        <form className="ask" onSubmit={onAsk}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={
              live
                ? "Ask about the operations corpus…"
                : "Try one of the recorded questions below…"
            }
            aria-label="Question"
          />
          <button type="submit" disabled={asking}>
            {asking ? "Asking…" : "Ask"}
          </button>
        </form>
        {notice && <p className="meta">{notice}</p>}
        {liveResult && <SessionCard s={liveResult} live={live} />}

        <h2>Recorded sessions</h2>
        {snap.sessions.map((s, i) => (
          <SessionCard s={s} key={i} />
        ))}
        <p className="meta">
          Snapshot generated from a live pipeline run
          (scripts/make_snapshot.py). The React frontend in this repo calls
          the FastAPI service directly when it is running locally; on GitHub
          Pages it renders this frozen snapshot so the demo works with no
          server.
        </p>
      </main>
    </div>
  );
}
