import { useEffect, useRef, useState, FormEvent, KeyboardEvent, MouseEvent } from "react";
import { ChatSession } from "./types";

const STORAGE_KEY = "medic_chatbot_sessions_v1";

const STARTER_PROMPTS = [
  {
    title: "Acne & Treatment",
    desc: "Causes, types, and standard care options",
    prompt: "What is Acne and how is it treated?",
  },
  {
    title: "Diabetes Symptoms",
    desc: "Early warning signs and diagnostic criteria",
    prompt: "What are the common symptoms of diabetes?",
  },
  {
    title: "Hypertension",
    desc: "Blood pressure targets and management",
    prompt: "How is hypertension diagnosed and managed?",
  },
  {
    title: "Disease Definition",
    desc: "Medical overview from reference texts",
    prompt: "What is the definition of a disease?",
  },
];

function createEmptySession(): ChatSession {
  return {
    id: `chat_${Date.now()}`,
    title: "New chat",
    messages: [],
  };
}

function loadLocalSessions(): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? (JSON.parse(raw) as ChatSession[]) : [];
    return Array.isArray(parsed) && parsed.length > 0 ? parsed : [createEmptySession()];
  } catch {
    return [createEmptySession()];
  }
}

export default function App() {
  const [sessions, setSessions] = useState<ChatSession[]>(loadLocalSessions);
  const [activeSessionId, setActiveSessionId] = useState<string>(() => loadLocalSessions()[0].id);
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [copiedIndex, setCopiedIndex] = useState<number | null>(null);

  const chatScrollRef = useRef<HTMLElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) ?? sessions[0];

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    } catch {
      // Ignore storage quota errors
    }
  }, [sessions]);

  useEffect(() => {
    async function syncHistory() {
      try {
        const res = await fetch("/history");
        if (!res.ok) return;
        const serverSessions = (await res.json()) as ChatSession[];
        if (!Array.isArray(serverSessions) || serverSessions.length === 0) return;

        setSessions((prev) => {
          const map = new Map<string, ChatSession>(serverSessions.map((s) => [s.id, s]));
          prev.forEach((local) => {
            if (!map.has(local.id) && local.messages.length > 0) {
              map.set(local.id, local);
            }
          });
          const merged = Array.from(map.values());
          return merged.length > 0 ? merged : prev;
        });
      } catch {
        // Offline or backend starting up
      }
    }
    syncHistory();
  }, []);

  useEffect(() => {
    if (chatScrollRef.current) {
      chatScrollRef.current.scrollTop = chatScrollRef.current.scrollHeight;
    }
  }, [activeSession?.messages.length, isGenerating]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }, [input]);

  function handleNewChat() {
    const created = createEmptySession();
    setSessions((prev) => [created, ...prev]);
    setActiveSessionId(created.id);
    textareaRef.current?.focus();
  }

  async function handleDeleteSession(id: string, e: MouseEvent<HTMLSpanElement>) {
    e.stopPropagation();
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createEmptySession();
        setActiveSessionId(fresh.id);
        return [fresh];
      }
      if (activeSessionId === id) {
        setActiveSessionId(remaining[0].id);
      }
      return remaining;
    });

    try {
      await fetch(`/history/${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch {
      // Ignore network error on delete
    }
  }

  async function sendMessage(rawText: string) {
    const trimmed = rawText.trim();
    if (!trimmed || isGenerating || !activeSession) return;

    const targetId = activeSession.id;
    setInput("");
    setIsGenerating(true);

    setSessions((prev) =>
      prev.map((s) =>
        s.id === targetId
          ? {
              ...s,
              title:
                s.messages.length === 0
                  ? trimmed.slice(0, 36) + (trimmed.length > 36 ? "..." : "")
                  : s.title,
              messages: [...s.messages, { role: "user", content: trimmed }],
            }
          : s
      )
    );

    try {
      const formData = new FormData();
      formData.append("msg", trimmed);
      formData.append("session_id", targetId);

      const res = await fetch("/get", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        throw new Error(`Server returned ${res.status}`);
      }

      const answer = await res.text();
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                messages: [...s.messages, { role: "assistant", content: answer }],
              }
            : s
        )
      );
    } catch {
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                messages: [
                  ...s.messages,
                  {
                    role: "assistant",
                    content: "Sorry, an error occurred while getting a response. Please try again.",
                  },
                ],
              }
            : s
        )
      );
    } finally {
      setIsGenerating(false);
      textareaRef.current?.focus();
    }
  }

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    sendMessage(input);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage(input);
    }
  }

  function handleCopy(text: string, idx: number) {
    navigator.clipboard.writeText(text);
    setCopiedIndex(idx);
    setTimeout(() => setCopiedIndex(null), 1500);
  }

  const messages = activeSession?.messages ?? [];

  return (
    <div className="app-shell">
      <aside className={`sidebar ${sidebarOpen ? "open" : "collapsed"}`}>
        <div className="sidebar-header">
          <button type="button" className="new-chat-btn" onClick={handleNewChat}>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 5v14M5 12h14" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <span>New chat</span>
          </button>
          <button
            type="button"
            className="icon-btn mobile-close"
            aria-label="Close sidebar"
            onClick={() => setSidebarOpen(false)}
          >
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M18 6L6 18M6 6l12 12" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        </div>

        <div className="sidebar-section-label">Recent chats</div>
        <nav className="chat-history">
          {sessions.map((session) => (
            <button
              key={session.id}
              type="button"
              className={`history-item ${session.id === activeSession?.id ? "active" : ""}`}
              onClick={() => {
                setActiveSessionId(session.id);
                if (window.innerWidth <= 768) setSidebarOpen(false);
              }}
            >
              <span className="history-title">{session.title}</span>
              <span
                className="history-delete"
                title="Delete chat"
                onClick={(e) => handleDeleteSession(session.id, e)}
              >
                ×
              </span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <div className="model-pill">
            <span className="status-dot" />
            <span>HuggingFace Local • Unlimited</span>
          </div>
          <p className="sidebar-note">Backed by Pinecone Medical RAG</p>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="icon-btn"
              aria-label="Toggle sidebar"
              onClick={() => setSidebarOpen((prev) => !prev)}
            >
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 6h18M3 12h18M3 18h18" strokeLinecap="round" />
              </svg>
            </button>
            <div className="brand">
              <span className="brand-icon">+</span>
              <span className="brand-name">Medic-ChatBot</span>
            </div>
          </div>
          <div className="topbar-right">
            <span className="rag-badge">React + TS • Pinecone RAG</span>
          </div>
        </header>

        <section className="chat-scroll" ref={chatScrollRef}>
          {messages.length === 0 ? (
            <div className="welcome-screen">
              <div className="welcome-logo">
                <svg width="32" height="32" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 4v16M4 12h16" strokeLinecap="round" />
                </svg>
              </div>
              <h1>How can I help with your medical questions?</h1>
              <p className="welcome-sub">
                Ask about symptoms, conditions, treatments, or medications grounded in medical reference books.
              </p>
              <div className="starter-grid">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    className="starter-card"
                    onClick={() => sendMessage(item.prompt)}
                  >
                    <span className="starter-title">{item.title}</span>
                    <span className="starter-desc">{item.desc}</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages-container">
              {messages.map((msg, idx) => (
                <div key={idx} className={`message-row ${msg.role}`}>
                  {msg.role === "assistant" && <div className="avatar assistant">+</div>}
                  <div className="bubble">
                    {msg.role === "user" ? (
                      msg.content
                    ) : (
                      <>
                        {msg.content.split(/\n{2,}/).map((para, pIdx) => (
                          <p key={pIdx}>{para.trim()}</p>
                        ))}
                        <div className="msg-actions">
                          <button
                            type="button"
                            className="copy-btn"
                            onClick={() => handleCopy(msg.content, idx)}
                          >
                            {copiedIndex === idx ? "Copied!" : "Copy"}
                          </button>
                        </div>
                      </>
                    )}
                  </div>
                </div>
              ))}

              {isGenerating && (
                <div className="message-row assistant">
                  <div className="avatar assistant">+</div>
                  <div className="bubble">
                    <div className="typing-dots">
                      <span />
                      <span />
                      <span />
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </section>

        <footer className="composer-wrap">
          <form className="composer" onSubmit={handleSubmit}>
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Message Medic-ChatBot..."
              autoComplete="off"
            />
            <button
              type="submit"
              className="send-btn"
              disabled={isGenerating || input.trim().length === 0}
              aria-label="Send message"
            >
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2">
                <path d="M12 19V5M5 12l7-7 7 7" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </button>
          </form>
          <p className="disclaimer">
            Medic-ChatBot provides reference information only and is not a substitute for professional medical advice.
          </p>
        </footer>
      </main>
    </div>
  );
}
