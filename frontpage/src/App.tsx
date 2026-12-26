import {
  FormEvent,
  KeyboardEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ArrowDownIcon,
  ArrowUpIcon,
  BrandMark,
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  ComposeIcon,
  CopyIcon,
  EditIcon,
  GlobeIcon,
  LogInIcon,
  LogOutIcon,
  MicIcon,
  MoonIcon,
  MoreIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  SidebarIcon,
  SparklesIcon,
  SpeakerIcon,
  StopCircleIcon,
  StopIcon,
  SunIcon,
  TrashIcon,
  UsersIcon,
} from "./components/Icons";
import { AuthModal } from "./components/AuthModal";
import { MarkdownMessage } from "./components/MarkdownMessage";
import { UsersModal } from "./components/UsersModal";
import { AuthUser, ChatSession, HealthResponse, ModelInfo, SpeechRecognitionLike } from "./types";

const STORAGE_KEY_PREFIX = "medic_chatbot_sessions_v2_";
const LEGACY_STORAGE_KEY = "medic_chatbot_sessions_v1";
const THEME_KEY = "medic_chatbot_theme_v1";
const LANG_KEY = "medic_chatbot_lang_v1";

const LANGUAGE_OPTIONS = [
  { code: "en", label: "English", speech: "en-US" },
  { code: "ta", label: "Tamil (தமிழ்)", speech: "ta-IN" },
  { code: "hi", label: "Hindi (हिन्दी)", speech: "hi-IN" },
  { code: "te", label: "Telugu (తెలుగు)", speech: "te-IN" },
  { code: "ml", label: "Malayalam (മലയാളം)", speech: "ml-IN" },
  { code: "kn", label: "Kannada (ಕನ್ನಡ)", speech: "kn-IN" },
  { code: "bn", label: "Bengali (বাংলা)", speech: "bn-IN" },
  { code: "mr", label: "Marathi (मराठी)", speech: "mr-IN" },
  { code: "ur", label: "Urdu (اردو)", speech: "ur-PK" },
  { code: "es", label: "Spanish", speech: "es-ES" },
  { code: "fr", label: "French", speech: "fr-FR" },
  { code: "de", label: "German", speech: "de-DE" },
  { code: "pt", label: "Portuguese", speech: "pt-BR" },
  { code: "ar", label: "Arabic", speech: "ar-SA" },
  { code: "zh-CN", label: "Chinese", speech: "zh-CN" },
  { code: "ja", label: "Japanese", speech: "ja-JP" },
  { code: "ko", label: "Korean", speech: "ko-KR" },
  { code: "ru", label: "Russian", speech: "ru-RU" },
];

function loadInitialLang(): string {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved && LANGUAGE_OPTIONS.some((l) => l.code === saved)) return saved;
  } catch {
    // Ignore storage errors
  }
  return "en";
}

function getStorageKey(userId?: string | null): string {
  return `${STORAGE_KEY_PREFIX}${userId || "guest"}`;
}

const QUICK_PROMPTS = [
  {
    label: "Acne & treatment",
    prompt: "What is Acne and how is it treated?",
  },
  {
    label: "Diabetes symptoms",
    prompt: "What are the common symptoms of diabetes?",
  },
  {
    label: "Hypertension care",
    prompt: "How is hypertension diagnosed and managed?",
  },
  {
    label: "What is a disease?",
    prompt: "What is the medical definition of a disease?",
  },
];

const TOPIC_TEMPLATES = [
  { label: "Explain symptoms of...", prefix: "What are the symptoms of " },
  { label: "Treatment options for...", prefix: "What are the treatment options for " },
  { label: "Causes & prevention of...", prefix: "What causes and how can I prevent " },
  { label: "Side effects of...", prefix: "What are the common side effects of " },
];

function generateSessionId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `chat_${crypto.randomUUID()}`;
  }
  return `chat_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

function createEmptySession(): ChatSession {
  return {
    id: generateSessionId(),
    title: "New chat",
    messages: [],
    updated_at: Date.now(),
  };
}

function makeTitle(text: string): string {
  const clean = text.replace(/\s+/g, " ").trim();
  return clean.length > 42 ? `${clean.slice(0, 42)}...` : clean;
}

function loadSessionsFor(userId?: string | null): { sessions: ChatSession[]; activeSessionId: string } {
  try {
    const key = getStorageKey(userId);
    const raw =
      localStorage.getItem(key) ||
      (!userId ? localStorage.getItem(LEGACY_STORAGE_KEY) : null);
    const parsed = raw ? (JSON.parse(raw) as ChatSession[]) : [];
    if (Array.isArray(parsed) && parsed.length > 0) {
      return { sessions: parsed, activeSessionId: parsed[0].id };
    }
  } catch {
    // Ignore malformed local storage
  }
  const fresh = createEmptySession();
  return { sessions: [fresh], activeSessionId: fresh.id };
}

function getInitials(name?: string): string {
  if (!name) return "G";
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
  return name.slice(0, 2).toUpperCase();
}

function loadInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // Ignore storage errors
  }
  return "dark";
}

function getDateGroup(timestamp?: number): string {
  if (!timestamp) return "Previous";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const oneDay = 86_400_000;
  if (timestamp >= startOfToday) return "Today";
  if (timestamp >= startOfToday - oneDay) return "Yesterday";
  if (timestamp >= startOfToday - 7 * oneDay) return "Previous 7 days";
  return "Older";
}

const GROUP_ORDER = ["Today", "Yesterday", "Previous 7 days", "Older", "Previous"];

export default function App() {
  const initial = useMemo(() => loadSessionsFor(null), []);
  const [isBooting, setIsBooting] = useState(true);
  const [user, setUser] = useState<AuthUser | null>(null);
  const [authModalMode, setAuthModalMode] = useState<"login" | "signup" | null>(null);
  const [usersModalOpen, setUsersModalOpen] = useState(false);
  const [language, setLanguage] = useState<string>(loadInitialLang);
  const [profileMenuOpen, setProfileMenuOpen] = useState(false);
  const [sessions, setSessions] = useState<ChatSession[]>(initial.sessions);
  const [activeSessionId, setActiveSessionId] = useState<string>(initial.activeSessionId);
  const [theme, setTheme] = useState<"dark" | "light">(loadInitialTheme);
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth > 768 : true
  );
  const [input, setInput] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [menuOpenId, setMenuOpenId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [modelPopoverOpen, setModelPopoverOpen] = useState(false);
  const [templateMenuOpen, setTemplateMenuOpen] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [speakingKey, setSpeakingKey] = useState<string | null>(null);
  const [editingMsgIdx, setEditingMsgIdx] = useState<number | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [autoSpeakVoice, setAutoSpeakVoice] = useState(true);
  const [modelInfo, setModelInfo] = useState<ModelInfo>({
    provider: "Medical RAG",
    model: "medical-chatbot",
    label: "Medic-ChatBot",
  });
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  const chatScrollRef = useRef<HTMLElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const renameInputRef = useRef<HTMLInputElement | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const stickToBottomRef = useRef(true);
  const modelPopoverRef = useRef<HTMLDivElement | null>(null);
  const templateMenuRef = useRef<HTMLDivElement | null>(null);
  const profileMenuRef = useRef<HTMLDivElement | null>(null);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);
  const voiceTranscriptRef = useRef("");
  const voiceCancelledRef = useRef(false);
  const voiceBaseInputRef = useRef("");
  const voiceErrorTimerRef = useRef<number | null>(null);
  const sendMessageRef = useRef<
    (rawText: string, options?: { regenerate?: boolean; truncateToIndex?: number; fromVoice?: boolean }) => void
  >(() => {});

  const activeSession =
    sessions.find((s) => s.id === activeSessionId) ?? sessions[0];
  const messages = activeSession?.messages ?? [];
  const isEmptyChat = messages.length === 0;

  // Apply theme to document root
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Ignore storage quota errors
    }
  }, [theme]);

  useEffect(() => {
    try {
      localStorage.setItem(LANG_KEY, language);
    } catch {
      // Ignore storage quota errors
    }
  }, [language]);

  // Persist sessions to localStorage (scoped per account or guest)
  useEffect(() => {
    try {
      localStorage.setItem(getStorageKey(user?.id), JSON.stringify(sessions));
    } catch {
      // Ignore storage quota errors
    }
  }, [sessions, user?.id]);

  // Fetch backend health + current user + sync history on mount with ChatGPT-style splash load
  useEffect(() => {
    let cancelled = false;
    const minSplash = new Promise((resolve) => window.setTimeout(resolve, 420));

    async function loadInitialData() {
      const healthTask = (async () => {
        try {
          const healthRes = await fetch("/health");
          if (!cancelled && healthRes.ok) {
            const data = (await healthRes.json()) as HealthResponse;
            setBackendOnline(true);
            if (data.model) setModelInfo(data.model);
          } else if (!cancelled) {
            setBackendOnline(false);
          }
        } catch {
          if (!cancelled) setBackendOnline(false);
        }
      })();

      const authAndHistoryTask = (async () => {
        let currentUser: AuthUser | null = null;
        try {
          const authRes = await fetch("/auth/me");
          if (!cancelled && authRes.ok) {
            const authData = (await authRes.json()) as { user: AuthUser | null };
            currentUser = authData.user ?? null;
            setUser(currentUser);
          }
        } catch {
          // Ignore offline auth check
        }

        try {
          const res = await fetch("/history");
          if (cancelled || !res.ok) return;
          const serverSessions = (await res.json()) as ChatSession[];
          if (cancelled || !Array.isArray(serverSessions)) return;

          if (currentUser) {
            if (serverSessions.length > 0) {
              setSessions(serverSessions);
              setActiveSessionId(serverSessions[0].id);
            } else {
              const loaded = loadSessionsFor(currentUser.id);
              setSessions(loaded.sessions);
              setActiveSessionId(loaded.activeSessionId);
            }
            return;
          }

          if (serverSessions.length === 0) return;
          setSessions((prev) => {
            const serverIds = new Set(serverSessions.map((s) => s.id));
            const localOnly = prev.filter(
              (s) => !serverIds.has(s.id) && (s.messages.length > 0 || s.id === activeSessionId)
            );
            const merged = [...localOnly, ...serverSessions];
            return merged.length > 0 ? merged : prev;
          });
        } catch {
          // Offline or backend starting up
        }
      })();

      await Promise.all([healthTask, authAndHistoryTask, minSplash]);
      if (!cancelled) {
        setIsBooting(false);
      }
    }

    loadInitialData();
    return () => {
      cancelled = true;
    };
  }, []);

  // Auto-grow composer textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [input, isEmptyChat]);

  // Scroll to bottom when messages change (unless user scrolled up)
  useEffect(() => {
    const scroller = chatScrollRef.current;
    if (!scroller || isEmptyChat) {
      setShowScrollBottom(false);
      return;
    }
    if (stickToBottomRef.current) {
      scroller.scrollTop = scroller.scrollHeight;
    }
  }, [messages.length, isGenerating, activeSessionId, isEmptyChat]);

  // Focus inputs when search/rename toggles open
  useEffect(() => {
    if (searchOpen) searchInputRef.current?.focus();
  }, [searchOpen]);

  useEffect(() => {
    if (renamingId) {
      renameInputRef.current?.focus();
      renameInputRef.current?.select();
    }
  }, [renamingId]);

  // Close menus on outside click or Escape
  useEffect(() => {
    function handlePointerDown(e: globalThis.MouseEvent) {
      const target = e.target as Node;
      if (modelPopoverRef.current && !modelPopoverRef.current.contains(target)) {
        setModelPopoverOpen(false);
      }
      if (templateMenuRef.current && !templateMenuRef.current.contains(target)) {
        setTemplateMenuOpen(false);
      }
      if (profileMenuRef.current && !profileMenuRef.current.contains(target)) {
        setProfileMenuOpen(false);
      }
      if (!(target as HTMLElement).closest?.(".history-row-menu-wrap")) {
        setMenuOpenId(null);
      }
    }
    function handleKey(e: globalThis.KeyboardEvent) {
      if (e.key === "Escape") {
        setModelPopoverOpen(false);
        setTemplateMenuOpen(false);
        setProfileMenuOpen(false);
        setAuthModalMode(null);
        setUsersModalOpen(false);
        setMenuOpenId(null);
        setRenamingId(null);
        setEditingMsgIdx(null);
        if (recognitionRef.current) {
          voiceCancelledRef.current = true;
          recognitionRef.current.stop();
        }
      }
    }
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKey);
    };
  }, []);

  // Cleanup timers, speech synthesis, recognition, and pending fetch on unmount
  useEffect(() => {
    return () => {
      if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
      if (voiceErrorTimerRef.current) window.clearTimeout(voiceErrorTimerRef.current);
      abortControllerRef.current?.abort();
      window.speechSynthesis?.cancel();
      if (recognitionRef.current) {
        voiceCancelledRef.current = true;
        recognitionRef.current.abort();
      }
    };
  }, []);

  function showVoiceError(msg: string) {
    setVoiceError(msg);
    if (voiceErrorTimerRef.current) window.clearTimeout(voiceErrorTimerRef.current);
    voiceErrorTimerRef.current = window.setTimeout(() => setVoiceError(null), 4500);
  }

  function stopVoiceInput(cancel = false) {
    voiceCancelledRef.current = cancel;
    const rec = recognitionRef.current;
    if (rec) {
      if (cancel) {
        rec.abort();
        setInput(voiceBaseInputRef.current);
        voiceTranscriptRef.current = "";
        recognitionRef.current = null;
        setIsListening(false);
      } else {
        rec.stop();
      }
    } else {
      setIsListening(false);
    }
  }

  function startVoiceInput() {
    if (isGenerating) return;
    if (isListening) {
      stopVoiceInput(false);
      return;
    }

    const SpeechRecognitionCtor =
      window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognitionCtor) {
      showVoiceError("Voice input isn't supported in this browser. Try Chrome, Edge, or Safari.");
      return;
    }

    stopSpeaking();
    setVoiceError(null);
    voiceCancelledRef.current = false;
    voiceTranscriptRef.current = "";
    voiceBaseInputRef.current = input;

    try {
      const recognition = new SpeechRecognitionCtor();
      const speechLocale =
        LANGUAGE_OPTIONS.find((l) => l.code === language)?.speech || navigator.language || "en-US";
      recognition.lang = speechLocale;
      recognition.continuous = false;
      recognition.interimResults = true;

      recognition.onstart = () => {
        setIsListening(true);
      };

      recognition.onresult = (event) => {
        let finalText = "";
        let interimText = "";
        for (let i = 0; i < event.results.length; i++) {
          const chunk = event.results[i][0]?.transcript ?? "";
          if (event.results[i].isFinal) {
            finalText += chunk;
          } else {
            interimText += chunk;
          }
        }
        const combined = `${finalText}${interimText}`.trim();
        voiceTranscriptRef.current = combined;
        const prefix = voiceBaseInputRef.current.trim();
        setInput(prefix && combined ? `${prefix} ${combined}` : combined || prefix);
      };

      recognition.onerror = (event) => {
        voiceCancelledRef.current = true;
        if (event.error === "not-allowed" || event.error === "service-not-allowed") {
          showVoiceError("Microphone access denied. Allow mic permission in your browser.");
        } else if (event.error === "audio-capture") {
          showVoiceError("No microphone found. Please connect a microphone and try again.");
        } else if (event.error === "no-speech") {
          showVoiceError("No speech detected. Tap the mic and try speaking again.");
        } else if (event.error !== "aborted") {
          showVoiceError("Couldn't capture voice input. Please try again.");
        }
      };

      recognition.onend = () => {
        recognitionRef.current = null;
        setIsListening(false);
        const captured = voiceTranscriptRef.current.trim();
        const base = voiceBaseInputRef.current.trim();
        const finalPrompt = base && captured ? `${base} ${captured}` : captured;
        voiceTranscriptRef.current = "";
        if (!voiceCancelledRef.current && finalPrompt) {
          sendMessageRef.current(finalPrompt, { fromVoice: true });
        }
      };

      recognitionRef.current = recognition;
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      showVoiceError("Could not start microphone. Please try again.");
    }
  }

  function stopSpeaking() {
    window.speechSynthesis?.cancel();
    setSpeakingKey(null);
  }

  async function refreshHistoryFor(nextUser: AuthUser | null) {
    try {
      const res = await fetch("/history");
      if (res.ok) {
        const serverSessions = (await res.json()) as ChatSession[];
        if (Array.isArray(serverSessions) && serverSessions.length > 0) {
          setSessions(serverSessions);
          setActiveSessionId(serverSessions[0].id);
          return;
        }
      }
    } catch {
      // Fall back to local cache
    }
    const fresh = createEmptySession();
    const cached = loadSessionsFor(nextUser?.id);
    if (cached.sessions.length > 0 && cached.sessions.some((s) => s.messages.length > 0)) {
      setSessions(cached.sessions);
      setActiveSessionId(cached.activeSessionId);
    } else {
      setSessions([fresh]);
      setActiveSessionId(fresh.id);
    }
  }

  async function handleAuthSuccess(loggedInUser: AuthUser) {
    setAuthModalMode(null);
    setProfileMenuOpen(false);
    setUser(loggedInUser);
    stopSpeaking();
    stopVoiceInput(true);
    await refreshHistoryFor(loggedInUser);
  }

  async function handleLogout() {
    setProfileMenuOpen(false);
    stopSpeaking();
    stopVoiceInput(true);
    abortControllerRef.current?.abort();
    setIsGenerating(false);
    try {
      await fetch("/auth/logout", { method: "POST" });
    } catch {
      // Ignore network error on logout
    }
    setUser(null);
    await refreshHistoryFor(null);
  }

  function handleScroll() {
    const el = chatScrollRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const atBottom = distanceFromBottom < 90;
    stickToBottomRef.current = atBottom;
    setShowScrollBottom(!atBottom && !isEmptyChat);
  }

  function scrollToBottom() {
    const el = chatScrollRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    setShowScrollBottom(false);
  }

  function handleNewChat() {
    stopSpeaking();
    stopVoiceInput(true);
    abortControllerRef.current?.abort();
    setIsGenerating(false);
    setEditingMsgIdx(null);

    // Reuse an already-empty active chat if present
    if (activeSession && activeSession.messages.length === 0) {
      setInput("");
      textareaRef.current?.focus();
      if (window.innerWidth <= 768) setSidebarOpen(false);
      return;
    }

    const created = createEmptySession();
    setSessions((prev) => [created, ...prev]);
    setActiveSessionId(created.id);
    setInput("");
    if (window.innerWidth <= 768) setSidebarOpen(false);
    window.setTimeout(() => textareaRef.current?.focus(), 0);
  }

  function handleSelectSession(id: string) {
    stopSpeaking();
    stopVoiceInput(true);
    setEditingMsgIdx(null);
    setMenuOpenId(null);
    setActiveSessionId(id);
    stickToBottomRef.current = true;
    if (window.innerWidth <= 768) setSidebarOpen(false);
  }

  async function handleDeleteSession(id: string) {
    setMenuOpenId(null);
    stopSpeaking();

    const remaining = sessions.filter((s) => s.id !== id);
    if (remaining.length === 0) {
      const fresh = createEmptySession();
      setSessions([fresh]);
      setActiveSessionId(fresh.id);
    } else {
      setSessions(remaining);
      if (activeSessionId === id) {
        setActiveSessionId(remaining[0].id);
      }
    }

    try {
      await fetch(`/history/${encodeURIComponent(id)}`, { method: "DELETE" });
    } catch {
      // Ignore network error on delete
    }
  }

  async function handleClearAllChats() {
    setModelPopoverOpen(false);
    stopSpeaking();
    abortControllerRef.current?.abort();
    setIsGenerating(false);
    const fresh = createEmptySession();
    setSessions([fresh]);
    setActiveSessionId(fresh.id);
    try {
      await fetch("/history", { method: "DELETE" });
    } catch {
      // Ignore network error
    }
  }

  function startRename(session: ChatSession) {
    setMenuOpenId(null);
    setRenamingId(session.id);
    setRenameDraft(session.title);
  }

  async function commitRename(id: string) {
    const trimmed = renameDraft.trim();
    setRenamingId(null);
    if (!trimmed) return;
    setSessions((prev) =>
      prev.map((s) => (s.id === id ? { ...s, title: trimmed, updated_at: Date.now() } : s))
    );
    try {
      await fetch(`/history/${encodeURIComponent(id)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: trimmed }),
      });
    } catch {
      // Keep local rename even if offline
    }
  }

  function stopGenerating() {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsGenerating(false);
  }

  async function sendMessage(
    rawText: string,
    options?: { regenerate?: boolean; truncateToIndex?: number; fromVoice?: boolean }
  ) {
    const trimmed = rawText.trim();
    if (!trimmed || !activeSession) return;
    if (isGenerating) return;

    stopSpeaking();
    const targetId = activeSession.id;
    const now = Date.now();
    const isRegenerate = Boolean(options?.regenerate);
    const speakReply = Boolean(options?.fromVoice && autoSpeakVoice);
    const assistantMsgIdx =
      typeof options?.truncateToIndex === "number"
        ? options.truncateToIndex + 1
        : isRegenerate
          ? Math.max(activeSession.messages.length - 1, 0)
          : activeSession.messages.length + 1;

    if (!isRegenerate) setInput("");
    setTemplateMenuOpen(false);
    setEditingMsgIdx(null);
    setIsGenerating(true);
    stickToBottomRef.current = true;

    setSessions((prev) => {
      const updated = prev.map((s) => {
        if (s.id !== targetId) return s;
        let nextMessages = [...s.messages];
        if (typeof options?.truncateToIndex === "number") {
          nextMessages = nextMessages.slice(0, options.truncateToIndex);
        } else if (
          isRegenerate &&
          nextMessages.length > 0 &&
          nextMessages[nextMessages.length - 1].role === "assistant"
        ) {
          nextMessages = nextMessages.slice(0, -1);
        }
        if (!isRegenerate) {
          nextMessages.push({ role: "user", content: trimmed });
        }
        return {
          ...s,
          title:
            s.messages.length === 0 || options?.truncateToIndex === 0
              ? makeTitle(trimmed)
              : s.title,
          messages: nextMessages,
          updated_at: now,
        };
      });
      // Move active session to top of list like ChatGPT
      const idx = updated.findIndex((s) => s.id === targetId);
      if (idx > 0) {
        const [item] = updated.splice(idx, 1);
        updated.unshift(item);
      }
      return updated;
    });

    const controller = new AbortController();
    abortControllerRef.current = controller;

    try {
      const formData = new FormData();
      formData.append("msg", trimmed);
      formData.append("session_id", targetId);
      formData.append("language", language);
      if (isRegenerate) formData.append("regenerate", "true");

      const res = await fetch("/get", {
        method: "POST",
        body: formData,
        signal: controller.signal,
      });

      const bodyText = await res.text();
      if (!res.ok) {
        throw new Error(bodyText || `Server returned ${res.status}`);
      }

      setBackendOnline(true);
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                updated_at: Date.now(),
                messages: [...s.messages, { role: "assistant", content: bodyText }],
              }
            : s
        )
      );

      if (speakReply) {
        speakText(bodyText, `${targetId}-${assistantMsgIdx}`);
      }
    } catch (err) {
      if ((err as DOMException)?.name === "AbortError") {
        return;
      }
      const message =
        err instanceof Error && err.message
          ? err.message
          : "Sorry, an error occurred while getting a response. Please try again.";
      setSessions((prev) =>
        prev.map((s) =>
          s.id === targetId
            ? {
                ...s,
                messages: [
                  ...s.messages,
                  { role: "assistant", content: message, error: true },
                ],
              }
            : s
        )
      );
    } finally {
      if (abortControllerRef.current === controller) {
        abortControllerRef.current = null;
        setIsGenerating(false);
      }
      window.setTimeout(() => textareaRef.current?.focus(), 0);
    }
  }

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (isGenerating) {
      stopGenerating();
      return;
    }
    sendMessage(input);
  }

  function handleKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isGenerating) sendMessage(input);
    }
  }

  function handleCopy(text: string, key: string) {
    navigator.clipboard
      ?.writeText(text)
      .then(() => {
        setCopiedKey(key);
        if (copyTimerRef.current) window.clearTimeout(copyTimerRef.current);
        copyTimerRef.current = window.setTimeout(() => setCopiedKey(null), 1500);
      })
      .catch(() => {});
  }

  // Keep ref pointed at the latest sendMessage for SpeechRecognition callbacks
  sendMessageRef.current = sendMessage;

  function speakText(text: string, key: string) {
    if (!("speechSynthesis" in window)) return;
    stopSpeaking();
    const plain = text.replace(/[#>*_`]/g, "").replace(/\s+/g, " ").trim();
    if (!plain) return;
    const utterance = new SpeechSynthesisUtterance(plain);
    utterance.lang =
      LANGUAGE_OPTIONS.find((l) => l.code === language)?.speech || "en-US";
    utterance.rate = 1;
    utterance.onend = () => setSpeakingKey(null);
    utterance.onerror = () => setSpeakingKey(null);
    setSpeakingKey(key);
    window.speechSynthesis.speak(utterance);
  }

  function handleReadAloud(text: string, key: string) {
    if (!("speechSynthesis" in window)) return;
    if (speakingKey === key) {
      stopSpeaking();
      return;
    }
    speakText(text, key);
  }

  function handleRegenerate(assistantIdx: number) {
    if (isGenerating) return;
    // Only regenerate using the preceding user prompt
    const prevUser = messages[assistantIdx - 1];
    if (!prevUser || prevUser.role !== "user") return;
    const isLast = assistantIdx === messages.length - 1;
    sendMessage(prevUser.content, {
      regenerate: isLast,
      truncateToIndex: isLast ? undefined : assistantIdx - 1,
    });
  }

  function commitUserEdit(msgIdx: number) {
    const trimmed = editDraft.trim();
    if (!trimmed) return;
    sendMessage(trimmed, { truncateToIndex: msgIdx });
  }

  // Filter and group sessions for ChatGPT-style sidebar
  const groupedSessions = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const filtered = q
      ? sessions.filter(
          (s) =>
            s.title.toLowerCase().includes(q) ||
            s.messages.some((m) => m.content.toLowerCase().includes(q))
        )
      : sessions;

    const groups = new Map<string, ChatSession[]>();
    for (const s of filtered) {
      const label = getDateGroup(s.updated_at);
      const list = groups.get(label) ?? [];
      list.push(s);
      groups.set(label, list);
    }
    return GROUP_ORDER.filter((label) => groups.has(label)).map((label) => ({
      label,
      items: groups.get(label)!,
    }));
  }, [sessions, searchQuery]);

  function renderComposer() {
    return (
      <div className="composer-container">
        {voiceError && (
          <div className="voice-error-banner" role="alert">
            <span>{voiceError}</span>
            <button
              type="button"
              className="voice-error-close"
              aria-label="Dismiss voice notice"
              onClick={() => setVoiceError(null)}
            >
              <CloseIcon size={13} />
            </button>
          </div>
        )}

        <form className={`composer ${isListening ? "listening" : ""}`} onSubmit={handleSubmit}>
          {isListening && (
            <div className="voice-live-bar">
              <div className="voice-live-left">
                <span className="voice-bars" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                  <span />
                </span>
                <span className="voice-live-label">Listening... speak your question</span>
              </div>
              <div className="voice-live-actions">
                <button
                  type="button"
                  className={`voice-mini-btn ${autoSpeakVoice ? "active" : ""}`}
                  title={
                    autoSpeakVoice
                      ? "Auto-read reply aloud: ON"
                      : "Auto-read reply aloud: OFF"
                  }
                  aria-label="Toggle automatic voice reply"
                  onClick={() => setAutoSpeakVoice((prev) => !prev)}
                >
                  {autoSpeakVoice ? <SpeakerIcon size={14} /> : <StopCircleIcon size={14} />}
                  <span>{autoSpeakVoice ? "Reply aloud" : "Muted"}</span>
                </button>
                <button
                  type="button"
                  className="voice-mini-btn"
                  onClick={() => stopVoiceInput(true)}
                >
                  Cancel
                </button>
              </div>
            </div>
          )}

          <div className="composer-input-row">
            <div className="template-menu-wrap" ref={templateMenuRef}>
              <button
                type="button"
                className="composer-icon-btn"
                title="Quick medical prompts"
                aria-label="Quick medical prompts"
                onClick={() => setTemplateMenuOpen((prev) => !prev)}
              >
                <PlusIcon size={19} />
              </button>
              {templateMenuOpen && (
                <div className="popover-menu composer-popover">
                  <div className="popover-heading">Quick templates</div>
                  {TOPIC_TEMPLATES.map((tpl) => (
                    <button
                      key={tpl.label}
                      type="button"
                      className="popover-item"
                      onClick={() => {
                        setInput(tpl.prefix);
                        setTemplateMenuOpen(false);
                        window.setTimeout(() => textareaRef.current?.focus(), 0);
                      }}
                    >
                      <SparklesIcon size={14} />
                      <span>{tpl.label}</span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder={
                isListening
                  ? "Speak now..."
                  : "Ask anything about health or medicine..."
              }
              autoComplete="off"
            />

            <button
              type="button"
              className={`composer-icon-btn mic-btn ${isListening ? "listening" : ""}`}
              onClick={startVoiceInput}
              disabled={isGenerating}
              aria-label={isListening ? "Stop listening and send" : "Voice input"}
              title={isListening ? "Stop & send" : "Speak your question"}
            >
              {isListening ? <CheckIcon size={18} /> : <MicIcon size={19} />}
            </button>

            {isGenerating ? (
              <button
                type="button"
                className="send-btn stop"
                onClick={stopGenerating}
                aria-label="Stop generating"
                title="Stop generating"
              >
                <StopIcon size={12} />
              </button>
            ) : (
              <button
                type="submit"
                className="send-btn"
                disabled={input.trim().length === 0}
                aria-label="Send message"
                title="Send message"
              >
                <ArrowUpIcon size={18} />
              </button>
            )}
          </div>
        </form>
      </div>
    );
  }

  if (isBooting) {
    return (
      <div className="boot-screen" role="status" aria-label="Loading Medic-ChatBot">
        <div className="boot-logo">
          <BrandMark size={46} />
        </div>
      </div>
    );
  }

  return (
    <div className="app-shell app-shell-enter">
      {sidebarOpen && (
        <div
          className="sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside className={`sidebar ${sidebarOpen ? "open" : "collapsed"}`}>
        <div className="sidebar-top">
          <button
            type="button"
            className="icon-btn"
            aria-label="Close sidebar"
            title="Close sidebar"
            onClick={() => setSidebarOpen(false)}
          >
            <SidebarIcon size={20} />
          </button>
          <div className="sidebar-top-actions">
            <button
              type="button"
              className="icon-btn"
              aria-label="Search chats"
              title="Search chats"
              onClick={() => setSearchOpen((prev) => !prev)}
            >
              <SearchIcon size={18} />
            </button>
            <button
              type="button"
              className="icon-btn"
              aria-label="New chat"
              title="New chat"
              onClick={handleNewChat}
            >
              <ComposeIcon size={19} />
            </button>
          </div>
        </div>

        <div className="sidebar-quick">
          <button type="button" className="sidebar-nav-btn" onClick={handleNewChat}>
            <ComposeIcon size={17} />
            <span>New chat</span>
          </button>
          {searchOpen && (
            <div className="sidebar-search-box">
              <SearchIcon size={15} />
              <input
                ref={searchInputRef}
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search chats..."
              />
              {searchQuery && (
                <button
                  type="button"
                  className="search-clear"
                  aria-label="Clear search"
                  onClick={() => setSearchQuery("")}
                >
                  <CloseIcon size={13} />
                </button>
              )}
            </div>
          )}
        </div>

        <nav className="chat-history" aria-label="Chat history">
          {groupedSessions.length === 0 ? (
            <div className="history-empty">No matching chats</div>
          ) : (
            groupedSessions.map((group) => (
              <div key={group.label} className="history-group">
                <div className="sidebar-section-label">{group.label}</div>
                {group.items.map((session) => {
                  const isActive = session.id === activeSession?.id;
                  const isRenaming = renamingId === session.id;
                  return (
                    <div
                      key={session.id}
                      className={`history-row ${isActive ? "active" : ""}`}
                    >
                      {isRenaming ? (
                        <input
                          ref={renameInputRef}
                          className="history-rename-input"
                          value={renameDraft}
                          onChange={(e) => setRenameDraft(e.target.value)}
                          onBlur={() => commitRename(session.id)}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") commitRename(session.id);
                            if (e.key === "Escape") setRenamingId(null);
                          }}
                        />
                      ) : (
                        <>
                          <button
                            type="button"
                            className="history-title-btn"
                            onClick={() => handleSelectSession(session.id)}
                            title={session.title}
                          >
                            {session.title}
                          </button>
                          <div className="history-row-menu-wrap">
                            <button
                              type="button"
                              className={`history-more-btn ${
                                menuOpenId === session.id ? "visible" : ""
                              }`}
                              aria-label="Chat options"
                              onClick={(e) => {
                                e.stopPropagation();
                                setMenuOpenId((prev) =>
                                  prev === session.id ? null : session.id
                                );
                              }}
                            >
                              <MoreIcon size={15} />
                            </button>
                            {menuOpenId === session.id && (
                              <div className="popover-menu history-popover">
                                <button
                                  type="button"
                                  className="popover-item"
                                  onClick={() => startRename(session)}
                                >
                                  <EditIcon size={14} />
                                  <span>Rename</span>
                                </button>
                                <button
                                  type="button"
                                  className="popover-item danger"
                                  onClick={() => handleDeleteSession(session.id)}
                                >
                                  <TrashIcon size={14} />
                                  <span>Delete</span>
                                </button>
                              </div>
                            )}
                          </div>
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            ))
          )}
        </nav>

        <div className="sidebar-footer" ref={profileMenuRef}>
          {profileMenuOpen && (
            <div className="popover-menu profile-popover">
              {user && (
                <>
                  <div className="profile-popover-header">
                    <div className="profile-popover-email">
                      {user.email || user.phone || user.identifier}
                    </div>
                  </div>
                  <div className="popover-divider" />
                </>
              )}
              <button
                type="button"
                className="popover-item"
                onClick={() => {
                  setTheme((prev) => (prev === "dark" ? "light" : "dark"));
                  setProfileMenuOpen(false);
                }}
              >
                {theme === "dark" ? <SunIcon size={15} /> : <MoonIcon size={15} />}
                <span>Switch to {theme === "dark" ? "light" : "dark"} mode</span>
              </button>
              <button
                type="button"
                className="popover-item danger"
                onClick={() => {
                  setProfileMenuOpen(false);
                  handleClearAllChats();
                }}
              >
                <TrashIcon size={15} />
                <span>Clear chats</span>
              </button>
              <div className="popover-divider" />
              {user ? (
                <button
                  type="button"
                  className="popover-item"
                  onClick={handleLogout}
                >
                  <LogOutIcon size={15} />
                  <span>Log out</span>
                </button>
              ) : (
                <button
                  type="button"
                  className="popover-item"
                  onClick={() => {
                    setProfileMenuOpen(false);
                    setAuthModalMode("login");
                  }}
                >
                  <LogInIcon size={15} />
                  <span>Log in / Sign up</span>
                </button>
              )}
            </div>
          )}

          <button
            type="button"
            className="profile-row profile-btn"
            onClick={() => setProfileMenuOpen((prev) => !prev)}
            aria-expanded={profileMenuOpen}
          >
            <div className={`profile-avatar ${user ? "user-initials" : ""}`}>
              {user ? getInitials(user.name) : <BrandMark size={16} />}
            </div>
            <div className="profile-meta">
              <span className="profile-name">{user ? user.name : "Guest"}</span>
              <span className="profile-sub">
                {user
                  ? modelInfo.label
                  : backendOnline === false
                    ? "Offline"
                    : "Sign in to sync chats"}
              </span>
            </div>
            <span
              className={`status-indicator ${
                backendOnline === false ? "offline" : "online"
              }`}
              title={backendOnline === false ? "Backend unreachable" : "Connected"}
            />
          </button>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="Open sidebar"
                  title="Open sidebar"
                  onClick={() => setSidebarOpen(true)}
                >
                  <SidebarIcon size={20} />
                </button>
                <button
                  type="button"
                  className="icon-btn"
                  aria-label="New chat"
                  title="New chat"
                  onClick={handleNewChat}
                >
                  <ComposeIcon size={19} />
                </button>
              </>
            )}

            <div className="model-selector-wrap" ref={modelPopoverRef}>
              <button
                type="button"
                className="model-selector-btn"
                onClick={() => setModelPopoverOpen((prev) => !prev)}
                aria-expanded={modelPopoverOpen}
              >
                <BrandMark size={19} className="header-brand-mark" />
                <span>Medic-ChatBot</span>
                <ChevronDownIcon size={16} />
              </button>

              {modelPopoverOpen && (
                <div className="popover-menu model-popover">
                  <div className="model-card">
                    <div className="model-card-icon">
                      <BrandMark size={17} />
                    </div>
                    <div>
                      <div className="model-card-title">{modelInfo.label}</div>
                      <div className="model-card-desc">
                        {modelInfo.provider} · Gale Encyclopedia RAG
                      </div>
                    </div>
                  </div>
                  <div className="popover-divider" />
                  <label className="popover-lang-row">
                    <span className="popover-lang-label">
                      <GlobeIcon size={15} />
                      <span>Language</span>
                    </span>
                    <select
                      value={language}
                      onChange={(e) => setLanguage(e.target.value)}
                      className="popover-lang-select"
                    >
                      {LANGUAGE_OPTIONS.map((opt) => (
                        <option key={opt.code} value={opt.code}>
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </label>
                  <button
                    type="button"
                    className="popover-item"
                    onClick={() => {
                      setModelPopoverOpen(false);
                      setUsersModalOpen(true);
                    }}
                  >
                    <UsersIcon size={15} />
                    <span>View registered users</span>
                  </button>
                  <button
                    type="button"
                    className="popover-item"
                    onClick={() => {
                      setTheme((prev) => (prev === "dark" ? "light" : "dark"));
                      setModelPopoverOpen(false);
                    }}
                  >
                    {theme === "dark" ? <SunIcon size={15} /> : <MoonIcon size={15} />}
                    <span>Switch to {theme === "dark" ? "light" : "dark"} mode</span>
                  </button>
                  <button
                    type="button"
                    className="popover-item danger"
                    onClick={handleClearAllChats}
                  >
                    <TrashIcon size={15} />
                    <span>Clear all chats</span>
                  </button>
                </div>
              )}
            </div>
          </div>

          <div className="topbar-right">
            {language !== "en" && (
              <button
                type="button"
                className="lang-pill-btn"
                title="Change response language"
                onClick={() => setModelPopoverOpen(true)}
              >
                <GlobeIcon size={14} />
                <span>{LANGUAGE_OPTIONS.find((l) => l.code === language)?.code.toUpperCase()}</span>
              </button>
            )}
            {!user && (
              <div className="auth-header-btns">
                <button
                  type="button"
                  className="header-login-btn"
                  onClick={() => setAuthModalMode("login")}
                >
                  Log in
                </button>
                <button
                  type="button"
                  className="header-signup-btn"
                  onClick={() => setAuthModalMode("signup")}
                >
                  Sign up
                </button>
              </div>
            )}
            <button
              type="button"
              className="icon-btn"
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <SunIcon size={19} /> : <MoonIcon size={19} />}
            </button>
          </div>
        </header>

        {isEmptyChat ? (
          <section className="welcome-view">
            <div className="welcome-inner">
              <div className="welcome-logo-mark" aria-hidden="true">
                <BrandMark size={44} />
              </div>
              <h1>What can I help with?</h1>
              <div className="welcome-composer-wrap">{renderComposer()}</div>
              <div className="quick-chips">
                {QUICK_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    className="quick-chip"
                    onClick={() => sendMessage(item.prompt)}
                  >
                    <SparklesIcon size={14} />
                    <span>{item.label}</span>
                  </button>
                ))}
              </div>
            </div>
            <p className="disclaimer welcome-disclaimer">
              Medic-ChatBot provides reference information only and can make mistakes.
              Always consult a qualified healthcare professional.
            </p>
          </section>
        ) : (
          <>
            <section
              className="chat-scroll"
              ref={chatScrollRef}
              onScroll={handleScroll}
            >
              <div className="messages-container">
                {messages.map((msg, idx) => {
                  const key = `${activeSession.id}-${idx}`;
                  const isEditingThis = editingMsgIdx === idx;

                  return (
                    <div key={key} className={`message-row ${msg.role}`}>
                      {msg.role === "assistant" && (
                        <div className="bot-avatar" aria-hidden="true">
                          <BrandMark size={16} />
                        </div>
                      )}

                      <div className={`message-body ${msg.error ? "error" : ""}`}>
                        {msg.role === "user" ? (
                          isEditingThis ? (
                            <div className="edit-box">
                              <textarea
                                value={editDraft}
                                onChange={(e) => setEditDraft(e.target.value)}
                                rows={3}
                                autoFocus
                              />
                              <div className="edit-actions">
                                <button
                                  type="button"
                                  className="btn-secondary"
                                  onClick={() => setEditingMsgIdx(null)}
                                >
                                  Cancel
                                </button>
                                <button
                                  type="button"
                                  className="btn-primary"
                                  disabled={!editDraft.trim()}
                                  onClick={() => commitUserEdit(idx)}
                                >
                                  Send
                                </button>
                              </div>
                            </div>
                          ) : (
                            <>
                              <div className="user-bubble">{msg.content}</div>
                              <div className="msg-actions user-actions">
                                <button
                                  type="button"
                                  className="action-icon-btn"
                                  title="Copy"
                                  aria-label="Copy message"
                                  onClick={() => handleCopy(msg.content, key)}
                                >
                                  {copiedKey === key ? (
                                    <CheckIcon size={15} />
                                  ) : (
                                    <CopyIcon size={15} />
                                  )}
                                </button>
                                <button
                                  type="button"
                                  className="action-icon-btn"
                                  title="Edit message"
                                  aria-label="Edit message"
                                  onClick={() => {
                                    setEditingMsgIdx(idx);
                                    setEditDraft(msg.content);
                                  }}
                                >
                                  <EditIcon size={14} />
                                </button>
                              </div>
                            </>
                          )
                        ) : (
                          <>
                            <MarkdownMessage content={msg.content} />
                            <div className="msg-actions assistant-actions">
                              <button
                                type="button"
                                className="action-icon-btn"
                                title="Copy"
                                aria-label="Copy response"
                                onClick={() => handleCopy(msg.content, key)}
                              >
                                {copiedKey === key ? (
                                  <CheckIcon size={15} />
                                ) : (
                                  <CopyIcon size={15} />
                                )}
                              </button>
                              {idx > 0 && messages[idx - 1]?.role === "user" && (
                                <button
                                  type="button"
                                  className="action-icon-btn"
                                  title="Regenerate response"
                                  aria-label="Regenerate response"
                                  disabled={isGenerating}
                                  onClick={() => handleRegenerate(idx)}
                                >
                                  <RefreshIcon size={15} />
                                </button>
                              )}
                              <button
                                type="button"
                                className="action-icon-btn"
                                title={speakingKey === key ? "Stop reading" : "Read aloud"}
                                aria-label={
                                  speakingKey === key ? "Stop reading" : "Read aloud"
                                }
                                onClick={() => handleReadAloud(msg.content, key)}
                              >
                                {speakingKey === key ? (
                                  <StopCircleIcon size={15} />
                                ) : (
                                  <SpeakerIcon size={15} />
                                )}
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}

                {isGenerating && (
                  <div className="message-row assistant">
                    <div className="bot-avatar" aria-hidden="true">
                      <BrandMark size={16} />
                    </div>
                    <div className="message-body">
                      <div className="thinking-indicator" aria-label="Generating response">
                        <span className="thinking-orb" />
                        <span className="thinking-text">Thinking</span>
                      </div>
                    </div>
                  </div>
                )}
              </div>

            </section>

            <footer className="composer-wrap">
              {showScrollBottom && (
                <button
                  type="button"
                  className="scroll-bottom-btn"
                  aria-label="Scroll to bottom"
                  onClick={scrollToBottom}
                >
                  <ArrowDownIcon size={18} />
                </button>
              )}
              {renderComposer()}
              <p className="disclaimer">
                Medic-ChatBot can make mistakes. Check important medical info with a doctor.
              </p>
            </footer>
          </>
        )}
      </main>

      {authModalMode && (
        <AuthModal
          initialMode={authModalMode}
          onSuccess={handleAuthSuccess}
          onClose={() => setAuthModalMode(null)}
        />
      )}

      {usersModalOpen && <UsersModal onClose={() => setUsersModalOpen(false)} />}
    </div>
  );
}
