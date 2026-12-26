export type Role = "user" | "assistant";

export interface ChatMessage {
  role: Role;
  content: string;
  error?: boolean;
}

export interface ChatSession {
  id: string;
  title: string;
  messages: ChatMessage[];
  updated_at?: number;
}

export interface ModelInfo {
  provider: string;
  model: string;
  label: string;
}

export interface AuthUser {
  id: string;
  name: string;
  email?: string;
  phone?: string;
  identifier: string;
}

export interface AdminUserRecord extends AuthUser {
  created_at?: number;
  chat_count?: number;
}

export interface HealthResponse {
  status: string;
  rag_ready?: boolean;
  initializing?: boolean;
  rag_error?: string | null;
  model?: ModelInfo;
}

export interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<{
    isFinal: boolean;
    0: { transcript: string };
  }>;
}

export interface SpeechRecognitionErrorEventLike {
  error: string;
}

export interface SpeechRecognitionLike {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onstart: (() => void) | null;
  onend: (() => void) | null;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: SpeechRecognitionErrorEventLike) => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

export type SpeechRecognitionConstructor = new () => SpeechRecognitionLike;

declare global {
  interface Window {
    SpeechRecognition?: SpeechRecognitionConstructor;
    webkitSpeechRecognition?: SpeechRecognitionConstructor;
  }
}
