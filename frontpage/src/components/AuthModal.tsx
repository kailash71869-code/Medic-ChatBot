import { FormEvent, useState } from "react";
import { AuthUser } from "../types";
import { BrandMark, CloseIcon, EyeIcon, EyeOffIcon } from "./Icons";

interface AuthModalProps {
  initialMode: "login" | "signup";
  onSuccess: (user: AuthUser) => void;
  onClose: () => void;
}

function isValidEmailOrPhone(raw: string): boolean {
  const value = raw.trim();
  if (!value) return false;
  if (value.includes("@")) {
    return /^[^@\s]+@[^@\s]+\.[^@\s]+$/.test(value);
  }
  const digits = value.replace(/[\s\-().]+/g, "");
  return /^\+?\d{7,15}$/.test(digits);
}

export function AuthModal({ initialMode, onSuccess, onClose }: AuthModalProps) {
  const [mode, setMode] = useState<"login" | "signup">(initialMode);
  const [step, setStep] = useState<1 | 2>(1);
  const [identifier, setIdentifier] = useState("");
  const [name, setName] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const isPhoneInput =
    identifier.trim().length > 0 && !identifier.includes("@") && /^[+\d\s\-()]+$/.test(identifier);

  function handleContinueStep(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    if (!isValidEmailOrPhone(identifier)) {
      setError("Please enter a valid email address or phone number (7–15 digits).");
      return;
    }
    setStep(2);
  }

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);

    if (mode === "signup") {
      if (name.trim().length < 2) {
        setError("Please enter your name (at least 2 characters).");
        return;
      }
      if (password.length < 6) {
        setError("Password must be at least 6 characters.");
        return;
      }
      if (password !== confirmPassword) {
        setError("Passwords do not match.");
        return;
      }
    } else if (!password) {
      setError("Please enter your password.");
      return;
    }

    setSubmitting(true);
    try {
      const endpoint = mode === "signup" ? "/auth/signup" : "/auth/login";
      const cleanId = identifier.trim();
      const body =
        mode === "signup"
          ? { name: name.trim(), identifier: cleanId, password }
          : { identifier: cleanId, password };

      const res = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const data = (await res.json().catch(() => ({}))) as {
        user?: AuthUser;
        error?: string;
      };

      if (!res.ok || !data.user) {
        throw new Error(data.error || "Authentication failed. Please try again.");
      }

      onSuccess(data.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  function switchMode(next: "login" | "signup") {
    setMode(next);
    setError(null);
  }

  return (
    <div
      className="auth-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="auth-modal-title"
      onClick={onClose}
    >
      <div className="auth-card" onClick={(e) => e.stopPropagation()}>
        <button
          type="button"
          className="auth-close-btn"
          aria-label="Close"
          onClick={onClose}
        >
          <CloseIcon size={18} />
        </button>

        <div className="auth-logo">
          <BrandMark size={38} />
        </div>
        <h2 id="auth-modal-title">
          {step === 1
            ? mode === "login"
              ? "Welcome back"
              : "Create your account"
            : mode === "login"
              ? "Enter your password"
              : "Finish creating your account"}
        </h2>
        <p className="auth-subtitle">
          {step === 1
            ? "Use your email address or phone number to continue."
            : mode === "login"
              ? "Log in to access your saved Medic-ChatBot conversations."
              : "Save and sync your medical chats across sessions."}
        </p>

        {error && (
          <div className="auth-error" role="alert">
            {error}
          </div>
        )}

        {step === 1 ? (
          <form className="auth-form" onSubmit={handleContinueStep}>
            <label className="auth-field">
              <span>Email address or phone number</span>
              <input
                type="text"
                inputMode={isPhoneInput ? "tel" : "email"}
                value={identifier}
                onChange={(e) => setIdentifier(e.target.value)}
                placeholder="you@example.com or +1 555 010 2020"
                autoComplete="username"
                autoFocus
                required
              />
            </label>

            <button type="submit" className="auth-submit-btn">
              Continue
            </button>
          </form>
        ) : (
          <form className="auth-form" onSubmit={handleSubmit}>
            <div className="auth-identifier-pill">
              <span className="auth-identifier-text">{identifier.trim()}</span>
              <button
                type="button"
                className="auth-edit-id-btn"
                onClick={() => {
                  setStep(1);
                  setError(null);
                }}
              >
                Edit
              </button>
            </div>

            {mode === "signup" && (
              <label className="auth-field">
                <span>Full name</span>
                <input
                  type="text"
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Your name"
                  autoComplete="name"
                  autoFocus
                  required
                />
              </label>
            )}

            <label className="auth-field">
              <span>Password</span>
              <div className="auth-password-wrap">
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === "signup" ? "At least 6 characters" : "Password"}
                  autoComplete={mode === "signup" ? "new-password" : "current-password"}
                  autoFocus={mode === "login"}
                  required
                />
                <button
                  type="button"
                  className="auth-eye-btn"
                  aria-label={showPassword ? "Hide password" : "Show password"}
                  onClick={() => setShowPassword((prev) => !prev)}
                >
                  {showPassword ? <EyeOffIcon size={16} /> : <EyeIcon size={16} />}
                </button>
              </div>
            </label>

            {mode === "signup" && (
              <label className="auth-field">
                <span>Confirm password</span>
                <input
                  type={showPassword ? "text" : "password"}
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Repeat password"
                  autoComplete="new-password"
                  required
                />
              </label>
            )}

            <button type="submit" className="auth-submit-btn" disabled={submitting}>
              {submitting
                ? mode === "login"
                  ? "Logging in..."
                  : "Creating account..."
                : mode === "login"
                  ? "Continue"
                  : "Sign up"}
            </button>
          </form>
        )}

        <div className="auth-switch">
          {mode === "login" ? (
            <>
              Don&apos;t have an account?{" "}
              <button type="button" onClick={() => switchMode("signup")}>
                Sign up
              </button>
            </>
          ) : (
            <>
              Already have an account?{" "}
              <button type="button" onClick={() => switchMode("login")}>
                Log in
              </button>
            </>
          )}
        </div>

        <button type="button" className="auth-guest-btn" onClick={onClose}>
          Stay logged out
        </button>
      </div>
    </div>
  );
}
