import { useEffect, useState } from "react";
import { AdminUserRecord } from "../types";
import { CloseIcon, UsersIcon } from "./Icons";

interface UsersModalProps {
  onClose: () => void;
}

export function UsersModal({ onClose }: UsersModalProps) {
  const [users, setUsers] = useState<AdminUserRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    async function fetchUsers() {
      setLoading(true);
      setError(null);
      try {
        const res = await fetch("/admin/users");
        const data = (await res.json().catch(() => ({}))) as {
          users?: AdminUserRecord[];
          error?: string;
        };
        if (!res.ok) {
          throw new Error(data.error || `Failed to load users (${res.status})`);
        }
        if (!cancelled) {
          setUsers(data.users ?? []);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Could not load users.");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    fetchUsers();
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div
      className="auth-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="users-modal-title"
      onClick={onClose}
    >
      <div className="auth-card users-modal-card" onClick={(e) => e.stopPropagation()}>
        <button type="button" className="auth-close-btn" aria-label="Close" onClick={onClose}>
          <CloseIcon size={18} />
        </button>

        <div className="users-modal-head">
          <UsersIcon size={22} />
          <div>
            <h2 id="users-modal-title">Registered Users</h2>
            <p className="auth-subtitle users-modal-sub">
              {loading ? "Loading accounts..." : `${users.length} account(s) registered`}
            </p>
          </div>
        </div>

        {error && (
          <div className="auth-error" role="alert">
            {error}
          </div>
        )}

        {!loading && !error && users.length === 0 && (
          <p className="users-empty">No users have signed up yet.</p>
        )}

        {!loading && !error && users.length > 0 && (
          <div className="users-list">
            {users.map((u) => (
              <div key={u.id} className="users-row">
                <div className="users-row-main">
                  <div className="users-row-name">{u.name}</div>
                  <div className="users-row-id">{u.email || u.phone || u.identifier}</div>
                </div>
                <div className="users-row-meta">
                  <span className="users-chat-badge">{u.chat_count ?? 0} chats</span>
                  {u.created_at ? (
                    <span className="users-date">
                      {new Date(u.created_at).toLocaleDateString()}
                    </span>
                  ) : null}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
