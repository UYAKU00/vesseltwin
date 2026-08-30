export type SessionPayload = {
  access_token: string;
  token_type?: string;
  username: string;
  role: string;
};

export type SessionUser = {
  username: string;
  role: string;
  active?: boolean;
};

const ACCESS_TOKEN_KEY = "vesseltwin_access_token";
const USERNAME_KEY = "vesseltwin_username";
const ROLE_KEY = "vesseltwin_role";

export function getStoredAccessToken(): string {
  if (typeof window === "undefined") return "";
  return window.sessionStorage.getItem(ACCESS_TOKEN_KEY) || "";
}

export function saveClientSession(payload: SessionPayload): void {
  if (typeof window === "undefined") return;
  window.sessionStorage.setItem(ACCESS_TOKEN_KEY, payload.access_token);
  window.sessionStorage.setItem(USERNAME_KEY, payload.username);
  window.sessionStorage.setItem(ROLE_KEY, payload.role);
}

export function clearClientSession(): void {
  if (typeof window === "undefined") return;
  window.sessionStorage.removeItem(ACCESS_TOKEN_KEY);
  window.sessionStorage.removeItem(USERNAME_KEY);
  window.sessionStorage.removeItem(ROLE_KEY);
}

export function authHeaders(headers?: HeadersInit): Headers {
  const result = new Headers(headers);
  const token = getStoredAccessToken();
  if (token && !result.has("Authorization")) result.set("Authorization", `Bearer ${token}`);
  return result;
}

export function safeReturnTarget(raw: string | null | undefined, fallback = "/"): string {
  if (!raw || !raw.startsWith("/") || raw.startsWith("//")) return fallback;
  return raw;
}

export function loginHref(next = "/"): string {
  return `/login?next=${encodeURIComponent(safeReturnTarget(next))}`;
}
