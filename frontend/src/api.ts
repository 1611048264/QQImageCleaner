const TOKEN_KEY = "qqvault_access_token";

export function getStoredToken(): string {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function setStoredToken(token: string): void {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

export async function apiFetch<T = any>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers || {});
  const token = getStoredToken();
  if (token) {
    headers.set("x-access-token", token);
  }
  if (init.body && !(init.body instanceof FormData) && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const resp = await fetch(path, { ...init, headers });
  if (!resp.ok) {
    let msg = `请求失败 (${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return resp.json();
}

export function thumbUrl(id: number): string {
  const t = getStoredToken();
  return `/api/images/${id}/thumb${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

export function previewUrl(id: number): string {
  const t = getStoredToken();
  return `/api/images/${id}/preview${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

export function originalUrl(id: number): string {
  const t = getStoredToken();
  return `/api/images/${id}/original${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}

export function sampleItemImgUrl(itemId: number): string {
  const t = getStoredToken();
  return `/api/samples/items/${itemId}/image${t ? `?token=${encodeURIComponent(t)}` : ""}`;
}
