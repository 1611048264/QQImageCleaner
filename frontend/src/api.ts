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

let activeLibraryCacheKey = "";

export function setActiveLibraryCacheKey(key: string): void {
  activeLibraryCacheKey = (key || "").trim();
}

export function getActiveLibraryCacheKey(): string {
  return activeLibraryCacheKey;
}

function buildMediaUrl(path: string, extra?: Record<string, string>): string {
  const params = new URLSearchParams();
  if (activeLibraryCacheKey) params.set("lib", activeLibraryCacheKey);
  const t = getStoredToken();
  if (t) params.set("token", t);
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (v) params.set(k, v);
    }
  }
  const qs = params.toString();
  return qs ? `${path}?${qs}` : path;
}

export function thumbUrl(id: number): string {
  return buildMediaUrl(`/api/images/${id}/thumb`);
}

export function previewUrl(id: number): string {
  return buildMediaUrl(`/api/images/${id}/preview`);
}

export function originalUrl(id: number, opts?: { download?: boolean; compat?: boolean }): string {
  const extra: Record<string, string> = {};
  if (opts?.download) extra.download = "true";
  if (opts?.compat) extra.compat = "true";
  return buildMediaUrl(`/api/images/${id}/original`, extra);
}

export function embeddedVideoUrl(id: number, opts?: { download?: boolean }): string {
  const extra: Record<string, string> = {};
  if (opts?.download) extra.download = "true";
  return buildMediaUrl(`/api/images/${id}/embedded-video`, extra);
}

export function hdrGainmapUrl(id: number, opts?: { download?: boolean }): string {
  const extra: Record<string, string> = {};
  if (opts?.download) extra.download = "true";
  return buildMediaUrl(`/api/images/${id}/hdr-gainmap`, extra);
}

export function pairedVideoUrl(id: number, opts?: { download?: boolean }): string {
  const extra: Record<string, string> = {};
  if (opts?.download) extra.download = "true";
  return buildMediaUrl(`/api/images/${id}/paired-video`, extra);
}

export function sampleItemImgUrl(itemId: number): string {
  return buildMediaUrl(`/api/samples/items/${itemId}/image`);
}

export function authMediaUrl(path: string): string {
  if (!path) return "";
  return buildMediaUrl(path);
}
