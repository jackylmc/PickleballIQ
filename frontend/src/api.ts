import type { ExportResult, GameDetail, GameSummary, Settings } from "./types";

async function parse<T>(res: Response): Promise<T> {
  if (res.status === 401) {
    const err = new Error("locked") as Error & { needsPin?: boolean };
    err.needsPin = true;
    throw err;
  }
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || res.statusText);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetch("/api/health").then((res) => parse<{ ok: boolean }>(res)),
  unlock: (pin: string) =>
    fetch("/api/unlock", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin }) }).then((res) => parse<{ ok: boolean }>(res)),
  settings: () => fetch("/api/settings").then((res) => parse<Settings>(res)),
  saveSettings: (body: { my_name?: string; pin?: string }) =>
    fetch("/api/settings", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((res) => parse<Settings>(res)),
  games: () => fetch("/api/games").then((res) => parse<GameSummary[]>(res)),
  game: (id: number) => fetch(`/api/games/${id}`).then((res) => parse<GameDetail>(res)),
  progress: (id: number) => fetch(`/api/games/${id}/progress`).then((res) => parse<GameSummary>(res)),
  renameGame: (id: number, title: string) =>
    fetch(`/api/games/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) }).then((res) => parse<GameDetail>(res)),
  deleteGame: (id: number) => fetch(`/api/games/${id}`, { method: "DELETE" }).then((res) => parse<{ ok: boolean }>(res)),
  patchPlayer: (id: number, body: { name?: string; is_me?: boolean }) =>
    fetch(`/api/players/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((res) => parse<unknown>(res)),
  patchRally: (id: number, body: Record<string, unknown>) =>
    fetch(`/api/rallies/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then((res) => parse<unknown>(res)),
  exportGame: (gameId: number, mode: string) =>
    fetch(`/api/games/${gameId}/export`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ mode }) }).then((res) => parse<ExportResult>(res)),
  importLocal: () => fetch("/api/games/import-local", { method: "POST" }).then((res) => parse<{ id: number }>(res)),
  meStats: () => fetch("/api/stats").then((res) => parse<{ games: number; my_mistakes: number }>(res)),
  upload: async (file: File, title: string) => {
    const data = new FormData();
    data.append("file", file);
    data.append("title", title);
    const res = await fetch("/api/games/upload", { method: "POST", body: data });
    return parse<{ id: number }>(res);
  },
};

export const PHOTOS_FALLBACK = "Saved to Files. In Safari tap the download arrow → Share → Save Video.";

export async function saveToPhotos(url: string, filename: string): Promise<"shared" | "downloaded"> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  const blob = await res.blob();
  const file = new File([blob], filename.endsWith(".mp4") ? filename : `${filename}.mp4`, { type: "video/mp4" });
  const nav = navigator as Navigator & { canShare?: (data: ShareData) => boolean };
  if (nav.canShare && nav.canShare({ files: [file] }) && navigator.share) {
    await navigator.share({ files: [file], title: file.name });
    return "shared";
  }
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = objectUrl;
  link.download = file.name;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(objectUrl);
  return "downloaded";
}
