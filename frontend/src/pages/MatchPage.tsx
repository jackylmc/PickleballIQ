import { ChevronLeft } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { api, PHOTOS_FALLBACK, saveToPhotos } from "../api";
import VideoPlayer from "../components/VideoPlayer";
import type { GameDetail, Rally } from "../types";
import { fmt } from "../types";

const EXPORTS = [
  ["top10", "Top 10 longest rallies"],
  ["my_mistakes", "All mistakes by me"],
  ["partner_mistakes", "All mistakes by my partner"],
  ["full", "Entire trimmed match"],
] as const;

export default function MatchPage() {
  const gameId = Number(useParams().id);
  const navigate = useNavigate();
  const [game, setGame] = useState<GameDetail | null>(null);
  const [error, setError] = useState("");
  const [toast, setToast] = useState("");
  const [loop, setLoop] = useState(true);
  const [play, setPlay] = useState<{ id: number; start: number; end: number } | null>(null);
  const [busy, setBusy] = useState("");
  const [edit, setEdit] = useState<Rally | null>(null);

  function load() {
    return api.game(gameId).then(setGame);
  }

  useEffect(() => {
    load().catch((err: Error) => setError(err.message));
  }, [gameId]);

  useEffect(() => {
    if (!game || game.status === "ready" || game.status === "error") return;
    const timer = window.setInterval(() => { load().catch(() => undefined); }, 1500);
    return () => window.clearInterval(timer);
  }, [game?.status, gameId]);

  const playerName = useMemo(() => {
    const map = new Map((game?.players || []).map((player) => [player.id, player.name]));
    return (id: number | null) => (id ? map.get(id) : "") || "";
  }, [game]);

  function playRally(rally: Rally) {
    setPlay({ id: rally.id, start: rally.trimmed_start_sec ?? rally.clip_start_sec, end: rally.trimmed_end_sec ?? rally.clip_end_sec });
  }

  async function runExport(mode: string) {
    setBusy(mode);
    setToast("");
    try {
      const result = await api.exportGame(gameId, mode);
      const how = await saveToPhotos(result.url, result.filename);
      setToast(how === "downloaded" ? `${PHOTOS_FALLBACK} ${result.rally_count} rallies, ${Math.round(result.total_exported_sec)}s live.` : `Saved ${result.rally_count} rallies.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Export failed");
    } finally {
      setBusy("");
    }
  }

  if (!game) return <p className="p-4">{error || "Loading…"}</p>;

  return (
    <div className="space-y-3 pb-24">
      <header className="flex items-center gap-2">
        <button type="button" onClick={() => navigate("/")} aria-label="Back"><ChevronLeft /></button>
        <h1 className="min-w-0 flex-1 truncate font-semibold">{game.title}</h1>
      </header>
      {game.status !== "ready" && <p className="rounded-2xl bg-amber-50 px-3 py-2 text-sm">{game.progress_label || "Trimming…"}</p>}
      {game.error && <p className="rounded-2xl bg-red-50 px-3 py-2 text-sm text-red-700">{game.error}</p>}

      <div className="flex gap-2 overflow-x-auto pb-1">
        {(game.players || []).map((player) => (
          <button key={player.id} className={`min-w-[4.5rem] rounded-2xl bg-white p-2 text-center shadow-card ${player.is_me ? "ring-2 ring-pb" : ""}`} type="button" onClick={() => api.patchPlayer(player.id, { is_me: true }).then(load)}>
            <img src={`/api/players/${player.id}/avatar`} alt="" className="mx-auto h-12 w-12 rounded-full object-cover bg-green-100" />
            <span className="mt-1 block truncate text-xs font-medium">{player.name}</span>
            <span className="block text-[10px] text-slate-400">{player.is_me ? "Me" : player.is_partner ? "Partner" : player.slot}</span>
          </button>
        ))}
      </div>
      <p className="text-xs text-slate-500">Tap your face. Partner is the other player on your team. After you switch sides, tap yourself again.</p>

      <VideoPlayer
        src={`/api/games/${gameId}/video?trimmed=1`}
        duration={(game.rallies.length ? game.rallies[game.rallies.length - 1].trimmed_end_sec : 0) || game.active_play_sec || game.duration_sec}
        rallyCount={game.rallies.length}
        playStart={play?.start ?? null}
        playEnd={play?.end ?? null}
        loop={loop}
        onToggleLoop={() => setLoop((value) => !value)}
      />
      <p className="text-sm font-medium">{game.rally_count} rallies · {fmt(game.active_play_sec)} live · walking cut out</p>

      <div className="space-y-2">
        {game.rallies.map((rally) => {
          const who = playerName(rally.last_player_id) || rally.last_player_slot || "";
          const lost = rally.last_outcome ? `${who} · ${rally.last_shot_type || "shot"} · ${rally.last_outcome}` : who;
          return (
            <article key={rally.id} className={`rounded-2xl bg-white p-3 shadow-card ${play?.id === rally.id ? "ring-2 ring-pb" : ""} ${rally.flagged_wrong ? "opacity-80" : ""}`}>
              <button className="w-full text-left" type="button" onClick={() => playRally(rally)}>
                <span className="font-semibold">Rally #{rally.rally_index}</span>
                <span className="ml-2 text-sm text-slate-500">{fmt(rally.serve_start_sec)} · {Math.max(1, Math.round(rally.duration_sec))}s · {rally.shot_count} shots</span>
                <span className="mt-1 block text-sm text-slate-600">{lost}</span>
              </button>
              <button className="mt-2 text-xs font-semibold text-pbDark" type="button" onClick={() => setEdit(rally)}>
                {rally.flagged_wrong ? "Wrong cut — edit times" : "This cut is wrong"}
              </button>
            </article>
          );
        })}
      </div>

      <div className="space-y-2 pb-8">
        {EXPORTS.map(([mode, label]) => (
          <button key={mode} className="w-full rounded-2xl bg-pb py-3 font-semibold text-white disabled:opacity-50" type="button" disabled={Boolean(busy)} onClick={() => runExport(mode)}>
            {busy === mode ? "Exporting…" : label}
          </button>
        ))}
      </div>
      {toast && <p className="text-sm text-slate-600">{toast}</p>}
      {error && <p className="text-sm text-red-600">{error}</p>}

      {edit && (
        <div className="fixed inset-0 z-30 grid place-items-end bg-black/30 p-4" onClick={() => setEdit(null)}>
          <form className="w-full max-w-md rounded-3xl bg-white p-5 shadow-card" onClick={(event) => event.stopPropagation()} onSubmit={(event) => {
            event.preventDefault();
            const form = event.currentTarget;
            const start = Number((form.elements.namedItem("start") as HTMLInputElement).value);
            const end = Number((form.elements.namedItem("end") as HTMLInputElement).value);
            api.patchRally(edit.id, { flagged_wrong: true, serve_start_sec: start, ball_dead_sec: end }).then(() => { setEdit(null); load(); });
          }}>
            <h2 className="text-lg font-semibold">Fix rally #{edit.rally_index}</h2>
            <p className="mt-1 text-sm text-slate-500">Tell us the real serve and when the ball died. Exports will use this.</p>
            <label className="mt-3 block text-sm">Serve start (seconds)
              <input className="mt-1 w-full rounded-xl border px-3 py-2" name="start" defaultValue={edit.serve_start_sec} type="number" step="0.1" />
            </label>
            <label className="mt-3 block text-sm">Ball died (seconds)
              <input className="mt-1 w-full rounded-xl border px-3 py-2" name="end" defaultValue={edit.ball_dead_sec} type="number" step="0.1" />
            </label>
            <button className="mt-4 w-full rounded-2xl bg-pb py-3 font-semibold text-white" type="submit">Save correction</button>
          </form>
        </div>
      )}
    </div>
  );
}
