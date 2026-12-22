import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";
import type { GameSummary } from "../types";
import { fmt } from "../types";

export default function LibraryPage() {
  const navigate = useNavigate();
  const [games, setGames] = useState<GameSummary[]>([]);
  const [error, setError] = useState("");

  function load() {
    api.games().then(setGames).catch((err: Error) => setError(err.message));
  }
  useEffect(load, []);

  return (
    <div className="space-y-3 pb-24">
      <h1 className="text-2xl font-semibold">Library</h1>
      {error && <p className="text-sm text-red-600">{error}</p>}
      {games.length === 0 && <p className="rounded-2xl bg-white p-4 text-slate-500 shadow-card">No matches yet. Film a game, then trim it.</p>}
      {games.map((game) => (
        <article key={game.id} className="flex gap-3 rounded-2xl bg-white p-3 shadow-card">
          <button className="h-20 w-28 shrink-0 overflow-hidden rounded-xl bg-slate-200" onClick={() => navigate(`/game/${game.id}`)} type="button">
            {game.has_thumb && <img src={`/api/games/${game.id}/thumb`} alt="" className="h-full w-full object-cover" />}
          </button>
          <div className="min-w-0 flex-1">
            <button className="truncate text-left font-semibold" onClick={() => navigate(`/game/${game.id}`)} type="button">{game.title}</button>
            <p className="text-xs text-slate-400">{new Date(game.created_at).toLocaleString()}</p>
            <p className="text-sm text-slate-600">{game.rally_count} rallies · {fmt(game.active_play_sec || game.duration_sec)} live</p>
            {game.status !== "ready" && <p className="text-sm text-pbDark">{game.progress_label}</p>}
          </div>
          <button className="self-start text-xs text-red-500" type="button" onClick={() => { if (confirm("Delete this game?")) api.deleteGame(game.id).then(load); }}>Delete</button>
        </article>
      ))}
    </div>
  );
}
