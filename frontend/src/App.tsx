import { Library, Plus, User } from "lucide-react";
import type { ReactNode } from "react";
import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api";
import LibraryPage from "./pages/LibraryPage";
import MatchPage from "./pages/MatchPage";
import MePage from "./pages/MePage";
import NewPage from "./pages/NewPage";

export default function App() {
  const [locked, setLocked] = useState(false);
  const [pin, setPin] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    api.games().catch((err: Error & { needsPin?: boolean }) => {
      if (err.needsPin) setLocked(true);
    });
  }, []);

  if (locked) {
    return (
      <div className="mx-auto min-h-screen max-w-lg bg-mist px-4 pt-16">
        <h1 className="text-2xl font-semibold">MatchIQ</h1>
        <p className="mt-2 text-sm text-slate-500">Enter the PIN from the Me tab on this phone.</p>
        <input className="mt-4 w-full rounded-2xl border px-4 py-3 tracking-[0.4em]" inputMode="numeric" value={pin} onChange={(event) => setPin(event.target.value)} />
        <button className="mt-3 w-full rounded-2xl bg-pb py-3 font-semibold text-white" type="button" onClick={() => {
          api.unlock(pin).then(() => setLocked(false)).catch(() => setError("Wrong PIN"));
        }}>Unlock</button>
        {error && <p className="mt-2 text-sm text-red-600">{error}</p>}
      </div>
    );
  }

  return (
    <div className="mx-auto min-h-screen max-w-lg bg-mist pb-28">
      <div className="px-4 pt-4">
        <Routes>
          <Route path="/" element={<LibraryPage />} />
          <Route path="/new" element={<NewPage />} />
          <Route path="/me" element={<MePage />} />
          <Route path="/game/:id" element={<MatchPage />} />
        </Routes>
      </div>
      <nav className="fixed bottom-4 left-1/2 flex w-[min(92vw,420px)] -translate-x-1/2 items-center justify-around rounded-full bg-white px-2 py-2 shadow-card">
        <Tab to="/new" icon={<Plus size={20} />} label="New" />
        <Tab to="/" icon={<Library size={20} />} label="Library" end />
        <Tab to="/me" icon={<User size={20} />} label="Me" />
      </nav>
    </div>
  );
}

function Tab(props: { to: string; icon: ReactNode; label: string; end?: boolean }) {
  return (
    <NavLink to={props.to} end={props.end} className={({ isActive }) => `flex flex-col items-center gap-0.5 rounded-full px-6 py-1 text-xs ${isActive ? "text-pbDark" : "text-slate-400"}`}>
      {props.icon}
      {props.label}
    </NavLink>
  );
}
