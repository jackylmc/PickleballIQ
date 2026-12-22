import { useEffect, useState } from "react";
import { api } from "../api";
import type { Settings } from "../types";

export default function MePage() {
  const [settings, setSettings] = useState<Settings | null>(null);
  const [name, setName] = useState("Me");
  const [pin, setPin] = useState("");
  const [totals, setTotals] = useState({ games: 0, my_mistakes: 0 });
  const [message, setMessage] = useState("");

  useEffect(() => {
    api.settings().then((value) => {
      setSettings(value);
      setName(value.my_name);
    }).catch((err: Error) => setMessage(err.message));
    api.meStats().then(setTotals).catch(() => undefined);
  }, []);

  async function save() {
    const body: { my_name: string; pin?: string } = { my_name: name };
    if (pin.trim()) body.pin = pin.trim();
    const saved = await api.saveSettings(body);
    setSettings(saved);
    setPin("");
    setMessage("Saved");
  }

  return (
    <div className="space-y-4 pb-24">
      <h1 className="text-2xl font-semibold">Me</h1>
      <div className="grid grid-cols-2 gap-2">
        <div className="rounded-2xl bg-white p-3 text-center shadow-card"><div className="text-xl font-semibold">{totals.games}</div><div className="text-xs text-slate-400">Games</div></div>
        <div className="rounded-2xl bg-white p-3 text-center shadow-card"><div className="text-xl font-semibold">{totals.my_mistakes}</div><div className="text-xs text-slate-400">My mistakes</div></div>
      </div>
      <div className="space-y-3 rounded-2xl bg-white p-4 shadow-card">
        <label className="block text-sm">My name
          <input className="mt-1 w-full rounded-xl border px-3 py-2" value={name} onChange={(event) => setName(event.target.value)} />
        </label>
        <p className="text-xs text-slate-400">Partner is the other player on your team. Tap This is Me on a match after you upload.</p>
        <label className="block text-sm">PIN {settings?.has_pin ? "(set)" : "(not set)"}
          <input className="mt-1 w-full rounded-xl border px-3 py-2" inputMode="numeric" placeholder="Lock the public tunnel URL" value={pin} onChange={(event) => setPin(event.target.value)} />
        </label>
        <p className="text-xs text-slate-400">Clips keep 0.5s before the serve and 1.0s after the ball dies. Audio stays on.</p>
        <button className="w-full rounded-2xl bg-pb py-3 font-semibold text-white" onClick={save} type="button">Save</button>
        {message && <p className="text-sm text-pbDark">{message}</p>}
      </div>
    </div>
  );
}
