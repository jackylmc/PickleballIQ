import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { api } from "../api";

export default function NewPage() {
  const navigate = useNavigate();
  const [title, setTitle] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [progress, setProgress] = useState(0);
  const [label, setLabel] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  function watch(id: number) {
    const timer = window.setInterval(async () => {
      const state = await api.progress(id);
      setProgress(Math.round((state.progress || 0) * 100));
      setLabel(state.progress_label || state.status);
      if (state.status === "ready") {
        window.clearInterval(timer);
        navigate(`/game/${id}`);
      }
      if (state.status === "error") {
        window.clearInterval(timer);
        setBusy(false);
        setError(state.error || "Trim failed");
      }
    }, 1200);
  }

  async function submit() {
    if (!file) return;
    setBusy(true);
    setError("");
    setLabel("Sending…");
    setProgress(3);
    try {
      const created = await api.upload(file, title);
      watch(created.id);
    } catch (err) {
      setBusy(false);
      setError(err instanceof Error ? err.message : "Upload failed");
    }
  }

  return (
    <div className="space-y-4 pb-24">
      <h1 className="text-2xl font-semibold">New match</h1>
      <p className="text-sm text-slate-500">Landscape, tripod behind your baseline, one court. Stop recording when the game ends. 1080p is enough.</p>
      <label className="block rounded-2xl bg-white p-4 shadow-card">
        <span className="text-sm font-medium">Title</span>
        <input className="mt-2 w-full rounded-xl border px-3 py-3" placeholder="Sunday night" value={title} onChange={(event) => setTitle(event.target.value)} />
      </label>
      <label className="block rounded-2xl border-2 border-dashed border-pb bg-white p-6 text-center shadow-card">
        <input className="hidden" type="file" accept="video/*" capture="environment" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        <span className="block font-semibold text-pbDark">Record</span>
        <span className="text-xs text-slate-400">Opens the iPhone camera</span>
      </label>
      <label className="block rounded-2xl bg-white p-6 text-center shadow-card">
        <input className="hidden" type="file" accept="video/mp4,video/quicktime,.mp4,.mov" onChange={(event) => setFile(event.target.files?.[0] || null)} />
        <span className="block font-semibold">{file ? file.name : "Choose from Photos"}</span>
      </label>
      {busy && (
        <div>
          <div className="mb-1 flex justify-between text-sm"><span>{label || "Working"}</span><span>{progress}%</span></div>
          <div className="h-2 overflow-hidden rounded-full bg-white"><div className="h-full bg-pb" style={{ width: `${progress}%` }} /></div>
        </div>
      )}
      {error && <p className="text-sm text-red-600">{error}</p>}
      <button className="w-full rounded-2xl bg-pb py-3 font-semibold text-white disabled:opacity-50" disabled={!file || busy} onClick={submit} type="button">Trim dead time</button>
      <button className="w-full rounded-2xl bg-white py-3 font-semibold text-pbDark shadow-card disabled:opacity-50" disabled={busy} type="button" onClick={async () => {
        setBusy(true);
        setError("");
        try {
          const created = await api.importLocal();
          watch(created.id);
        } catch (err) {
          setBusy(false);
          setError(err instanceof Error ? err.message : "Could not read match.mp4 on the PC");
        }
      }}>Trim match.mp4 on this PC</button>
    </div>
  );
}
