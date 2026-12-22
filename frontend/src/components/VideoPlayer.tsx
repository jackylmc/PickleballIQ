import { Pause, Play, RotateCcw, RotateCw } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { fmt } from "../types";

type Props = {
  src: string;
  duration: number;
  rallyCount: number;
  playStart: number | null;
  playEnd: number | null;
  loop: boolean;
  onToggleLoop: () => void;
};

const SPEEDS = [0.5, 1, 1.5];

export default function VideoPlayer(props: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [speed, setSpeed] = useState(1);
  const duration = props.duration || 0;

  useEffect(() => {
    const video = videoRef.current;
    if (!video || props.playStart == null) return;
    video.currentTime = Math.max(0, props.playStart);
    void video.play().catch(() => setPlaying(false));
  }, [props.playStart, props.src]);

  function onTime() {
    const video = videoRef.current;
    if (!video) return;
    setTime(video.currentTime);
    if (props.playEnd != null && video.currentTime >= props.playEnd && props.playStart != null) {
      if (props.loop) {
        video.currentTime = props.playStart;
      } else {
        video.pause();
        video.currentTime = props.playStart;
      }
    }
  }

  function seekBy(delta: number) {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = Math.max(0, video.currentTime + delta);
  }

  function toggle() {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) void video.play();
    else video.pause();
  }

  return (
    <div className="overflow-hidden rounded-2xl bg-black shadow-card">
      <div className="relative aspect-video bg-black">
        <video
          ref={videoRef}
          src={props.src}
          className="h-full w-full object-contain"
          playsInline
          controls={false}
          preload="metadata"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onTimeUpdate={onTime}
        />
        <div className="pointer-events-none absolute inset-0 flex items-center justify-between px-3 text-white">
          <button className="pointer-events-auto grid h-11 w-11 place-items-center rounded-full bg-black/45" onClick={() => seekBy(-5)} type="button"><RotateCcw size={18} /></button>
          <button className="pointer-events-auto grid h-14 w-14 place-items-center rounded-full bg-black/50" onClick={toggle} type="button">
            {playing ? <Pause fill="white" size={22} /> : <Play fill="white" size={22} className="ml-0.5" />}
          </button>
          <button className="pointer-events-auto grid h-11 w-11 place-items-center rounded-full bg-black/45" onClick={() => seekBy(5)} type="button"><RotateCw size={18} /></button>
        </div>
        <div className="absolute bottom-2 left-3 right-3 flex items-center gap-2 text-xs text-white">
          <span className="rounded bg-black/55 px-1.5 py-0.5">{fmt(time)} / {fmt(duration)}</span>
          <span className="flex-1" />
          <button className="rounded bg-black/55 px-1.5 py-1" onClick={() => {
            const next = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
            setSpeed(next);
            if (videoRef.current) videoRef.current.playbackRate = next;
          }} type="button">{speed}x</button>
        </div>
      </div>
      <div className="flex items-center gap-2 bg-mist px-3 py-3">
        <button className={`rounded-full px-3 py-2 text-sm font-semibold ${props.loop ? "bg-pb text-white" : "bg-white text-slate-600"}`} onClick={props.onToggleLoop} type="button">Loop rally</button>
        <span className="ml-auto text-xs text-slate-500">{props.rallyCount} rallies</span>
      </div>
    </div>
  );
}
