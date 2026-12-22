export type Player = {
  id: number;
  slot: string;
  name: string;
  team: string;
  is_me: number;
  is_partner?: boolean;
};

export type Rally = {
  id: number;
  rally_index: number;
  serve_start_sec: number;
  ball_dead_sec: number;
  duration_sec: number;
  shot_count: number;
  last_player_slot: string | null;
  last_player_id: number | null;
  last_shot_type: string | null;
  last_outcome: string | null;
  flagged_wrong: number;
  clip_start_sec: number;
  clip_end_sec: number;
  trimmed_start_sec: number;
  trimmed_end_sec: number;
};

export type GameSummary = {
  id: number;
  title: string;
  created_at: string;
  duration_sec: number;
  rally_count: number;
  active_play_sec: number;
  active_ratio: number;
  status: string;
  progress: number;
  progress_label: string;
  error: string;
  has_thumb: boolean;
};

export type GameDetail = GameSummary & {
  players: Player[];
  rallies: Rally[];
  me?: Player | null;
  partner?: Player | null;
  trimmed_path?: string | null;
};

export type Settings = {
  my_name: string;
  has_pin: boolean;
  pre_pad_sec: number;
  post_pad_sec: number;
};

export type ExportResult = {
  url: string;
  filename: string;
  total_exported_sec: number;
  dead_time_removed_sec: number;
  rally_count: number;
};

export function fmt(sec: number) {
  const safe = Math.max(0, Math.floor(sec || 0));
  const m = Math.floor(safe / 60);
  const s = safe % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}
