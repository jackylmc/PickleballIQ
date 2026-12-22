from pydantic import BaseModel, Field

SLOTS = ["Far-Left", "Far-Right", "Near-Left", "Near-Right"]
MISTAKE_OUTCOMES = {"Into Net", "Out", "Out Long", "Out Wide"}


class SettingsPatch(BaseModel):
    my_name: str | None = None
    pin: str | None = None
    unlock_pin: str | None = None


class UnlockBody(BaseModel):
    pin: str


class PlayerPatch(BaseModel):
    name: str | None = None
    is_me: bool | None = None


class GamePatch(BaseModel):
    title: str | None = None


class RallyPatch(BaseModel):
    flagged_wrong: bool | None = None
    serve_start_sec: float | None = None
    ball_dead_sec: float | None = None
    last_outcome: str | None = None
    last_shot_type: str | None = None


class ExportRequest(BaseModel):
    mode: str = "full"
    rally_ids: list[int] = Field(default_factory=list)
