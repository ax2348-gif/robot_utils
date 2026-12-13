"""Physical marker inventory. T_parent_tag uses printed right, up, out (+z) axes."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from .frames import frame_T


class Palette(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: tuple[int, int, int] = Field(description="Quiet border and background cells, RGB 0–255.")
    code: tuple[int, int, int] = Field(description="Coded rim and foreground cells, RGB 0–255.")

    @model_validator(mode="after")
    def check_colors(self):
        if self.code == self.field or not all(0 <= v <= 255 for v in (*self.code, *self.field)):
            raise ValueError("marker colors must be distinct RGB triplets in 0..255")
        return self


class Mount(BaseModel):
    model_config = ConfigDict(extra="forbid")
    xyz: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = Field(description="Tag centre in parent axes, m.")
    rpy: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = Field(description="Roll, pitch and yaw of tag in parent, rad.")


FAMILIES = {"apriltag_25h9": 35, "apriltag_36h11": 587, "aruco_4x4_50": 50}


class Fiducial(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parent: str = Field(min_length=1, description="Rigid parent frame or link, e.g. arm_left/end_link.")
    family: Literal["apriltag_25h9", "apriltag_36h11", "aruco_4x4_50"] = Field(description="Printed dictionary.")
    id: int = Field(ge=0, description="Code number within family.")
    size_m: FiniteFloat = Field(gt=0, description="Outer edge of the coded square, excluding quiet zone.")
    palette: str | None = Field(None, description="Named colour pair or null for conventional black on white.")
    pose: Mount
    calibrated_pose: Mount | None = Field(None, description="Measured mount, when available, superseding pose.")


def inventory(description: dict) -> dict:
    """Validate once per description read. Keep configured and measured mounts separate."""
    palettes = {k: Palette.model_validate(v).model_dump(mode="json")
                for k, v in (description.get("palettes") or {}).items()}
    tags, codes = {}, set()
    for name, raw in (description.get("fiducials") or {}).items():
        tag = Fiducial.model_validate(raw)
        key = tag.family, tag.id
        if key in codes or tag.id >= FAMILIES[tag.family]:
            raise ValueError(f"duplicate or out-of-range marker {key}")
        if tag.palette is not None and tag.palette not in palettes:
            raise ValueError(f"unknown palette {tag.palette}")
        codes.add(key)
        tags[name] = tag.model_dump(mode="json")
    return {"palettes": palettes, "fiducials": tags}


def mount(tag: dict):
    return frame_T(tag.get("calibrated_pose") or tag["pose"])
