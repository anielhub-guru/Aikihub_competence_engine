"""Pack loader helpers."""

import json
from pathlib import Path

from competence_engine.schemas.framework import CompetencyPack


def get_demonstration_pack() -> CompetencyPack:
    pack_path = Path(__file__).parent / "demonstration.json"
    with open(pack_path, encoding="utf-8") as f:
        data = json.load(f)
    return CompetencyPack.model_validate(data)


def get_drill_pack() -> CompetencyPack:
    with open(Path(__file__).parent / "drill.json", encoding="utf-8") as f:
        return CompetencyPack.model_validate(json.load(f))


__all__ = ["get_demonstration_pack", "get_drill_pack"]
