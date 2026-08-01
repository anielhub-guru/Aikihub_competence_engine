"""Pack loader helpers."""

import json
from pathlib import Path

from competence_engine.schemas.framework import CompetencyPack


def get_demonstration_pack() -> CompetencyPack:
    pack_path = Path(__file__).parent / "demonstration.json"
    with open(pack_path, encoding="utf-8") as f:
        data = json.load(f)
    return CompetencyPack.model_validate(data)


__all__ = ["get_demonstration_pack"]
