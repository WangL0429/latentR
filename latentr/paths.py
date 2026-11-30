from pathlib import Path
import os

REPO = Path(__file__).resolve().parent.parent
WORK = Path(os.environ.get("LATENTR_WORK", "runs")).expanduser().resolve()
PACK = WORK / "data"
SFT = WORK / "sft"
RL = WORK / "rl"
ASSETS = REPO / "assets"
MODEL = os.environ.get("LATENTR_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
CFG = {"model": MODEL, "min_pixels": 65536, "max_pixels": 4194304}
