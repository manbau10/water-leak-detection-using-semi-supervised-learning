"""Central configuration for Paper 3. Paper 3 is self-contained and reads only the raw Data folder."""
import os
import json

PAPER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(PAPER), "Data")
DERIVED = os.path.join(PAPER, "derived")
FIGURES = os.path.join(PAPER, "figures")
TABLES = os.path.join(PAPER, "tables")
WEIGHTS = os.path.join(DERIVED, "weights", "Cnn14_mAP=0.431.pth")
for _d in (DERIVED, FIGURES, TABLES):
    os.makedirs(_d, exist_ok=True)

with open(os.path.join(PAPER, "site_map_private.json"), encoding="utf-8") as _f:
    SITE_MAP = json.load(_f)["site_map"]

# Sites 1 to 7 are the development set (leave one district out).
# Sites 8 and 9 were recorded after the plan was written. They form the prospective
# test and stay locked until s11_prospective.py.
DEV_SITES = [f"Site {i}" for i in range(1, 8)]
PROSPECTIVE_SITES = ["Site 8", "Site 9"]

# Signal settings, fixed by the hardware
SAMPLE_RATE = 4096
CLIP_THRESHOLD = 16000      # a raw sample above this value means clipping
NPERSEG = 1024              # shortest acceptable recording
N_MELS = 64
N_FFT = 1024
HOP = 256
FMIN, FMAX = 0, 2048
N_FRAMES = 157              # frames in a 10 s recording at this hop

# Study design (PLAN_v4)
KNOWN_SHARE = 0.25
KNOWN_SHARES_SENS = (0.10, 0.20, 0.30, 0.40, 0.50)
N_DRAWS = 20
SEED = 2026
