import os

# =========================
# Hugging Face API
# =========================
HF_TOKEN = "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"  # Your HF token
MODEL_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

# =========================
# Device settings
# =========================
DEVICE = "cuda"  # or "cpu"

# =========================
# Video settings
# =========================
VIDEO_FOLDER = r"C:\Users\puneet_k\Documents\office\smolvlm2\videos"
FRAME_INTERVAL = 2       # seconds between frames
RESIZE_TO = 512          # resize frames to (RESIZE_TO x RESIZE_TO)

# Function to retrieve all video files in folder
def get_video_files(folder=VIDEO_FOLDER, extensions=None):
    if extensions is None:
        extensions = [".mp4", ".avi", ".mov", ".mkv"]
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.isfile(os.path.join(folder, f)) and f.lower().endswith(tuple(extensions))
    ]

# =========================
# Generation settings
# =========================
MAX_NEW_TOKENS = 150
DO_SAMPLE = False
TEMPERATURE = 0.2         # only used if DO_SAMPLE=True

# =========================
# Database
# =========================
DB_PATH = "video_analysis.db"
