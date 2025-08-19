import os
import cv2
import torch
import sqlite3
import shutil
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from huggingface_hub import login
import config

# 🔑 Hugging Face login
login(token=config.HF_TOKEN)

# 🔹 Device & Model
device = config.DEVICE if torch.cuda.is_available() else "cpu"
print("Loading model on", device)
processor = AutoProcessor.from_pretrained(config.MODEL_ID, token=config.HF_TOKEN)
model = AutoModelForImageTextToText.from_pretrained(
    config.MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)
print("Model loaded")

# 🔹 Database setup
conn = sqlite3.connect(config.DB_PATH)
cursor = conn.cursor()
cursor.execute("""
CREATE TABLE IF NOT EXISTS frame_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    video_name TEXT,
    frame_index INTEGER,
    summary TEXT
)
""")
conn.commit()
print("Database initialized:", config.DB_PATH)

# 🔹 Extract frames
def extract_frames(video_path, frame_interval=config.FRAME_INTERVAL, resize_to=config.RESIZE_TO):
    print(f"📂 Opening video: {video_path}")
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        print("Could not read FPS from video, defaulting to 30")
        fps = 30

    frames = []
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if int(count % int(fps * frame_interval)) == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb = cv2.resize(frame_rgb, (resize_to, resize_to))
            frames.append(frame_rgb)
        count += 1
    cap.release()
    return frames

# 🔹 Summarize frames
def summarize_frames(frames, video_name):
    cursor = conn.cursor()
    for idx, frame in enumerate(frames):
        pil_image = Image.fromarray(frame)

        text = "<image>\nPlease provide a detailed description of this frame. Mention people, objects, and actions.\nASSISTANT:"
        inputs = processor(images=pil_image, text=text, return_tensors="pt").to(device)

        if device == "cuda":
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=config.MAX_NEW_TOKENS,
                do_sample=config.DO_SAMPLE,
                temperature=config.TEMPERATURE if config.DO_SAMPLE else None
            )

        summary = processor.decode(out_ids[0], skip_special_tokens=True)

        # Save to DB
        cursor.execute(
            "INSERT INTO frame_summaries (video_name, frame_index, summary) VALUES (?, ?, ?)",
            (video_name, idx, summary)
        )
        conn.commit()

        print(f"\nFrame {idx} Summary for video '{video_name}':")
        print(summary)

# 🔹 Process and move video
def process_video(video_path):
    video_name = os.path.basename(video_path)
    print(f"\n🚀 Starting analysis for video: {video_name}")

    frames = extract_frames(video_path)
    print(f"✅ Extracted {len(frames)} frames")

    if not frames:
        print(f"⚠️ No frames extracted from {video_name}, skipping.")
        return

    print("Starting summarization ...")
    summarize_frames(frames, video_name)

    # ✅ Move video to "processed/" after completion
    processed_dir = os.path.join(config.VIDEO_FOLDER, "processed")
    os.makedirs(processed_dir, exist_ok=True)
    new_path = os.path.join(processed_dir, video_name)
    shutil.move(video_path, new_path)
    print(f"📦 Moved processed video → {new_path}")

# 🔹 Main
if __name__ == "__main__":
    video_files = config.get_video_files()
    if not video_files:
        raise ValueError(f"❌ No videos found in folder: {config.VIDEO_FOLDER}")

    for video_path in video_files:
        process_video(video_path)

    print("✅ Done! All summaries saved to", config.DB_PATH)
