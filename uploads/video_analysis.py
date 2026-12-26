import cv2
import os

video_path = os.path.join(
    "uploads",
    "WhatsApp_Video_2026-11-20_at_10.11.13_PM.mp4"
)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video")

else:
    print("Video opened successfully!")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print("Total Frames:", total_frames)
    print("FPS:", fps)

cap.release()