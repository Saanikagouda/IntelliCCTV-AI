import cv2
import os

video_path = os.path.join(
    "uploads",
    "WhatsApp_Video_2026-11-20_at_10.11.13_PM.mp4"
)

output_path = os.path.join("uploads", "person_1_clip_browser.mp4")
# Person 1 detection timestamp
timestamp = 0.68

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

start_time = max(0, timestamp - 2)
end_time = timestamp + 3

cap.set(cv2.CAP_PROP_POS_MSEC, start_time * 1000)

out = cv2.VideoWriter(
    output_path,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

while cap.get(cv2.CAP_PROP_POS_MSEC) < end_time * 1000:
    ret, frame = cap.read()

    if not ret:
        break

    out.write(frame)

cap.release()
out.release()

print("CCTV clip created successfully!")
print("Saved at:", output_path)