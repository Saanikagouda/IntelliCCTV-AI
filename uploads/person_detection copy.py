from ultralytics import YOLO
import cv2
import os

# Load AI model
model = YOLO("yolov8n.pt")

# Input video
video_path = os.path.join(
    "uploads",
    "WhatsApp_Video_2026-11-20_at_10.11.13_PM.mp4"
)

# Open video
unique_person_ids = set()
person_timestamps = {}
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Cannot open video")

else:
    print("Starting AI detection...")

    # Video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_duration = total_frames / fps

    # Output video
    output_path = os.path.join("uploads", "analysed_video.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        output_path, fourcc, fps, (width, height)
    )

    while True:
        timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        ret, frame = cap.read()

        if not ret:
            break

        # Detect objects
        results = model.track(frame, persist=True, verbose=False)

        # Draw detection boxes
        # Draw detection boxes
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])

                if model.names[class_id] == "person":

                    if box.id is not None:
                       person_id = int(box.id[0])
                       unique_person_ids.add(person_id)
                       person_timestamps.setdefault(person_id, timestamp)


                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    cv2.rectangle(
                        frame, (x1, y1), (x2, y2),
                        (0, 255, 0), 2
                    )

                    label = (
                        f"Person ID: {int(box.id[0])}"
                        if box.id is not None else "Person"
                    )

                    cv2.putText(
                        frame, label,
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )

        # Display timestamp
        cv2.putText(
            frame,
            f"Time: {timestamp:.2f} sec",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        out.write(frame)
    cap.release()
    out.release()

    report_path = os.path.join("uploads", "analysis_report.txt")

with open(report_path, "w", encoding="utf-8") as report:
    report.write("INTELLICCTV ANALYSIS REPORT\n")
    report.write("----------------------------\n")
    report.write(f"Video Duration: {video_duration:.2f} seconds\n")
    report.write(f"Total Unique People: {len(unique_person_ids)}\n")

    report.write("\nPerson Detection Timestamps:\n")

    for person_id, timestamp in sorted(person_timestamps.items()):
        report.write(
            f"Person ID {person_id}: {timestamp:.2f} seconds\n"
        )

print("Analysis report saved at:", report_path)

print("Video analysis completed!")
print("Analysed video saved at:", output_path)
print("Total unique people:", len(unique_person_ids))