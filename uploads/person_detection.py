from ultralytics import YOLO
import cv2
import os


def analyze_video(video_path):

    model = YOLO("yolov8n.pt")

    target_classes = [
        "person",
        "handbag",
        "backpack",
        "suitcase",
        "car",
        "motorcycle",
        "bus",
        "truck",
        "bicycle"
    ]

    vehicle_classes = [
        "car",
        "motorcycle",
        "bus",
        "truck",
        "bicycle"
    ]

    detected_objects = {}
    object_timestamps = {}
    class_last_seen = {}
    tracked_ids = {}

    unique_person_ids = set()
    person_first_seen = {}
    person_last_seen = {}

    activity_by_second = {}

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Cannot open CCTV video")

    print("Starting AI detection...")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("VIDEO FPS:", fps)
    print("TOTAL FRAMES:", total_frames)

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS")

    video_duration = total_frames / fps

    folder = os.path.dirname(os.path.abspath(video_path))

    output_path = os.path.join(
        folder, "analysed_video.mp4"
    )

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not out.isOpened():
        cap.release()
        raise ValueError("Cannot create analysed video")

    frame_number = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        timestamp = frame_number / fps
        current_second = int(timestamp)

        frame_number += 1

        if current_second not in activity_by_second:
            activity_by_second[current_second] = {
                name: 0 for name in target_classes
            }

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.4,
            verbose=False
        )

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id]

                if class_name not in target_classes:
                    continue

                detected_objects[class_name] = (
                    detected_objects.get(class_name, 0) + 1
                )

                activity_by_second[current_second][class_name] += 1

                if class_name not in object_timestamps:
                    object_timestamps[class_name] = timestamp

                class_last_seen[class_name] = timestamp

                if box.id is not None:

                    object_id = int(box.id[0])

                    object_key = (class_name, object_id)

                    tracked_ids.setdefault(
                        class_name, set()
                    ).add(object_id)

                    object_timestamps.setdefault(
                        object_key, timestamp
                    )

                    if class_name == "person":

                        unique_person_ids.add(object_id)

                        if object_id not in person_first_seen:
                            person_first_seen[object_id] = timestamp

                        person_last_seen[object_id] = timestamp

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    class_name,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

        out.write(frame)

        if frame_number % 100 == 0:
            print(
                f"Processing: {frame_number}/{total_frames} frames"
            )

    cap.release()
    out.release()

    report_path = os.path.join(
        folder, "analysis_report.txt"
    )

    with open(report_path, "w", encoding="utf-8") as report:

        report.write("INTELLICCTV ANALYSIS REPORT\n")
        report.write("----------------------------\n")

        report.write(
            f"Video Duration: {video_duration:.2f} seconds\n"
        )

        report.write(
            f"Total Frames Processed: {frame_number}\n"
        )

        report.write(
            f"Person Tracking IDs: {len(unique_person_ids)}\n"
        )

        report.write("\nOBJECT DETECTION SUMMARY:\n")

        for class_name in target_classes:

            count = detected_objects.get(class_name, 0)

            report.write(
                f"{class_name.title()}: {count} detections\n"
            )

        report.write("\nOBJECT OBSERVATION SUMMARY:\n")

        for class_name in target_classes:

            first_time = object_timestamps.get(class_name)
            last_time = class_last_seen.get(class_name)

            if first_time is not None:

                report.write(
                    f"{class_name.title()}: "
                    f"First seen at {first_time:.2f} seconds, "
                    f"last seen at {last_time:.2f} seconds\n"
                )

        report.write("\nUNIQUE TRACKED OBJECT COUNTS:\n")

        for class_name in target_classes:

            ids = tracked_ids.get(class_name, set())

            report.write(
                f"{class_name.title()}: {len(ids)} tracked IDs\n"
            )

        report.write("\nFIRST DETECTION TIMESTAMPS:\n")

        for class_name in target_classes:

            if class_name in object_timestamps:

                report.write(
                    f"{class_name.title()}: "
                    f"{object_timestamps[class_name]:.2f} seconds\n"
                )

        report.write("\nVEHICLE ENTRY OBSERVATIONS:\n")

        for class_name in vehicle_classes:

            vehicle_entries = []

            for key, timestamp in object_timestamps.items():

                if isinstance(key, tuple):
                    tracked_class, object_id = key

                    if tracked_class == class_name:
                        vehicle_entries.append(
                            (timestamp, object_id)
                        )

            for timestamp, object_id in sorted(vehicle_entries):

                report.write(
                    f"{class_name.title()} ID {object_id} "
                    f"first detected at {timestamp:.2f} seconds\n"
                )

        report.write(
            "\nNote: First detection is an observation time, "
            "not confirmation of the exact physical entry time.\n"
        )

        report.write("\nPERSON ENTRY OBSERVATION TIMES:\n")

        for object_id in sorted(person_first_seen):

            report.write(
                f"Person ID {object_id} first observed: "
                f"{person_first_seen[object_id]:.2f} seconds\n"
            )

        report.write("\nPERSON LAST OBSERVATION TIMES:\n")

        for object_id in sorted(person_last_seen):

            report.write(
                f"Person ID {object_id} last observed: "
                f"{person_last_seen[object_id]:.2f} seconds\n"
            )

        report.write("\nTRACKED OBJECT TIMESTAMPS:\n")

        tracked_objects = [
            (key, value)
            for key, value in object_timestamps.items()
            if isinstance(key, tuple)
        ]

        for (class_name, object_id), timestamp in sorted(
            tracked_objects
        ):

            report.write(
                f"{class_name.title()} ID {object_id}: "
                f"{timestamp:.2f} seconds\n"
            )

        report.write("\nSECOND-BY-SECOND ACTIVITY SUMMARY:\n")

        for second in sorted(activity_by_second):

            counts = activity_by_second[second]

            report.write(f"Second {second}: ")

            report.write(
                ", ".join(
                    f"{name}={counts[name]}"
                    for name in target_classes
                )
            )

            report.write("\n")

    # Create original combined person clip

    if person_first_seen:

        start_time = max(
            0,
            min(person_first_seen.values()) - 2
        )

        end_time = min(
            video_duration,
            max(person_last_seen.values()) + 3
        )

        cap = cv2.VideoCapture(video_path)

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            start_time * 1000
        )

        clip_path = os.path.join(
            folder, "combined_person_clip.mp4"
        )

        clip_out = cv2.VideoWriter(
            clip_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not clip_out.isOpened():
            cap.release()
            raise ValueError("Cannot create combined person clip")

        while True:

            current_time = cap.get(
                cv2.CAP_PROP_POS_MSEC
            ) / 1000

            if current_time >= end_time:
                break

            ret, frame = cap.read()

            if not ret:
                break

            clip_out.write(frame)

        cap.release()
        clip_out.release()

        print("Combined clip saved:", clip_path)

    print("Video analysis completed!")

    return report_path, output_path