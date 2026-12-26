from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
import os
import subprocess
import imageio_ffmpeg
import html
import re
import math

from uploads.person_detection import analyze_video
from uploads.voice_output import generate_voice

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

SCORING_WINDOW = 6.0
OUTPUT_CLIP_LENGTH = 20.0
PRE_ROLL_SECONDS = 5.0

SELECTED_CLIP_FILE = os.path.join(
    UPLOAD_FOLDER, "latest_selected_clip.txt"
)


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_latest_video_path():
    latest_file = os.path.join(UPLOAD_FOLDER, "latest_upload.txt")

    if not os.path.exists(latest_file):
        return None

    with open(latest_file, "r", encoding="utf-8") as f:
        video_path = f.read().strip()

    if not video_path or not os.path.exists(video_path):
        return None

    return video_path


def record_selected_clip(filename):
    with open(SELECTED_CLIP_FILE, "w", encoding="utf-8") as f:
        f.write(filename)


def get_selected_clip():
    if not os.path.exists(SELECTED_CLIP_FILE):
        return None

    with open(SELECTED_CLIP_FILE, "r", encoding="utf-8") as f:
        filename = f.read().strip()

    allowed_clips = {
        "bag_event_clip.mp4",
        "accident_test_clip.mp4"
    }

    if filename not in allowed_clips:
        return None

    clip_path = os.path.join(UPLOAD_FOLDER, filename)

    if os.path.exists(clip_path):
        return filename

    return None


def convert_video(input_path, output_path):
    subprocess.run([
        FFMPEG,
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        output_path
    ], check=True)


def extract_clip(input_path, output_path, start, duration):
    command = [
        FFMPEG,
        "-y",
        "-i", input_path,
        "-ss", str(start),
        "-t", str(duration),
        "-map", "0:v:0",
        "-map", "0:a?",
        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        "-avoid_negative_ts", "make_zero",
        "-movflags", "+faststart",
        output_path
    ]

    subprocess.run(command, check=True)


def find_bag_timestamp(report_text):
    bag_classes = ["Handbag", "Backpack", "Suitcase"]
    timestamps = []

    for class_name in bag_classes:
        pattern = rf"{class_name}:\s*(\d+(?:\.\d+)?)\s*seconds"
        matches = re.findall(pattern, report_text, re.IGNORECASE)

        for match in matches:
            timestamps.append(float(match))

    if timestamps:
        return min(timestamps)

    return None


def find_video_duration(report_text):
    match = re.search(
        r"Video Duration:\s*(\d+(?:\.\d+)?)\s*seconds",
        report_text,
        re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    return None


def find_activity_window(report_text, video_duration, target_classes):
    activity = {}

    summary = report_text.split(
        "SECOND-BY-SECOND ACTIVITY SUMMARY:"
    )

    if len(summary) < 2:
        return None

    for line in summary[1].splitlines():
        match = re.search(r"Second\s+(\d+):\s*(.*)", line)

        if not match:
            continue

        second = int(match.group(1))
        counts_text = match.group(2)
        counts = {}

        for name, value in re.findall(r"(\w+)=(\d+)", counts_text):
            counts[name.lower()] = int(value)

        activity[second] = counts

    if not activity:
        return None

    scoring_length = min(SCORING_WINDOW, video_duration)

    if scoring_length <= 0:
        return None

    scoring_classes = [
        name.lower() for name in target_classes
    ]

    best_start = None
    best_score = -1

    last_start = max(0, math.ceil(video_duration) - 1)

    for start in range(last_start + 1):
        if start >= video_duration:
            break

        end = min(video_duration, start + scoring_length)
        score = 0

        for second in range(start, math.ceil(end)):
            counts = activity.get(second, {})

            score += sum(
                counts.get(name, 0)
                for name in scoring_classes
            )

        if score > best_score:
            best_score = score
            best_start = start

    if best_start is None or best_score <= 0:
        return None

    clip_start = max(0, best_start - PRE_ROLL_SECONDS)

    if video_duration >= OUTPUT_CLIP_LENGTH:
        clip_start = min(
            clip_start,
            video_duration - OUTPUT_CLIP_LENGTH
        )

    clip_start = max(0, clip_start)

    clip_duration = min(
        OUTPUT_CLIP_LENGTH,
        video_duration - clip_start
    )

    return clip_start, clip_duration


def identify_search_type(query):
    query = query.lower()

    incident_words = [
        "accident", "collision", "collide", "crash",
        "crashed", "hit", "hits", "dashed",
        "fell", "falling", "fall", "knocked down"
    ]

    if any(word in query for word in incident_words):
        return [
            "motorcycle", "bicycle", "car",
            "truck", "bus", "person"
        ], "Possible Incident Activity"

    if any(word in query for word in [
        "pedestrian", "person", "people", "man",
        "woman", "walking", "walk", "entering",
        "leaving", "running"
    ]):
        return ["person"], "Person Activity"

    if any(word in query for word in ["bus", "buses"]):
        return ["bus"], "Bus Activity"

    if any(word in query for word in ["truck", "lorry"]):
        return ["truck"], "Truck Activity"

    if any(word in query for word in ["car", "cars"]):
        return ["car"], "Car Activity"

    if any(word in query for word in [
        "bike", "bikes", "motorcycle", "motorcycles",
        "scooter", "scooty"
    ]):
        return ["motorcycle", "bicycle"], "Two-Wheeler Activity"

    if any(word in query for word in [
        "road", "traffic", "vehicle", "vehicles"
    ]):
        return [
            "car", "motorcycle", "bus", "truck", "bicycle"
        ], "Road Activity"

    return None, None


def get_video_html(filename, heading):
    video_path = os.path.join(UPLOAD_FOLDER, filename)

    version = (
        str(os.path.getmtime(video_path))
        if os.path.exists(video_path)
        else "1"
    )

    return (
        "<h3>" + heading + "</h3>"
        '<video width="640" controls>'
        '<source src="/uploads/' + filename
        + '?v=' + version + '" type="video/mp4">'
        "</video>"
    )


def make_voice_summary(language, selected_clip, result):
    time_match = re.search(
        r"Showing original CCTV footage from "
        r"(\d+(?:\.\d+)?) to (\d+(?:\.\d+)?) seconds",
        result
    )

    if language == "kn":
        if selected_clip and time_match:
            start, end = time_match.groups()

            return (
                f"CCTV ಹುಡುಕಾಟ ಪೂರ್ಣಗೊಂಡಿದೆ. "
                f"{start} ರಿಂದ {end} ಸೆಕೆಂಡುಗಳವರೆಗಿನ "
                f"ಮೂಲ CCTV ದೃಶ್ಯವನ್ನು ಆಯ್ಕೆ ಮಾಡಲಾಗಿದೆ. "
                f"ಈ ಆಯ್ಕೆ ವಸ್ತು ಪತ್ತೆ ಆಧಾರಿತವಾಗಿದೆ. "
                f"ಇದು ಅಪಘಾತ ಅಥವಾ ಘಟನೆಯನ್ನು ಖಚಿತಪಡಿಸುವುದಿಲ್ಲ."
            )

        return (
            "CCTV ಹುಡುಕಾಟ ಪೂರ್ಣಗೊಂಡಿದೆ. "
            "ಹೆಚ್ಚಿನ ಮಾಹಿತಿಗಾಗಿ ವಿಶ್ಲೇಷಣಾ ವರದಿಯನ್ನು ಪರಿಶೀಲಿಸಿ."
        )

    if language == "hi":
        if selected_clip and time_match:
            start, end = time_match.groups()

            return (
                f"CCTV खोज पूरी हो गई है। "
                f"{start} से {end} सेकंड तक का मूल CCTV वीडियो चुना गया है। "
                f"यह चयन वस्तुओं की पहचान पर आधारित है। "
                f"यह किसी दुर्घटना या घटना की पुष्टि नहीं करता।"
            )

        return (
            "CCTV खोज पूरी हो गई है। "
            "अधिक जानकारी के लिए विश्लेषण रिपोर्ट देखें।"
        )

    if language == "te":
        if selected_clip and time_match:
            start, end = time_match.groups()

            return (
                f"CCTV శోధన పూర్తయింది. "
                f"{start} నుండి {end} సెకన్ల వరకు ఉన్న అసలు CCTV వీడియోను "
                f"ఎంచుకున్నాము. ఈ ఎంపిక వస్తువుల గుర్తింపుపై ఆధారపడింది. "
                f"ఇది ప్రమాదాన్ని నిర్ధారించదు."
            )

        return (
            "CCTV శోధన పూర్తయింది. "
            "మరిన్ని వివరాల కోసం విశ్లేషణ నివేదికను చూడండి."
        )

    if language == "ta":
        if selected_clip and time_match:
            start, end = time_match.groups()

            return (
                f"CCTV தேடல் முடிந்தது. "
                f"{start} முதல் {end} விநாடிகள் வரையிலான "
                f"அசல் CCTV காட்சி தேர்ந்தெடுக்கப்பட்டது. "
                f"இந்தத் தேர்வு பொருள் கண்டறிதலை அடிப்படையாகக் கொண்டது. "
                f"இது விபத்தை உறுதிப்படுத்தாது."
            )

        return (
            "CCTV தேடல் முடிந்தது. "
            "மேலும் விவரங்களுக்கு பகுப்பாய்வு அறிக்கையைப் பார்க்கவும்."
        )

    if selected_clip and time_match:
        start, end = time_match.groups()

        return (
            f"CCTV search completed. "
            f"The original CCTV footage from {start} to {end} seconds "
            f"has been selected. This selection is based on object "
            f"detections. It does not confirm an accident or event."
        )

    return (
        "CCTV search completed. "
        "Please check the analysis report for more details. "
        "The results are based on object detection."
    )


@app.route("/", methods=["GET", "POST"])
def home():
    message = ""

    if request.method == "POST":
        if "video" not in request.files:
            message = "Please select a video."

        else:
            video = request.files["video"]

            if video.filename == "":
                message = "No video selected."

            elif allowed_file(video.filename):
                filename = secure_filename(video.filename)

                video_path = os.path.join(
                    app.config["UPLOAD_FOLDER"], filename
                )

                try:
                    video.save(video_path)

                    latest_file = os.path.join(
                        UPLOAD_FOLDER, "latest_upload.txt"
                    )

                    with open(latest_file, "w", encoding="utf-8") as f:
                        f.write(video_path)

                    if os.path.exists(SELECTED_CLIP_FILE):
                        os.remove(SELECTED_CLIP_FILE)

                    old_files = [
                        "analysed_video.mp4",
                        "analysed_video_web.mp4",
                        "combined_person_clip.mp4",
                        "combined_person_clip_web.mp4",
                        "bag_event_clip.mp4",
                        "accident_test_clip.mp4"
                    ]

                    for old_file in old_files:
                        old_path = os.path.join(
                            UPLOAD_FOLDER, old_file
                        )

                        if os.path.exists(old_path):
                            os.remove(old_path)

                    analyze_video(video_path)

                    analysed_path = os.path.join(
                        UPLOAD_FOLDER, "analysed_video.mp4"
                    )

                    if os.path.exists(analysed_path):
                        convert_video(
                            analysed_path,
                            os.path.join(
                                UPLOAD_FOLDER,
                                "analysed_video_web.mp4"
                            )
                        )

                    combined_path = os.path.join(
                        UPLOAD_FOLDER, "combined_person_clip.mp4"
                    )

                    if os.path.exists(combined_path):
                        convert_video(
                            combined_path,
                            os.path.join(
                                UPLOAD_FOLDER,
                                "combined_person_clip_web.mp4"
                            )
                        )

                    message = "Video uploaded and analysed successfully!"

                except Exception as error:
                    print("VIDEO PROCESSING ERROR:", error)

                    message = (
                        "Video processing failed. "
                        "Check the VS Code terminal."
                    )

            else:
                message = "Unsupported video format."

    return render_template("index.html", message=message)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    response = send_from_directory(UPLOAD_FOLDER, filename)

    response.headers["Cache-Control"] = (
        "no-store, no-cache, must-revalidate, max-age=0"
    )

    return response


@app.route("/download/selected")
def download_selected_clip():
    filename = get_selected_clip()

    if not filename:
        return "No selected CCTV clip is available. Search first."

    return send_from_directory(
        UPLOAD_FOLDER,
        filename,
        as_attachment=True,
        download_name="selected_original_cctv_clip.mp4"
    )


@app.route("/download/report")
def download_report():
    report_path = os.path.join(
        UPLOAD_FOLDER, "analysis_report.txt"
    )

    if not os.path.exists(report_path):
        return "Analysis report not found. Upload a video first."

    return send_from_directory(
        UPLOAD_FOLDER,
        "analysis_report.txt",
        as_attachment=True,
        download_name="IntelliCCTV_Analysis_Report.txt"
    )


@app.route("/search", methods=["POST"])
def search():
    query = request.form.get("query", "").strip().lower()
    language = request.form.get("language", "en")

    if language not in {"en", "kn", "hi", "te", "ta"}:
        language = "en"

    if not query:
        return "Please enter a search question."

    report_path = os.path.join(
        UPLOAD_FOLDER, "analysis_report.txt"
    )

    if not os.path.exists(report_path):
        return "Analysis report not found. Please upload a video first."

    with open(report_path, "r", encoding="utf-8") as report:
        report_text = report.read()

    if os.path.exists(SELECTED_CLIP_FILE):
        os.remove(SELECTED_CLIP_FILE)

    safe_query = html.escape(query)

    result = (
        "<h2>CCTV Search Results</h2>"
        "<p>Your question: " + safe_query + "</p>"
    )

    video_duration = find_video_duration(report_text)

    bag_query = any(word in query for word in [
        "bag", "handbag", "backpack", "suitcase",
        "stole", "stolen", "snatched"
    ])

    if bag_query:
        bag_timestamp = find_bag_timestamp(report_text)

        if bag_timestamp is None:
            result += (
                "<h3>Bag Detection Result</h3>"
                "<p>No handbag, backpack or suitcase was detected "
                "by the current AI model.</p>"
                "<p>This does not prove that no bag was present.</p>"
            )

        elif video_duration is None:
            result += (
                "<p>A bag was detected at approximately "
                + str(round(bag_timestamp, 2))
                + " seconds, but video duration could not be read.</p>"
            )

        else:
            start_time = max(0, bag_timestamp - 5)
            end_time = min(video_duration, bag_timestamp + 5)
            clip_duration = end_time - start_time

            video_path = get_latest_video_path()

            if not video_path:
                return "Original CCTV video not found. Please upload again."

            clip_path = os.path.join(
                UPLOAD_FOLDER, "bag_event_clip.mp4"
            )

            try:
                extract_clip(
                    video_path,
                    clip_path,
                    start_time,
                    clip_duration
                )

                record_selected_clip("bag_event_clip.mp4")

                result += (
                    "<h3>Bag Detection Result</h3>"
                    "<p>AI detected a bag at approximately "
                    + str(round(bag_timestamp, 2))
                    + " seconds.</p>"
                    "<p>Showing original CCTV footage from "
                    + str(round(start_time, 2))
                    + " to "
                    + str(round(end_time, 2))
                    + " seconds.</p>"
                    "<p>Detecting a bag does not confirm that "
                    "someone took it.</p>"
                )

                result += get_video_html(
                    "bag_event_clip.mp4",
                    "Original Bag Detection Clip"
                )

            except Exception as error:
                print("CLIP EXTRACTION ERROR:", error)

                return (
                    "Clip extraction failed. "
                    "Check the VS Code terminal."
                )

    else:
        target_classes, activity_title = identify_search_type(query)

        if target_classes is not None:
            if video_duration is None:
                result += "<p>Could not read the video duration.</p>"

            else:
                selected_window = find_activity_window(
                    report_text,
                    video_duration,
                    target_classes
                )

                if selected_window is None:
                    result += (
                        "<h3>" + activity_title + " Result</h3>"
                        "<p>No matching object detections were found "
                        "in the analysis report.</p>"
                        "<p>This does not prove the object was absent "
                        "from the original video.</p>"
                    )

                else:
                    start_time, clip_duration = selected_window
                    end_time = start_time + clip_duration

                    video_path = get_latest_video_path()

                    if not video_path:
                        return "Original CCTV video not found. Please upload again."

                    clip_path = os.path.join(
                        UPLOAD_FOLDER, "accident_test_clip.mp4"
                    )

                    try:
                        extract_clip(
                            video_path,
                            clip_path,
                            start_time,
                            clip_duration
                        )

                        record_selected_clip("accident_test_clip.mp4")

                        result += (
                            "<h3>" + activity_title + " Result</h3>"
                            "<p>The selected section has the highest "
                            "matching object detection activity for "
                            "the requested category.</p>"
                            "<p>Showing original CCTV footage from "
                            + str(round(start_time, 2))
                            + " to "
                            + str(round(end_time, 2))
                            + " seconds.</p>"
                            "<p>This selection is based on object "
                            "detections. It does not confirm an accident, "
                            "collision, fall or other action.</p>"
                        )

                        result += get_video_html(
                            "accident_test_clip.mp4",
                            "Selected Original CCTV Clip"
                        )

                    except Exception as error:
                        print("CLIP EXTRACTION ERROR:", error)

                        return (
                            "Clip extraction failed. "
                            "Check the VS Code terminal."
                        )

        else:
            result += (
                "<p>Sorry, this search category is not supported.</p>"
            )

    # Generate voice summary
    try:
        selected_clip = get_selected_clip() is not None

        voice_text = make_voice_summary(
            language,
            selected_clip,
            result
        )

        voice_url = generate_voice(voice_text, language)

        result += (
            "<h3>Voice Summary</h3>"
            '<audio controls>'
            '<source src="' + voice_url + '" type="audio/mpeg">'
            "Your browser does not support audio."
            "</audio>"
        )

    except Exception as error:
        print("VOICE GENERATION ERROR:", error)

        result += (
            "<p>Voice generation failed. "
            "Please check your internet connection.</p>"
        )

    return result


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )