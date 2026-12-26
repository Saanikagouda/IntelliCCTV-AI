from flask import Flask, render_template, request,send_from_directory
from werkzeug.utils import secure_filename
import os
from uploads.person_detection import analyze_video
app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

print("UPLOAD LOCATION:", UPLOAD_FOLDER)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv"}

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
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
                video.save(video_path)
                message = "Video uploaded successfully! Starting AI analysis..."
                analyze_video(video_path)
                message = "Video uploaded and analysed successfully!"


            else:
                message = "Unsupported video format."

    return render_template("index.html", message=message)


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )
@app.route("/search", methods=["POST"])
def search():

    query = request.form.get("query", "")

    report_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        "analysis_report.txt"
    )

    if not os.path.exists(report_path):
        return "Analysis report not found."

    with open(report_path, "r", encoding="utf-8") as report:
        report_text = report.read()

    if "people" in query.lower() or "person" in query.lower():

        return (
            report_text.replace("\n", "<br>")

            + '<br><br><h2>AI Analysed CCTV Video</h2>'
            + '<video width="640" controls>'
            + '<source src="/uploads/analysed_video_web.mp4?v=2" type="video/mp4">'
            + '</video>'
            + '<br><br><h2>Original Combined CCTV Clip</h2>'
            + '<video width="640" controls>'
            + '<source src="/uploads/combined_person_clip_web.mp4?v=2" type="video/mp4">'
            + '</video>'
        )

    return "Search received: " + query


if __name__ == "__main__":
    app.run(debug=True)