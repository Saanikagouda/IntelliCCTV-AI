from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(app.root_path, "uploads")
print("UPLOAD LOCATION:", UPLOAD_FOLDER)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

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
                video.save(os.path.join(UPLOAD_FOLDER, filename))
                message = "Video uploaded successfully!"

            else:
                message = "Unsupported video format."

    return render_template("index.html", message=message)

if __name__ == "__main__":
    app.run(debug=True)