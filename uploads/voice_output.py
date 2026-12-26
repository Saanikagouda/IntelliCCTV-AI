from gtts import gTTS
import os

def generate_voice(text, language="en"):

    output_folder = os.path.join(
        os.path.dirname(__file__), "..", "static"
    )

    os.makedirs(output_folder, exist_ok=True)

    output_path = os.path.join(
        output_folder, "voice_output.mp3"
    )

    speech = gTTS(text=text, lang=language)
    speech.save(output_path)

    return "/static/voice_output.mp3"