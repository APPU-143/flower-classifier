"""
Standalone offline text-to-speech worker using pyttsx3.

Called in a SEPARATE process from Streamlit (app.py) so voice synthesis
never freezes the web app or hits COM threading issues on Windows.

Usage:
    python src/tts_worker.py "Text to speak" output.wav
"""

import os
import sys

import pyttsx3


def main():
    if len(sys.argv) != 3:
        print("Usage: python tts_worker.py <text> <output_wav_path>", file=sys.stderr)
        sys.exit(2)

    text = sys.argv[1]
    output_path = sys.argv[2]

    engine = pyttsx3.init()
    engine.setProperty("rate", 168)
    engine.save_to_file(text, output_path)
    engine.runAndWait()
    engine.stop()

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        print("Voice engine did not create a non-empty WAV file.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
