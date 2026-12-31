# SPDX-License-Identifier: GPL-3.0-only
"""Streaming, offline speech recognition for the optional DREN voice runtime."""
import json
import sys


def recognize(recognizer, stream, rate):
    """Yield changes and complete utterances from mono, signed 16-bit PCM."""
    previous = ""
    while data := stream.read(2 * (rate // 10)):
        if recognizer.AcceptWaveform(data):
            text = json.loads(recognizer.Result()).get("text", "").strip()
            if text:
                yield {"final": text}
            elif previous:
                yield {"partial": ""}
            previous = ""
        else:
            text = json.loads(recognizer.PartialResult()).get("partial", "").strip()
            if text != previous:
                yield {"partial": text}
                previous = text
    text = json.loads(recognizer.FinalResult()).get("text", "").strip()
    if text:
        yield {"final": text}


def main():
    try:
        import vosk
    except ImportError:
        print(json.dumps({"error": "Install Vosk in the local voice runtime."}), flush=True)
        return 1
    try:
        vosk.SetLogLevel(-1)
        rate = int(sys.argv[2])
        model = vosk.Model(model_path=sys.argv[1])
        decoder = vosk.KaldiRecognizer(model, rate)
        # A launched interpreter may still fail while importing Vosk or loading
        # the model. Only start microphone capture once PCM can be consumed.
        print(json.dumps({"ready": True}), flush=True)
        for event in recognize(decoder, sys.stdin.buffer, rate):
            print(json.dumps(event), flush=True)
    except Exception:
        print(json.dumps({"error": "Local speech recognition failed. Check the Vosk model and input format."}), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
