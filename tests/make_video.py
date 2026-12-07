"""Wrap an audio file into a small .mp4 with a video track (test fixture).

Usage: python tests/make_video.py speech.wav out.mp4
"""

import sys

import av
import numpy as np


def make_video(audio_path: str, out_path: str, fps: int = 5) -> None:
    with av.open(audio_path) as src, av.open(out_path, "w") as out:
        video = out.add_stream("mpeg4", rate=fps)
        video.width, video.height, video.pix_fmt = 160, 120, "yuv420p"
        audio = out.add_stream("aac", rate=44100, layout="stereo")
        seconds = 0.0
        for frame in src.decode(audio=0):
            seconds += frame.samples / frame.sample_rate
            frame.pts = None
            out.mux(audio.encode(frame))
        out.mux(audio.encode(None))
        for i in range(int(seconds * fps) + 1):
            image = np.full((120, 160, 3), (i * 7) % 255, dtype=np.uint8)
            out.mux(video.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(video.encode(None))


if __name__ == "__main__":
    make_video(sys.argv[1], sys.argv[2])
