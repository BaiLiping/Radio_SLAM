"""Export the standalone player to 1080p H.264 with Chrome, Playwright and FFmpeg."""

import argparse
import base64
import shutil
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent / "outputs" / "waveform"


@contextmanager
def _encoder(path, names, seconds, rate):
    """Repeat each observation at 30 fps without interpolating estimator states."""
    with TemporaryDirectory() as folder:
        meta = Path(folder) / "chapters.txt"
        chapters = [
            f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={i * seconds * 1000}\n"
            f"END={(i + 1) * seconds * 1000}\ntitle={name}\n"
            for i, name in enumerate(names)
        ]
        meta.write_text(";FFMETADATA1\n" + "".join(chapters), encoding="utf-8")
        destination = path.with_suffix(".tmp.mp4")
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "-framerate",
            str(rate),
            "-i",
            "-",
            "-f",
            "ffmetadata",
            "-i",
            str(meta),
            "-map",
            "0:v",
            "-map_chapters",
            "1",
            "-an",
            "-vf",
            "fps=30,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "16",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                yield encoder.stdin
            finally:
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError(f"FFmpeg failed to export {path}")
        destination.replace(path)


def export(page, player, reel, individual):
    page.goto(player.resolve().as_uri())
    names, keys, laps, frames = page.evaluate(
        "[methods, D.keys, D.laps.length, D.laps[0].truth.length]"
    )
    if frames != 40:
        raise ValueError("This video schedule expects 40 frames per lap")
    if individual:
        individual.mkdir(parents=True, exist_ok=True)
    # The overview follows the same lap for every method, with a second
    # to read each final score. Individual films use real experiment time.
    with _encoder(reel, names, 9, 5) as overview:
        for i, name in enumerate(names):
            print(f"Rendering {name}", flush=True)
            bank = []
            for trial in range(laps if individual else 1):
                for frame in range(frames):
                    png = base64.b64decode(
                        page.evaluate("a => exportFrame(...a)", [i, trial, frame])
                    )
                    if not trial:
                        overview.write(png)
                    if individual:
                        bank.append(png)
                if not trial:
                    overview.write(png * 5)
                if individual:
                    bank.extend([png, png])
            if individual:
                titles = [f"Lap {n + 1}" for n in range(laps)]
                with _encoder(individual / f"{keys[i]}.mp4", titles, 21, 2) as video:
                    for png in bank:
                        video.write(png)


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", type=Path, default=ROOT / "playback.html")
    parser.add_argument("--reel", type=Path, default=ROOT / "Radio-SLAM.mp4")
    parser.add_argument(
        "--individual", type=Path, help="Also export the three laps for each method"
    )
    options = parser.parse_args()
    with sync_playwright() as driver:
        browser = driver.chromium.launch(
            headless=True, executable_path=shutil.which("google-chrome")
        )
        export(browser.new_page(), options.player, options.reel, options.individual)
        browser.close()
