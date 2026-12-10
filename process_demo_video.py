"""Turns the raw silent screen recording into the final submission video.

    python process_demo_video.py

What it does
  (a) Prepends a 3-second branded title card (project, club, candidate name and registration number).
  (b) Adds a slim dark bar with the Google four-colour stripe ABOVE the recording (the canvas grows by 44 px) carrying
      "Saurjyesh Mekap | 25BAI10312" for the whole video. The recording itself is untouched, so the overlay can
      never hide a UI element, and the picture stays sharp (H.264, CRF 18).
  (c) Adds a clear male neural voiceover (Microsoft Edge TTS) timed to the recording's own sentence timeline,
      then normalises it (loudnorm, 48 kHz, AAC 192 kbps).

Voice engines (--engine): auto (default: edge, then espeak), edge, espeak, tone (pipeline self-test), none.
Edge TTS needs internet:  pip install edge-tts.  Needs ffmpeg and Pillow.
Voices: en-US-ChristopherNeural (default), en-IN-PrabhatNeural, en-US-AndrewMultilingualNeural, en-US-BrianMultilingualNeural.
"""
import argparse
import asyncio
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAME, REG_NO = "Saurjyesh Mekap", "25BAI10312"
TITLE_LINE = "Student Support Ticket Classifier \u2014 GDGC VIT Bhopal (AI/ML Team)"
INK, BLUE, WHITE = (32, 33, 36), (26, 115, 232), (255, 255, 255)
STRIPE = [(66, 133, 244), (234, 67, 53), (251, 188, 4), (52, 168, 83)]   # Google blue, red, yellow, green
BAR_H = 44
GAP = 0.1
INTRO = "Student Support Ticket Classifier, by Saurjyesh Mekap."   # spoken over the title card

# (start, end, text): sentence slots on the raw recording's own timeline, in seconds. The text is phonetic for TTS.
NARRATION = [
    (0.0, 12.86, 'This demonstration presents the Student Support Ticket Classifier, an end-to-end machine learning routing pipeline built for the Google Developer Groups on Campus, V-I-T Bhopal, A-I and Machine Learning Task Round...'),
    (13.16, 17.87, 'The notebook shows the project structure and the system architecture diagram.'),
    (18.17, 25.46, 'A reproducible dataset of 600 synthetic tickets, 150 per class, spans academics, hostel, technical support, and administration.'),
    (26.16, 28.73, 'The build evolved through seven versions...'),
    (29.03, 34.17, 'Version one scored 98.75 percent, which proved the data was too easy.'),
    (34.47, 38.33, 'Version two added mixed-intent tickets and a tuning script.'),
    (38.63, 42.06, 'Version three added overfitting diagnosis and repeated cross-validation.'),
    (42.36, 45.79, 'Versions four and five removed random spelling errors.'),
    (46.09, 51.66, 'Version six expanded the data to 600 tickets and tuned the confidence gate.'),
    (51.96, 54.53, 'Version seven corrected the report text.'),
    (55.23, 61.23, 'Training uses a leak-free, stratified 80-20 split... 480 tickets for training, 120 for testing.'),
    (61.53, 69.67, 'The baseline, T-F I-D-F with Logistic Regression, reaches 95.8 percent accuracy and a macro F-1 score of 95.8 percent.'),
    (69.97, 74.69, 'The alternative, T-F I-D-F with Calibrated Linear S-V-C, reaches 95.0 percent.'),
    (74.99, 79.27, 'Both stay within four points of cross-validation, so neither overfits.'),
    (79.57, 88.14, 'The confusion matrix shows five errors, all mixed-intent tickets, such as a washroom complaint combined with a lab software request.'),
    (88.44, 93.16, 'The stronger cue words win, and the wrong department is chosen.'),
    (93.86, 97.29, 'The Fast A-P-I web interface is now live...'),
    (97.59, 100.16, 'First, an unseen F-F-C-S slot clash.'),
    (100.46, 105.6, 'The model returns academics at 63 percent, and manual review is false.'),
    (105.9, 111.47, 'Second, an ambiguous ticket: hostel Block 2 Wi-Fi failing during an online quiz.'),
    (111.77, 115.63, 'Technical support scores 38 percent and hostel 36 percent.'),
    (115.93, 122.79, 'The margin is only two points, so the dual-threshold rule fires, and manual review becomes true.'),
    (123.09, 127.37, 'Third, a request for a biryani restaurant near Bhopal station.'),
    (127.67, 132.81, 'All four probabilities sit near 25 percent, so a human reviews it.'),
    (133.11, 138.69, 'Further experiments follow... A bonafide certificate request routes to administration at 79 percent.'),
    (138.99, 142.41, 'A vague message about going home is flagged.'),
    (142.71, 147.0, 'Random letters and an empty box are both marked uncertain.'),
    (147.7, 149.41, 'Automated verification runs next...'),
    (149.71, 160.43, 'The test cases script sends eight inputs through the live predict A-P-I endpoint: four clear tickets, one ambiguous ticket, and three irrelevant or empty inputs.'),
    (160.73, 162.01, 'All eight pass.'),
    (162.31, 172.17, 'The repository also holds the README, the dataset generator, and the project report as a Word document, so every result can be reproduced.'),
]


def run(cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def probe(path, entry="format=duration"):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", entry, "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout.strip().split("\n")[0]
    return out


def load_font(size, bold=True):
    names = (["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"] if bold else ["DejaVuSans.ttf", "arial.ttf", "Arial.ttf"])
    for base in ("/usr/share/fonts/truetype/dejavu/", "/Library/Fonts/", "C:/Windows/Fonts/", ""):
        for n in names:
            try:
                return ImageFont.truetype(base + n, size)
            except Exception:
                continue
    return ImageFont.load_default()


def wrap(draw, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur]


def stripe(d, width, y0, y1):
    for k, col in enumerate(STRIPE):
        d.rectangle([width * k // 4, y0, width * (k + 1) // 4, y1], fill=col)


def make_title_card(path, width, height, logo):
    img = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(img)
    stripe(d, width, 0, 16)
    stripe(d, width, height - 16, height)
    y = 120
    if logo and Path(logo).exists():
        lg = Image.open(logo).convert("RGB")
        lw = 760
        lg = lg.resize((lw, int(lg.height * lw / lg.width)))
        img.paste(lg, ((width - lw) // 2, y))
        y += lg.height + 70
    big, mid = load_font(58), load_font(50)
    for ln in wrap(d, TITLE_LINE, big, width - 260):
        d.text((width // 2, y), ln, font=big, fill=INK, anchor="ma")
        y += 74
    y += 26
    x0 = (width - 360) // 2
    for k, col in enumerate(STRIPE):
        d.rectangle([x0 + 90 * k, y, x0 + 90 * (k + 1), y + 8], fill=col)
    y += 54
    d.text((width // 2, y), f"{NAME} | Reg No: {REG_NO}", font=mid, fill=BLUE, anchor="ma")
    img.save(path)


def make_top_bar(path, width):
    img = Image.new("RGB", (width, BAR_H), INK)
    d = ImageDraw.Draw(img)
    stripe(d, width, BAR_H - 4, BAR_H)
    d.text((width // 2, (BAR_H - 4) // 2), f"{NAME} | {REG_NO}", font=load_font(23), fill=WHITE, anchor="mm")
    img.save(path)


# ----------------------------------------------------------------------------- voice
async def _edge(items, voice, rate, out_dir):
    import edge_tts
    for i, text in enumerate(items):
        await edge_tts.Communicate(text, voice, rate=rate).save(str(out_dir / f"c{i:02d}.mp3"))
        print(f"  voice clip {i + 1}/{len(items)}", end="\r")
    print()


def synth(engine, items, voice, rate, out_dir):
    """Returns the engine actually used, or None if no voice could be made. Writes c00.*, c01.* ..."""
    order = ["edge", "espeak"] if engine == "auto" else [engine]
    for eng in order:
        try:
            if eng == "edge":
                asyncio.run(_edge(items, voice, rate, out_dir))
                return "edge"
            if eng == "espeak":
                exe = shutil.which("espeak-ng") or shutil.which("espeak")
                if not exe:
                    raise RuntimeError("espeak not installed")
                for i, text in enumerate(items):
                    run([exe, "-v", "en-us+m3", "-s", "150", "-w", out_dir / f"c{i:02d}.wav", text])
                return "espeak"
            if eng == "tone":                      # self-test: a quiet tone as long as the text would take to say
                for i, text in enumerate(items):
                    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                         f"sine=frequency=200:duration={max(len(text.split()) / 2.5, 0.8):.2f}", out_dir / f"c{i:02d}.wav"])
                return "tone"
        except Exception as exc:
            print(f"[warn] voice engine '{eng}' failed: {exc}")
    return None


def clip_path(out_dir, i):
    for ext in ("mp3", "wav"):
        p = out_dir / f"c{i:02d}.{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(f"missing voice clip {i}")


def build_narration(items_timed, title_s, total_s, out_dir, sr=48000):
    """Place every clip at its slot (shifted by the title card), speed it up a little if it would overrun, join with silence."""
    cursor, pieces, k = 0.0, [], 0

    def silence(sec):
        nonlocal k
        k += 1
        p = out_dir / f"s{k:03d}.wav"
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"anullsrc=r={sr}:cl=mono", "-t", f"{sec:.3f}", p])
        return p

    for i, (start, nxt) in enumerate(items_timed):
        src = clip_path(out_dir, i)
        dur = float(probe(src))
        begin = max(start, cursor + GAP)
        window = (nxt if nxt is not None else total_s) - begin - 0.05
        tempo = 1.0
        if dur > window > 0.5:
            tempo = min(1.3, dur / window)
        wav = out_dir / f"p{i:02d}.wav"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", f"atempo={tempo:.3f}", "-ar", sr, "-ac", "1", wav])
        if begin - cursor > 0.01:
            pieces.append(silence(begin - cursor))
        pieces.append(wav)
        cursor = begin + dur / tempo
    if total_s - cursor > 0.01:
        pieces.append(silence(total_s - cursor))
    lst = out_dir / "audio_list.txt"
    lst.write_text("\n".join(f"file '{p.as_posix()}'" for p in pieces), encoding="utf-8")
    joined = out_dir / "narration_raw.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", joined])
    final = out_dir / "narration.wav"
    run(["ffmpeg", "-y", "-loglevel", "error", "-i", joined, "-af", "highpass=f=80,equalizer=f=3200:t=q:w=1.2:g=2,acompressor=threshold=-20dB:ratio=2.5:attack=5:release=80,loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", sr, "-ac", "1", final])
    return final


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=str(ROOT / "demo" / "raw_demo_silent.mp4"))
    ap.add_argument("--output", default=str(ROOT / f"demo_{NAME.replace(' ', '_')}_{REG_NO}.mp4"))
    ap.add_argument("--logo", default=str(ROOT / "assets" / "gdgc_logo.png"))
    ap.add_argument("--voice", default="en-US-ChristopherNeural")
    ap.add_argument("--rate", default="+0%", help='speaking rate, e.g. "+5%%"')
    ap.add_argument("--engine", default="auto", choices=["auto", "edge", "espeak", "tone", "none"])
    ap.add_argument("--title-seconds", type=float, default=3.0)
    ap.add_argument("--preview", type=float, default=0, help="only process the first N seconds (quick test)")
    a = ap.parse_args()

    src = Path(a.input)
    if not src.exists():
        sys.exit(f"Input video not found: {src}")
    w, h = int(probe(src, "stream=width")), int(probe(src, "stream=height"))
    src_dur = float(probe(src))
    out_h = h + BAR_H
    title_s = a.title_seconds
    total_s = title_s + (min(src_dur, a.preview) if a.preview else src_dur)

    work = Path(tempfile.mkdtemp(prefix="demo_"))
    card, bar = work / "title.png", work / "bar.png"
    make_title_card(card, w, out_h, a.logo)
    make_top_bar(bar, w)

    # ---- narration
    audio = None
    if a.engine != "none":
        timed_slots = [(title_s + s, e, t) for s, e, t in NARRATION if (not a.preview or s < a.preview)]
        texts = [INTRO] + [t for _, _, t in timed_slots]
        used = synth(a.engine, texts, a.voice, a.rate, work)
        if used:
            starts = [0.25] + [s for s, _, _ in timed_slots]
            nexts = starts[1:] + [None]
            audio = build_narration(list(zip(starts, nexts)), title_s, total_s, work)
            print(f"Voice engine: {used}" + (f" ({a.voice})" if used == "edge" else ""))
        else:
            print("[warn] no voice engine available: writing the video WITHOUT voice. "
                  "Run this script on a machine with internet and `pip install edge-tts`.")

    # ---- video: title card + padded recording, top bar over everything
    fc = (f"[0:v]fps=25,format=yuv420p,setsar=1,fade=t=out:st={max(title_s - 0.4, 0):.2f}:d=0.4[t];"
          f"[1:v]fps=25,pad={w}:{out_h}:0:{BAR_H}:color=0x{INK[0]:02x}{INK[1]:02x}{INK[2]:02x},format=yuv420p,setsar=1[m];"
          f"[t][m]concat=n=2:v=1:a=0[c];[c][2:v]overlay=0:0,format=yuv420p[v]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", f"{title_s}", "-i", card]
    cmd += (["-t", f"{a.preview}"] if a.preview else []) + ["-i", src, "-i", bar]
    if audio:
        cmd += ["-i", audio]
    cmd += ["-filter_complex", fc, "-map", "[v]"]
    if audio:
        cmd += ["-map", "3:a", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-movflags", "+faststart", "-shortest", a.output]
    run(cmd)
    shutil.rmtree(work, ignore_errors=True)
    dur = float(probe(a.output))
    print(f"Wrote {a.output}  ({int(dur // 60)}:{int(dur % 60):02d}, {w}x{out_h}, voice: {'yes' if audio else 'no'})")


if __name__ == "__main__":
    main()
