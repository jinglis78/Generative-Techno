from pathlib import Path
import numpy as np
import soundfile as sf
import pyrubberband as pyrb

# Parent directory containing the BPM folders
LOOPS_ROOT = Path(
    "/Users/jinglis/Desktop/Desktop - James’s MacBook Pro/"
    "packs/Freshly Squeezed Samples - Dave Parkinson Trance Essentials/"
    "DPTE Drum Loops"
)

TARGET_BPM = 140
SOURCE_BPMS = range(134, 140)

BEATS_PER_BAR = 4
BARS = 2

# Output directory
OUTPUT_DIR = Path(
    "/Users/jinglis/Documents/PhD/Deep Learning for Audio and Music/"
    "generative_audio/DPTE Drum Loops - 140 BPM - converted"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Exact two-bar duration at 140 BPM
target_duration = (
    60 / TARGET_BPM * BEATS_PER_BAR * BARS
)

converted = []
skipped = []

for bpm in SOURCE_BPMS:

    source_folder = LOOPS_ROOT / f"DPTE Drum Loops - {bpm} BPM"

    if not source_folder.exists():
        print(f"Folder not found: {source_folder}")
        continue

    print(f"\nProcessing {bpm} BPM")

    wav_files = list(source_folder.rglob("*.wav"))
    wav_files += list(source_folder.rglob("*.WAV"))

    print(f"Found {len(wav_files)} WAV files")

    for wav_path in wav_files:

        try:
            # Read original audio
            audio, sr = sf.read(
                str(wav_path),
                dtype="float32"
            )

            original_duration = len(audio) / sr

            # Calculate original loop length in bars
            original_bar_duration = (
                60 / bpm * BEATS_PER_BAR
            )

            original_bars = (
                original_duration / original_bar_duration
            )

            # Only process files containing at least two bars
            if original_bars < BARS:
                skipped.append(wav_path.name)
                continue

            # Time-stretch while preserving pitch
            stretch_rate = TARGET_BPM / bpm

            stretched = pyrb.time_stretch(
                audio,
                sr,
                stretch_rate
            )

            # Calculate exact output length
            target_samples = round(target_duration * sr)

            if len(stretched) < target_samples:
                skipped.append(wav_path.name)
                continue

            # Take exactly two bars
            output_audio = stretched[:target_samples]

            # Save output
            output_name = (
                f"{bpm}BPM_{wav_path.stem}_140BPM_2bar.wav"
            )

            output_path = OUTPUT_DIR / output_name

            sf.write(
                str(output_path),
                output_audio,
                sr,
                subtype="PCM_24"
            )

            converted.append(output_path)

            print(
                f"  Converted: {wav_path.name} | "
                f"{original_bars:.2f} bars | "
                f"{original_duration:.2f}s -> "
                f"{len(output_audio) / sr:.3f}s"
            )

        except Exception as exc:
            print(f"  Error processing {wav_path.name}: {exc}")


print("\n========== SUMMARY ==========")
print(f"Converted: {len(converted)}")
print(f"Skipped: {len(skipped)}")
print(f"Target BPM: {TARGET_BPM}")
print(f"Target bars: {BARS}")
print(f"Target duration: {target_duration:.3f}s")
print(f"Output folder: {OUTPUT_DIR}")