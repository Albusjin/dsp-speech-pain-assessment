"""Create voiced calibration, low, medium and high fixtures for the A/B seam."""
import argparse
import csv
from pathlib import Path
import wave

import numpy as np


def write_csv(data, relative, fields, rows):
    with (data / relative).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)


def generate(root, seed):
    data = root / "raw"
    (data / "Annotations").mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    people, manifest, breath = [], [], []
    for person in range(12):
        pid = f"p{person:03d}"
        people.append([pid, "NA", 22, "1", "0", "1", "0"])
        for condition, scores in (("LW", [0, 0, 2]), ("LC", [4, 7])):
            for trial, score in enumerate(scores):
                for pos, prompt in enumerate((101, 102, 99999)):
                    utterance = 3 * trial + pos + 1
                    manifest.append([pid, condition, utterance, prompt, score, max(score, 1), 0])
                    if pos == 0 and trial % 2 == 0:
                        breath.append([pid, condition, utterance, prompt])
                    time = np.arange(7200 + 100 * pos + 50 * person + 100 * score) / 16000
                    phase = 2 * np.pi * (150 + 4 * score + person + pos) * time
                    signal = 0.28 * np.sin(phase) + 0.11 * np.sin(2 * phase) + 0.07 * np.sin(3 * phase)
                    signal *= (0.8 + 0.2 * np.sin(2 * np.pi * 5 * time))
                    signal += rng.normal(0, 0.002 + score / 1000, len(time))
                    pcm = np.round(signal * 32767).astype("<i2")
                    with wave.open(str(data / f"{pid}.{condition}.{utterance}.{prompt}.wav"), "wb") as out:
                        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        out.writeframes(pcm.tobytes())
    write_csv(data, "meta_audio.csv", ["PID", "COND", "UTTNUM", "UTTID", "PAIN LEVEL", "REVISED PAIN", "ACTION LABEL"], manifest)
    write_csv(data, "meta_participant.csv", ["PID", "GENDER", "AGE", "LW", "RW", "LC", "RC"], people)
    write_csv(data, "Annotations/Audible_Breath.csv", ["PID", "COND", "UTTNUM", "UTTID"], breath)
    (root / "dev_pids.txt").write_text("".join(f"tame_p{i:03d}\n" for i in range(7, 12)), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.seed)


if __name__ == "__main__":
    main()
