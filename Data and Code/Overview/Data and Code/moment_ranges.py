from pathlib import Path
import csv
import sys


DATA = Path(__file__).resolve().parent / "plot_data" / "Fig1"
CHANNELS = {"2.5": "d2p5", "6": "d6", "19.5": "d19p5"}


def read_table(name):
    with (DATA / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def intervals(samples, channels):
    samples = sorted(samples, key=lambda row: float(row["interface_m"]))
    depths = [float(row["interface_m"]) for row in samples]
    if depths != [5 + j / 256 for j in range(769)]:
        raise ValueError("The second interface must span 5 to 8 m with 769 uniformly spaced values including both endpoints.")
    reference = max(float(row["d6"]) for row in samples[::64])
    e = 0.01
    floor = 0.001 * reference
    for observation in channels:
        channel = CHANNELS[observation["depth_m"]]
        motion = float(observation["signal"])
        target = float(observation["target"])
        u = float(observation["signal_margin"])
        v = float(observation["target_margin"])
        low = motion * (1 - e) - floor
        high = motion * (1 + e) + floor
        full = []
        possible = []
        for row in samples:
            signal = float(row[channel])
            response = float(row["target"])
            interval = response * (1 - v), response * (1 + v)
            full.append(interval)
            lower = signal * (1 - u) * (1 - e) - floor
            upper = signal * (1 + u) * (1 + e) + floor
            if lower <= high and upper >= low:
                possible.append(interval)
        if not possible:
            raise ValueError("No profile admits any measurement in this interval.")
        yield (
            observation["depth_m"], len(possible), min(x[0] for x in full),
            max(x[1] for x in full), min(x[0] for x in possible),
            max(x[1] for x in possible), target,
        )


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["depth_m", "hits", "before_low", "before_high",
                     "union_low", "union_high", "target"])
    writer.writerows(intervals(read_table("TBAS_profiles.csv"), read_table("widths.csv")))


if __name__ == "__main__":
    main()
