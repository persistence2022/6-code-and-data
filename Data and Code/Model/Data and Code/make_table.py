from pathlib import Path
import csv
import sys

def entries(source):
    names = {"Fix": "Fixed", "Head": "Published", "K75": "Condensed", "K80": "Condensed",
             "P75d5": "Inertial", "P75d8": "Inertial", "P80d5": "Inertial", "P80d8": "Inertial"}
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(names) or {r["label"] for r in rows} != names.keys():
        raise ValueError("The modal data must contain exactly one row per support model.")
    for item in rows:
        yield [item["label"], names[item["label"]], float(item["foundation_horiz_kg"]) / 1000.0,
               int(item["active"]), int(item["nmode"]), float(item["f1_Hz"]),
               100.0 * float(item["participation_Y"])]

def main():
    source = Path(__file__).resolve().with_name("Modal_data.csv")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "basis", "foundation_t", "active", "modes", "f1_Hz", "participation_pct"])
    writer.writerows(entries(source))

if __name__ == "__main__":
    main()
