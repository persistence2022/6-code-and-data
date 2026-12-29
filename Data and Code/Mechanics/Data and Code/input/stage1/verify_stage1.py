import csv,sys,subprocess,hashlib,os
from pathlib import Path
import numpy as np
import scipy

ROOT=Path(__file__).resolve().parent
def digest(p):
    with p.open("rb")as fh:return hashlib.file_digest(fh,"sha256").hexdigest()
def table(name):
    with (ROOT/name).open(encoding="utf-8-sig",newline="")as f:return list(csv.DictReader(f))
def run(*args):
    print("Run"," ".join(args),flush=True)
    subprocess.run([sys.executable,"-B","-X","utf8",*args],cwd=ROOT,check=True)
def main():
    if not __debug__ or os.environ.get('PYTHONOPTIMIZE'):
        raise RuntimeError("Run with Python assertions enabled")
    print("Interpreter",sys.version.split()[0],"NumPy",np.__version__,"SciPy",scipy.__version__,flush=True)
    for t in table("context/sources.csv"):
        assert digest(ROOT/"context"/t["filename"])==t["SHA256"]
    files=[q for q in (ROOT/"reference").glob("*.csv")]+[ROOT/"reference"/"LICENSE.txt"]
    before={q.name:digest(q) for q in files}
    run("extract_reference.py","--cache","reference/upstream")
    assert {q.name:digest(q)for q in files}==before
    print("Reference tables reproduced byte for byte. Four companion tables match.",flush=True)
    for prog in ["verify_pilot.py","verify_controls.py","check_scaling.py","verify_frame.py","verify_observation.py","verify_layers.py","verify_bands.py"]:
        run(prog)
    d=table("pilot_grid.csv");assert len(d)==270
    for j in ("1","2","3"):
        r=[x for x in d if x["stateID"]==j];assert len(r)==90
        s=[x for x in r if int(x["full"])==1]
        print("DS"+j, "K>0",sum(int(x["K"])>0 for x in r),"K>2",sum(int(x["K"])>2 for x in r),
              "max",max(int(x["K"])for x in r),"complete",len(s),"positive complete",sum(int(x["K"])>0 for x in s))
    print('Completed numerical checks. No USFOS time histories used.')
if __name__=='__main__':main()
