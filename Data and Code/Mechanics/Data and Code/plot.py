import os,sys,importlib
from pathlib import Path
home=Path(__file__).resolve().parent
sys.path.insert(0,str(home.parent/'Figures/Sources'))
sys.path.insert(0,str(home/'src'))
sys.dont_write_bytecode=True
def main():
    order={'mechanics':'S8','bounds':'S6','evidence':'S1 S3 S4 S5 S7','foundation':'S9','screening':'S2'}
    requested=sys.argv[1:]
    if set(requested)-set(' '.join(order.values()).split()):raise ValueError(requested)
    for module,names in order.items():
        for k in names.split():
            if not requested or k in requested:
                getattr(importlib.import_module(module),'f'+k)()
if __name__=='__main__':main()
