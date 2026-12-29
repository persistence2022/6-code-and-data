from pathlib import Path
import sys
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'src'))
import pile
if __name__=='__main__':
    pile.static(base/'production/results/main')
