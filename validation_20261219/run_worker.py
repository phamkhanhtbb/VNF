import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paired_train

if __name__ == "__main__":
    arm = sys.argv[1]
    seed = int(sys.argv[2])
    phase = int(sys.argv[3])
    paired_train.run(arm, seed, phase)
    print("DONE", arm, seed, phase, flush=True)
