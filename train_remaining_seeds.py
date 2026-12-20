"""
train_remaining_seeds.py
Huấn luyện tiếp 4 seeds còn lại: 123, 456, 789, 999 từ 50k lên 500k.
Lưu checkpoints tại 200k và 500k.
Sau đó đánh giá tổng thể cả 5 policies (42, 123, 456, 789, 999) qua 3 mốc (50k, 200k, 500k)
trên 50 development workloads (seeds 9000..9049).
"""
import time
import json
import torch
from train_continue_500k import train_single_seed_to_500k, compare_three_milestones

def run_remaining():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    remaining_seeds = [123, 456, 789, 999]
    all_seeds = [42, 123, 456, 789, 999]

    print("=" * 95)
    print("CONTINUING TRAINING FOR REMAINING 4 SEEDS (123, 456, 789, 999) TO 500k")
    print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 95)

    t_start = time.time()
    for idx, s in enumerate(remaining_seeds, 1):
        print(f"\n>>> [{idx}/4] Training Seed {s} from 50k to 500k transitions...")
        t_seed = time.time()
        train_single_seed_to_500k(seed=s, lambda_r=1.5, device=device)
        print(f">>> Seed {s} finished in {time.time() - t_seed:.1f}s")

    print(f"\nAll 4 seeds completed in {time.time() - t_start:.1f}s.")
    print("\nRunning comprehensive 3-milestone comparison on all 5 policies...")
    summary = compare_three_milestones(seeds=all_seeds, lambda_r=1.5, device=device)

    with open("milestones_5seeds_dev_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nSaved full summary to milestones_5seeds_dev_summary.json")

if __name__ == "__main__":
    run_remaining()
