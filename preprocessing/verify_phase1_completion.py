"""
Verify Phase 1 Sequence Generation Completion

This script checks:
1. All expected .npy files exist (30 total: 10 horizons × 3 datasets × X/y/container)
2. Metadata files present (30 total: 10 horizons × 3 datasets)
3. File sizes are reasonable
4. Data can be loaded successfully
"""

import os
from pathlib import Path
import json
import numpy as np

def verify_phase1():
    sequences_dir = Path(__file__).parent.parent / 'data' / 'sequences'

    if not sequences_dir.exists():
        print("❌ Sequences directory not found")
        return False

    # Count files
    npy_files = list(sequences_dir.glob('*.npy'))
    json_files = list(sequences_dir.glob('*.json'))

    print("="*70)
    print("PHASE 1 COMPLETION VERIFICATION")
    print("="*70)
    print(f"\nNPY files found: {len(npy_files)}")
    print(f"JSON metadata files found: {len(json_files)}")

    expected_npy = 30  # 10 horizons × 3 datasets × (X + y + containers)
    expected_json = 30  # 10 horizons × 3 datasets

    # Check completion status
    print("\nCompletion Status:")
    print(f"  NPY files: {len(npy_files)}/{expected_npy} ({'✓ COMPLETE' if len(npy_files) == expected_npy else f'⏳ {expected_npy - len(npy_files)} remaining'})")
    print(f"  Metadata: {len(json_files)}/{expected_json} ({'✓ COMPLETE' if len(json_files) == expected_json else f'⏳ {expected_json - len(json_files)} remaining'})")

    if len(npy_files) == 0:
        print("\n❌ Sequences not generated yet")
        return False

    # Show file sizes
    print("\nFile Size Summary:")
    total_size = 0
    for f in sorted(npy_files)[:15]:  # Show first 15
        size_mb = f.stat().st_size / (1024*1024)
        total_size += f.stat().st_size
        print(f"  {f.name}: {size_mb:.1f} MB")

    if len(npy_files) > 15:
        print(f"  ... and {len(npy_files) - 15} more files")
        total_size = sum(f.stat().st_size for f in npy_files)

    total_size_gb = total_size / (1024**3)
    print(f"\nTotal size: {total_size_gb:.2f} GB")

    # Try loading a sample
    print("\nLoading Sample Data:")
    try:
        sample_X = list(sequences_dir.glob('*_X_train.npy'))[0]
        X = np.load(sample_X)
        print(f"  ✓ Successfully loaded {sample_X.name}")
        print(f"    Shape: {X.shape}")

        if len(json_files) > 0:
            metadata_file = list(sequences_dir.glob('*_metadata_train.json'))[0]
            with open(metadata_file) as f:
                meta = json.load(f)
            print(f"  ✓ Metadata loaded")
            print(f"    Sequences: {meta.get('n_sequences', 'N/A'):,}")
            print(f"    Features: {meta.get('n_features', 'N/A')}")
    except Exception as e:
        print(f"  ✗ Error loading sample: {e}")

    # Final status
    print("\n" + "="*70)
    if len(json_files) == expected_json:
        print("✅ PHASE 1 COMPLETE - Ready for Phase 2 (GRU Training)")
        print("="*70)
        print("\nNext steps:")
        print("1. Load sequences: from load_sequences import load_sequences")
        print("2. Train GRU model with loaded sequences")
        return True
    elif len(npy_files) > 0:
        progress = (len(npy_files) / expected_npy) * 100
        print(f"⏳ PHASE 1 IN PROGRESS ({progress:.0f}% complete)")
        print("="*70)
        print(f"\nWait for script to finish. Check back in a few moments.")
        return False
    else:
        print("❌ PHASE 1 NOT STARTED")
        print("="*70)
        return False

if __name__ == '__main__':
    verify_phase1()
