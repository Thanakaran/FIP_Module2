"""
Utility to load Phase 1 sequences from NumPy format.

Usage:
    from load_sequences import load_sequences

    # Load all sequences for horizon 1
    X_train, y_train, train_info = load_sequences('train', horizon=1)
    X_val, y_val, val_info = load_sequences('val', horizon=1)
    X_test, y_test, test_info = load_sequences('test', horizon=1)

    print(f"Training shape: {X_train.shape} -> {y_train.shape}")
"""

import numpy as np
import json
from pathlib import Path
from typing import Tuple, Dict, Any


def load_sequences(dataset: str, horizon: int = 1, data_dir: str = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Load sequences from NumPy format.

    Args:
        dataset: 'train', 'val', or 'test'
        horizon: prediction horizon (1-10)
        data_dir: optional custom data directory (defaults to ../data/sequences)

    Returns:
        (X_sequences, y_targets, metadata)
        - X_sequences: shape (n_sequences, 240, 34) - input sequences
        - y_targets: shape (n_sequences, 4) - target values
        - metadata: dict with sequence information
    """

    # Determine data directory
    if data_dir is None:
        data_dir = Path(__file__).parent.parent / 'data' / 'sequences'
    else:
        data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    # Load sequences
    X_file = data_dir / f"sequences_horizon_{horizon}_X_{dataset}.npy"
    y_file = data_dir / f"sequences_horizon_{horizon}_y_{dataset}.npy"
    metadata_file = data_dir / f"sequences_horizon_{horizon}_metadata_{dataset}.json"

    if not X_file.exists():
        raise FileNotFoundError(f"Sequences not found: {X_file}\nMake sure you've run phase1_sequence_generation_fast.py")

    print(f"Loading {dataset} sequences (horizon {horizon})...")

    # Load arrays
    X = np.load(X_file)
    y = np.load(y_file)

    # Load metadata
    with open(metadata_file, 'r') as f:
        metadata = json.load(f)

    print(f"  ✓ Loaded {len(X):,} sequences")
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")

    return X, y, metadata


def load_all_horizons(dataset: str, data_dir: str = None) -> Dict[int, Tuple[np.ndarray, np.ndarray, Dict]]:
    """
    Load all 10 prediction horizons for a dataset.

    Args:
        dataset: 'train', 'val', or 'test'
        data_dir: optional custom data directory

    Returns:
        Dictionary mapping horizon -> (X, y, metadata)
    """

    all_sequences = {}

    for horizon in range(1, 11):
        try:
            X, y, metadata = load_sequences(dataset, horizon=horizon, data_dir=data_dir)
            all_sequences[horizon] = (X, y, metadata)
        except FileNotFoundError as e:
            print(f"Warning: Could not load horizon {horizon}: {e}")

    return all_sequences


def load_all_datasets(data_dir: str = None) -> Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray, Dict]]]:
    """
    Load all datasets and horizons.

    Returns:
        Dictionary: dataset -> horizon -> (X, y, metadata)
    """

    all_data = {}

    for dataset in ['train', 'val', 'test']:
        print(f"\nLoading {dataset} dataset...")
        all_data[dataset] = load_all_horizons(dataset, data_dir=data_dir)

    return all_data


# Example usage
if __name__ == '__main__':
    print("="*70)
    print("Loading Phase 1 Sequences (NumPy Format)")
    print("="*70)

    try:
        # Load training data for horizon 1
        X_train, y_train, metadata_train = load_sequences('train', horizon=1)

        print(f"\n{'='*70}")
        print("TRAINING DATA")
        print(f"{'='*70}")
        print(f"Input shape: {X_train.shape}")
        print(f"  - Sequences: {X_train.shape[0]:,}")
        print(f"  - Timesteps: {X_train.shape[1]}")
        print(f"  - Features: {X_train.shape[2]}")
        print(f"\nTarget shape: {y_train.shape}")
        print(f"  - Sequences: {y_train.shape[0]:,}")
        print(f"  - Metrics: {y_train.shape[1]}")
        print(f"\nTarget metrics: {metadata_train['target_metrics']}")

        # Load validation data
        X_val, y_val, _ = load_sequences('val', horizon=1)
        print(f"\nValidation: {X_val.shape[0]:,} sequences")

        # Load test data
        X_test, y_test, _ = load_sequences('test', horizon=1)
        print(f"Test: {X_test.shape[0]:,} sequences")

        print(f"\n{'='*70}")
        print("✓ All sequences loaded successfully!")
        print(f"{'='*70}")

        # Show example
        print(f"\nExample sequence (first training sample):")
        print(f"  Input timestep 0: {X_train[0, 0, :5]} ...")
        print(f"  Input timestep 239: {X_train[0, -1, :5]} ...")
        print(f"  Target: {y_train[0]}")

    except FileNotFoundError as e:
        print(f"Error: {e}")
        print(f"\nMake sure you've run phase1_sequence_generation_fast.py first!")
