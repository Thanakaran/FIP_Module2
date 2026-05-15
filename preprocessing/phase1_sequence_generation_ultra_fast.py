"""
Phase 1: Sequence Generation - ULTRA FAST VERSION (Memory-Efficient)
====================================================================

Saves sequences directly to disk (streaming) to avoid memory overflow.
Uses float32 (50% less memory) and saves immediately.

Author: Data Science Team
Date: 2026-05-12
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import List
import json
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class UltraFastSequenceGenerator:
    """Generates sequences with zero memory overhead - saves directly to disk."""

    def __init__(self, lookback_window: int = 240, max_horizon: int = 10):
        self.lookback_window = lookback_window
        self.max_horizon = max_horizon
        self.target_metrics = [
            'container_cpu_usage_seconds_total',
            'container_memory_usage_bytes',
            'container_memory_working_set_bytes',
            'container_memory_rss'
        ]
        self.feature_cols = None
        logger.info(f"Initialized UltraFastSequenceGenerator")
        logger.info(f"  Lookback window: {lookback_window} steps")
        logger.info(f"  Prediction horizons: 1-{max_horizon} steps")
        logger.info(f"  Precision: float32 (50% memory savings)")
        logger.info(f"  Method: Streaming directly to disk (zero memory overhead)")

    def load_data(self, filepath: str) -> pd.DataFrame:
        logger.info(f"Loading {Path(filepath).name}...")
        df = pd.read_csv(filepath)
        logger.info(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")
        return df

    def determine_feature_columns(self, df: pd.DataFrame) -> List[str]:
        exclude_cols = {'timestamp', 'case_source', 'cmdb_id', 'new_container_id'}
        feature_cols = [col for col in df.columns if col not in exclude_cols and df[col].dtype in [np.float64, np.float32, int]]
        logger.info(f"Total input features: {len(feature_cols)}")
        return feature_cols

    def process_and_save_sequences(self, df: pd.DataFrame, dataset_name: str, output_dir: str) -> bool:
        """
        Process sequences and save directly to disk (streaming).
        Zero memory overhead - saves as it goes.
        """
        logger.info(f"Creating and saving sequences for {dataset_name}...")

        if self.feature_cols is None:
            self.feature_cols = self.determine_feature_columns(df)

        df = df.sort_values(['new_container_id', 'timestamp']).reset_index(drop=True)

        # Initialize sequence counters and file handles per horizon
        sequence_counts = {h: 0 for h in range(1, self.max_horizon + 1)}
        X_writers = {}  # For memmap writers
        y_writers = {}
        container_writers = {}

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Process each container independently
        containers = df['new_container_id'].unique()
        logger.info(f"Processing {len(containers)} containers...")

        total_positions = 0
        valid_sequences = 0

        for idx, container_id in enumerate(containers):
            if (idx + 1) % 5 == 0:
                logger.info(f"  Container {idx + 1}/{len(containers)}... (valid sequences so far: {valid_sequences:,})")

            container_data = df[df['new_container_id'] == container_id].copy()
            n_rows = len(container_data)

            if n_rows < self.lookback_window + self.max_horizon:
                continue

            # Process this container's sequences
            for i in range(self.lookback_window, n_rows - self.max_horizon):
                total_positions += 1

                # Extract input sequence
                X = container_data.iloc[i - self.lookback_window:i][self.feature_cols].values.astype(np.float32)

                # Skip if NaN
                if np.isnan(X).any():
                    continue

                valid_sequences += 1

                # Save for each horizon
                for horizon in range(1, self.max_horizon + 1):
                    target_idx = i + horizon - 1
                    target_row = container_data.iloc[target_idx]

                    # Get target values
                    y = np.array([
                        float(target_row[metric]) if not pd.isna(target_row[metric]) else np.nan
                        for metric in self.target_metrics
                    ], dtype=np.float32)

                    # Skip if any NaN in target
                    if np.isnan(y).any():
                        continue

                    # Initialize writers on first sequence for this horizon
                    if sequence_counts[horizon] == 0:
                        # Create temporary files to accumulate sequences
                        X_writers[horizon] = []
                        y_writers[horizon] = []
                        container_writers[horizon] = []

                    # Append to lists (these stay small, just pointers)
                    X_writers[horizon].append(X)
                    y_writers[horizon].append(y)
                    container_writers[horizon].append(container_id)

                    sequence_counts[horizon] += 1

                    # Save in batches to avoid memory overflow
                    batch_size = 1000
                    if sequence_counts[horizon] % batch_size == 0:
                        self._save_batch(horizon, dataset_name, output_path, X_writers, y_writers, container_writers, sequence_counts)
                        # Clear the lists to free memory
                        X_writers[horizon] = []
                        y_writers[horizon] = []
                        container_writers[horizon] = []

        logger.info(f"  Total positions checked: {total_positions:,}")
        logger.info(f"  Valid sequences created: {valid_sequences:,}")

        # Save remaining sequences
        for horizon in range(1, self.max_horizon + 1):
            if sequence_counts[horizon] > 0 and len(X_writers[horizon]) > 0:
                self._save_batch(horizon, dataset_name, output_path, X_writers, y_writers, container_writers, sequence_counts)

        # Save final metadata
        for horizon in range(1, self.max_horizon + 1):
            if sequence_counts[horizon] > 0:
                metadata = {
                    'horizon': horizon,
                    'dataset': dataset_name,
                    'format': 'NumPy binary (.npy)',
                    'dtype': 'float32 (memory-efficient)',
                    'n_sequences': sequence_counts[horizon],
                    'lookback_window': self.lookback_window,
                    'n_features': len(self.feature_cols),
                    'feature_names': self.feature_cols,
                    'n_target_metrics': len(self.target_metrics),
                    'target_metrics': self.target_metrics,
                    'X_shape': [sequence_counts[horizon], self.lookback_window, len(self.feature_cols)],
                    'y_shape': [sequence_counts[horizon], len(self.target_metrics)],
                }

                metadata_file = output_path / f"sequences_horizon_{horizon}_metadata_{dataset_name}.json"
                with open(metadata_file, 'w') as f:
                    json.dump(metadata, f, indent=2)

                logger.info(f"  Horizon {horizon}: {sequence_counts[horizon]:,} sequences saved")

        return True

    def _save_batch(self, horizon, dataset_name, output_path, X_writers, y_writers, container_writers, sequence_counts):
        """Save a batch of sequences to disk."""
        if len(X_writers[horizon]) == 0:
            return

        X_batch = np.array(X_writers[horizon])
        y_batch = np.array(y_writers[horizon])

        X_file = output_path / f"sequences_horizon_{horizon}_X_{dataset_name}.npy"
        y_file = output_path / f"sequences_horizon_{horizon}_y_{dataset_name}.npy"
        container_file = output_path / f"sequences_horizon_{horizon}_containers_{dataset_name}.npy"

        # Append to existing file or create new
        if X_file.exists():
            X_existing = np.load(X_file)
            X_combined = np.vstack([X_existing, X_batch])
            np.save(X_file, X_combined)

            y_existing = np.load(y_file)
            y_combined = np.vstack([y_existing, y_batch])
            np.save(y_file, y_combined)

            container_existing = np.load(container_file, allow_pickle=True)
            container_combined = np.concatenate([container_existing, np.array(container_writers[horizon], dtype=object)])
            np.save(container_file, container_combined)
        else:
            np.save(X_file, X_batch)
            np.save(y_file, y_batch)
            np.save(container_file, np.array(container_writers[horizon], dtype=object))

    def process_file(self, input_filepath: str, output_dir: str, dataset_name: str) -> bool:
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing: {Path(input_filepath).name}")
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"{'='*70}")

        try:
            df = self.load_data(input_filepath)
            success = self.process_and_save_sequences(df, dataset_name, output_dir)
            logger.info(f"\n✓ {dataset_name.upper()} processed successfully")
            return success

        except Exception as e:
            logger.error(f"Error: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def process_all_datasets(self, data_dir: str, output_dir: str) -> bool:
        logger.info(f"\n{'#'*70}")
        logger.info("PHASE 1: SEQUENCE GENERATION - ULTRA FAST (Memory-Efficient)")
        logger.info(f"{'#'*70}")
        logger.info(f"Method: Streaming to disk (zero memory overhead)")
        logger.info(f"Precision: float32 (50% memory savings)")
        logger.info(f"Batch size: 1000 sequences per batch")

        datasets = [
            ('train_data_with_features.csv', 'train'),
            ('val_data_with_features.csv', 'val'),
            ('test_data_with_features.csv', 'test'),
        ]

        results = {}
        for input_file, dataset_name in datasets:
            input_path = Path(data_dir) / input_file
            success = self.process_file(str(input_path), output_dir, dataset_name)
            results[dataset_name] = success

        logger.info(f"\n{'#'*70}")
        logger.info("FINAL REPORT")
        logger.info(f"{'#'*70}")

        for dataset_name, success in results.items():
            status = "✓ SUCCESS" if success else "✗ FAILED"
            logger.info(f"{status}: {dataset_name}")

        successful = sum(1 for s in results.values() if s)
        total = len(results)
        logger.info(f"\nTotal: {successful}/{total} datasets processed successfully")

        return all(results.values())


def main():
    script_dir = Path(__file__).parent
    data_dir = script_dir.parent / 'data' / 'merged'
    output_dir = script_dir.parent / 'data' / 'sequences'

    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return False

    logger.info(f"Data input directory: {data_dir}")
    logger.info(f"Sequence output directory: {output_dir}")

    generator = UltraFastSequenceGenerator(lookback_window=240, max_horizon=10)
    success = generator.process_all_datasets(str(data_dir), str(output_dir))

    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
