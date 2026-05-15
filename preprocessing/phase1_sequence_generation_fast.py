"""
Phase 1: Sequence Generation - OPTIMIZED FAST VERSION
======================================================

Uses NumPy binary format (.npy) instead of CSV for 10-100x faster execution.

Author: Data Science Team
Date: 2026-05-11
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List
import json
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class FastSequenceGenerator:
    """Generates sliding window sequences using NumPy format (10-100x faster than CSV)."""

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
        logger.info(f"Initialized FastSequenceGenerator (NumPy format)")
        logger.info(f"  Lookback window: {lookback_window} steps")
        logger.info(f"  Prediction horizons: 1-{max_horizon} steps")
        logger.info(f"  Output format: NumPy binary (.npy) - 10-100x faster")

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

    def create_sequences(self, df: pd.DataFrame, dataset_name: str) -> Dict[int, tuple]:
        logger.info(f"Creating sequences for {dataset_name}...")

        if self.feature_cols is None:
            self.feature_cols = self.determine_feature_columns(df)

        df = df.sort_values(['new_container_id', 'timestamp']).reset_index(drop=True)
        sequences_by_horizon = {h: {'X': [], 'y': [], 'container_ids': []} for h in range(1, self.max_horizon + 1)}

        containers = df['new_container_id'].unique()
        logger.info(f"Processing {len(containers)} containers...")

        total_sequences = 0
        valid_sequences = 0

        for idx, container_id in enumerate(containers):
            if (idx + 1) % 5 == 0:
                logger.info(f"  Processing container {idx + 1}/{len(containers)}...")

            container_data = df[df['new_container_id'] == container_id].copy()
            n_rows = len(container_data)

            if n_rows < self.lookback_window + self.max_horizon:
                continue

            for i in range(self.lookback_window, n_rows - self.max_horizon):
                total_sequences += 1
                X = container_data.iloc[i - self.lookback_window:i][self.feature_cols].values

                if np.isnan(X).any():
                    continue

                valid_sequences += 1

                for horizon in range(1, self.max_horizon + 1):
                    target_idx = i + horizon - 1
                    target_row = container_data.iloc[target_idx]
                    y = np.array([target_row[metric] if not pd.isna(target_row[metric]) else np.nan for metric in self.target_metrics])

                    if np.isnan(y).any():
                        continue

                    sequences_by_horizon[horizon]['X'].append(X)
                    sequences_by_horizon[horizon]['y'].append(y)
                    sequences_by_horizon[horizon]['container_ids'].append(container_id)

        logger.info(f"  Checked {total_sequences:,} positions, {valid_sequences:,} valid")

        # Convert lists to numpy arrays
        for horizon in range(1, self.max_horizon + 1):
            sequences_by_horizon[horizon]['X'] = np.array(sequences_by_horizon[horizon]['X'])
            sequences_by_horizon[horizon]['y'] = np.array(sequences_by_horizon[horizon]['y'])
            logger.info(f"  Horizon {horizon}: {len(sequences_by_horizon[horizon]['X']):,} sequences")

        return sequences_by_horizon

    def save_sequences_numpy(self, sequences_by_horizon: Dict, output_dir: str, dataset_name: str) -> Dict:
        """Save sequences in NumPy binary format (MUCH faster than CSV)."""
        logger.info(f"Saving sequences in NumPy format (.npy files)...")
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        file_info = {}

        for horizon in range(1, self.max_horizon + 1):
            data = sequences_by_horizon[horizon]
            X_array = data['X']
            y_array = data['y']
            container_ids = data['container_ids']

            if len(X_array) == 0:
                logger.warning(f"  Horizon {horizon}: No sequences, skipping")
                continue

            # Save X sequences (shape: n_sequences, lookback_window, n_features)
            X_filename = f"sequences_horizon_{horizon}_X_{dataset_name}.npy"
            X_path = output_path / X_filename
            np.save(X_path, X_array)
            logger.info(f"  Saved {X_filename}: {len(X_array):,} sequences")

            # Save y targets (shape: n_sequences, 4 metrics)
            y_filename = f"sequences_horizon_{horizon}_y_{dataset_name}.npy"
            y_path = output_path / y_filename
            np.save(y_path, y_array)
            logger.info(f"  Saved {y_filename}: {len(y_array):,} targets")

            # Save container IDs
            container_filename = f"sequences_horizon_{horizon}_containers_{dataset_name}.npy"
            container_path = output_path / container_filename
            np.save(container_path, np.array(container_ids, dtype=object))
            logger.info(f"  Saved {container_filename}: {len(container_ids):,} container IDs")

            # Save metadata
            metadata = {
                'horizon': horizon,
                'dataset': dataset_name,
                'format': 'NumPy binary (.npy)',
                'n_sequences': int(len(X_array)),
                'lookback_window': self.lookback_window,
                'n_features': int(X_array.shape[2]) if X_array.ndim == 3 else 0,
                'feature_names': self.feature_cols,
                'n_target_metrics': len(self.target_metrics),
                'target_metrics': self.target_metrics,
                'X_shape': [int(len(X_array)), self.lookback_window, int(X_array.shape[2]) if X_array.ndim == 3 else 0],
                'y_shape': [int(len(y_array)), len(self.target_metrics)],
                'files': {
                    'X': X_filename,
                    'y': y_filename,
                    'container_ids': container_filename,
                    'metadata': f"sequences_horizon_{horizon}_metadata_{dataset_name}.json"
                }
            }

            metadata_filename = f"sequences_horizon_{horizon}_metadata_{dataset_name}.json"
            metadata_path = output_path / metadata_filename
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"  Saved {metadata_filename}")

            file_info[horizon] = metadata

        return file_info

    def process_file(self, input_filepath: str, output_dir: str, dataset_name: str) -> bool:
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing: {Path(input_filepath).name}")
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"{'='*70}")

        try:
            df = self.load_data(input_filepath)
            sequences_by_horizon = self.create_sequences(df, dataset_name)
            file_info = self.save_sequences_numpy(sequences_by_horizon, output_dir, dataset_name)
            logger.info(f"\n✓ {dataset_name.upper()} processed successfully (NumPy format)")
            return True

        except Exception as e:
            logger.error(f"Error: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def process_all_datasets(self, data_dir: str, output_dir: str) -> bool:
        logger.info(f"\n{'#'*70}")
        logger.info("PHASE 1: SEQUENCE GENERATION - FAST VERSION (NumPy)")
        logger.info(f"{'#'*70}")
        logger.info(f"Lookback window: {self.lookback_window} steps")
        logger.info(f"Prediction horizons: 1-{self.max_horizon} steps")
        logger.info(f"Output format: NumPy binary (.npy) - 10-100x faster than CSV")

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

    generator = FastSequenceGenerator(lookback_window=240, max_horizon=10)
    success = generator.process_all_datasets(str(data_dir), str(output_dir))

    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
