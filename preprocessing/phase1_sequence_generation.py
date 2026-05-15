"""
Phase 1: Sequence Generation for GRU-based Short-Term Resource Prediction
===========================================================================

Converts engineered time-series data into sliding window sequences suitable
for GRU model training. Creates separate prediction targets for 1-10 steps ahead.

Author: Data Science Team
Date: 2026-05-11
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, Dict, List
import json
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SequenceGenerator:
    """Generates sliding window sequences from engineered time-series data."""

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
        logger.info(f"Initialized SequenceGenerator")
        logger.info(f"  Lookback window: {lookback_window} steps")
        logger.info(f"  Prediction horizons: 1-{max_horizon} steps")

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

    def create_sequences(self, df: pd.DataFrame, dataset_name: str) -> Dict[int, Tuple[List, List, List]]:
        logger.info(f"Creating sequences for {dataset_name}...")
        
        if self.feature_cols is None:
            self.feature_cols = self.determine_feature_columns(df)

        df = df.sort_values(['new_container_id', 'timestamp']).reset_index(drop=True)
        sequences_by_horizon = {h: ([], [], []) for h in range(1, self.max_horizon + 1)}

        containers = df['new_container_id'].unique()
        logger.info(f"Processing {len(containers)} containers...")

        total_sequences = 0
        valid_sequences = 0

        for container_id in containers:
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
                    y = [target_row[metric] if not pd.isna(target_row[metric]) else np.nan for metric in self.target_metrics]

                    if any(np.isnan(v) for v in y):
                        continue

                    X_list, y_list, container_ids = sequences_by_horizon[horizon]
                    X_list.append(X)
                    y_list.append(y)
                    container_ids.append(container_id)

        logger.info(f"  Total sequence positions checked: {total_sequences:,}")
        logger.info(f"  Valid input sequences (no NaN): {valid_sequences:,}")

        for horizon in range(1, self.max_horizon + 1):
            X_list, y_list, _ = sequences_by_horizon[horizon]
            logger.info(f"  Horizon {horizon} step(s): {len(X_list):,} sequences")

        return sequences_by_horizon

    def sequences_to_csv(self, sequences_by_horizon: Dict, output_dir: str, dataset_name: str) -> Dict:
        logger.info(f"Saving sequences to CSV files...")
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        file_info = {}

        for horizon in range(1, self.max_horizon + 1):
            X_list, y_list, container_ids = sequences_by_horizon[horizon]

            if len(X_list) == 0:
                logger.warning(f"  Horizon {horizon}: No valid sequences, skipping")
                continue

            X_array = np.array(X_list)
            y_array = np.array(y_list)

            X_filename = f"sequences_horizon_{horizon}_X_{dataset_name}.csv"
            X_path = output_path / X_filename

            X_df_data = []
            for seq_idx, X_seq in enumerate(X_array):
                row_dict = {'sequence_id': seq_idx, 'container_id': container_ids[seq_idx]}
                for step in range(X_seq.shape[0]):
                    for feat_idx, feat_col in enumerate(self.feature_cols):
                        col_name = f"step_{step:03d}_{feat_col}"
                        row_dict[col_name] = X_seq[step, feat_idx]
                X_df_data.append(row_dict)

            X_df = pd.DataFrame(X_df_data)
            X_df.to_csv(X_path, index=False)
            logger.info(f"  Saved {X_filename}: {len(X_df):,} sequences")

            y_filename = f"sequences_horizon_{horizon}_y_{dataset_name}.csv"
            y_path = output_path / y_filename

            y_df_data = []
            for seq_idx, y_vec in enumerate(y_array):
                row_dict = {'sequence_id': seq_idx}
                for metric_idx, metric in enumerate(self.target_metrics):
                    row_dict[f"target_{metric}"] = y_vec[metric_idx]
                y_df_data.append(row_dict)

            y_df = pd.DataFrame(y_df_data)
            y_df.to_csv(y_path, index=False)
            logger.info(f"  Saved {y_filename}: {len(y_df):,} targets")

            metadata = {
                'horizon': horizon,
                'dataset': dataset_name,
                'n_sequences': len(X_array),
                'lookback_window': self.lookback_window,
                'n_features': X_array.shape[2],
                'feature_names': self.feature_cols,
                'n_target_metrics': len(self.target_metrics),
                'target_metrics': self.target_metrics,
                'X_shape': [len(X_array), self.lookback_window, X_array.shape[2]],
                'y_shape': [len(y_array), len(self.target_metrics)],
            }

            metadata_filename = f"sequences_horizon_{horizon}_metadata_{dataset_name}.json"
            metadata_path = output_path / metadata_filename

            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"  Saved {metadata_filename}")
            file_info[horizon] = {'X_file': str(X_path), 'y_file': str(y_path), 'metadata_file': str(metadata_path), 'n_sequences': len(X_array)}

        return file_info

    def process_file(self, input_filepath: str, output_dir: str, dataset_name: str) -> bool:
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing: {Path(input_filepath).name}")
        logger.info(f"Dataset: {dataset_name}")
        logger.info(f"{'='*70}")

        try:
            df = self.load_data(input_filepath)
            sequences_by_horizon = self.create_sequences(df, dataset_name)
            file_info = self.sequences_to_csv(sequences_by_horizon, output_dir, dataset_name)
            logger.info(f"\n✓ {dataset_name.upper()} dataset processed successfully")
            return True

        except Exception as e:
            logger.error(f"Error processing {input_filepath}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def process_all_datasets(self, data_dir: str, output_dir: str) -> bool:
        logger.info(f"\n{'#'*70}")
        logger.info("PHASE 1: SEQUENCE GENERATION - ALL DATASETS")
        logger.info(f"{'#'*70}")
        logger.info(f"Lookback window: {self.lookback_window} steps")
        logger.info(f"Prediction horizons: 1-{self.max_horizon} steps")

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
        logger.error(f"Make sure you have engineered feature files in: {data_dir}")
        return False

    logger.info(f"Data input directory: {data_dir}")
    logger.info(f"Sequence output directory: {output_dir}")

    generator = SequenceGenerator(lookback_window=240, max_horizon=10)
    success = generator.process_all_datasets(str(data_dir), str(output_dir))

    return success


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
