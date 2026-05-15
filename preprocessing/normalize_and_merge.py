#!/usr/bin/env python3
"""
Module 2: Split Data and Normalize with Training-Only Statistics
CORRECTED WORKFLOW: Split → Calculate Training Stats → Normalize All Splits

This ensures no data leakage:
1. Split data into train/val/test FIRST (by case)
2. Calculate normalization stats on TRAINING split only
3. Apply training stats to normalize validation and test splits
4. Save three separate files with proper isolation

Starting from: 2024-06-24 15:30:00 (1719223200)
"""

import sys
import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class SplitAndNormalizer:
    """Split data into train/val/test and normalize using training-only statistics"""

    def __init__(self, processed_data_path: str, output_path: str):
        """Initialize splitter"""
        self.processed_data_path = Path(processed_data_path).resolve()
        self.output_path = Path(output_path).resolve()
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.training_stats = {}
        self.core_metrics = [
            'container_cpu_usage_seconds_total',
            'container_cpu_system_seconds_total',
            'container_cpu_user_seconds_total',
            'container_memory_usage_bytes',
            'container_memory_working_set_bytes',
            'container_memory_rss',
            'container_memory_cache'
        ]

        # Train/Val/Test split definition (by case)
        self.train_cases = ['complex_case2', 'single_case2']
        self.val_cases = ['single_case1']
        self.test_cases = ['complex_case1']
        self.all_cases = self.train_cases + self.val_cases + self.test_cases

        # Starting timestamp: 2024-06-24 15:30:00 UTC
        self.start_timestamp = 1719223200

        logger.info(f"Initialized SplitAndNormalizer")
        logger.info(f"Train cases: {self.train_cases}")
        logger.info(f"Val cases: {self.val_cases}")
        logger.info(f"Test cases: {self.test_cases}")

    def _load_case(self, case_name: str) -> pd.DataFrame:
        """Load a single case CSV"""
        filepath = self.processed_data_path / f"{case_name}_merged.csv"
        if not filepath.exists():
            logger.error(f"File not found: {filepath}")
            return None
        try:
            df = pd.read_csv(filepath)
            df['case_source'] = case_name
            logger.info(f"Loaded {case_name}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading {case_name}: {e}")
            return None

    def _load_all_cases(self) -> pd.DataFrame:
        """Load and concatenate all cases"""
        logger.info("\n[STEP 1] Loading all cases...")
        all_dfs = []
        for case_name in self.all_cases:
            df = self._load_case(case_name)
            if df is not None:
                all_dfs.append(df)

        if not all_dfs:
            logger.error("Failed to load any cases")
            return None

        merged_df = pd.concat(all_dfs, ignore_index=True)
        logger.info(f"✓ Loaded all cases: {len(merged_df):,} total rows")
        return merged_df

    def _split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train/val/test by case"""
        logger.info("\n[STEP 2] Splitting data into train/val/test by case...")

        train_df = df[df['case_source'].isin(self.train_cases)].copy()
        val_df = df[df['case_source'].isin(self.val_cases)].copy()
        test_df = df[df['case_source'].isin(self.test_cases)].copy()

        logger.info(f"Training split: {len(train_df):,} rows ({100*len(train_df)/len(df):.1f}%)")
        logger.info(f"Validation split: {len(val_df):,} rows ({100*len(val_df)/len(df):.1f}%)")
        logger.info(f"Test split: {len(test_df):,} rows ({100*len(test_df)/len(df):.1f}%)")

        return train_df, val_df, test_df

    def _calculate_training_stats(self, train_df: pd.DataFrame) -> Dict:
        """Calculate normalization statistics on TRAINING split ONLY"""
        logger.info("\n[STEP 3] Calculating normalization stats on TRAINING split only...")

        training_stats = {}
        for metric in self.core_metrics:
            if metric not in train_df.columns:
                continue
            mean = float(train_df[metric].mean())
            std = float(train_df[metric].std())
            if std == 0:
                std = 1.0
            training_stats[metric] = {
                'mean': mean,
                'std': std,
                'min': float(train_df[metric].min()),
                'max': float(train_df[metric].max()),
                'count': int(len(train_df))
            }

        self.training_stats = training_stats
        logger.info(f"✓ Calculated stats for {len(training_stats)} metrics")
        return training_stats

    def _normalize_split(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """Normalize a split using TRAINING statistics"""
        logger.info(f"Normalizing {split_name} split using training stats...")

        df_norm = df.copy()
        for metric in self.core_metrics:
            if metric not in self.training_stats:
                continue
            stats = self.training_stats[metric]
            mean = stats['mean']
            std = stats['std']
            if std > 0:
                df_norm[metric] = (df[metric] - mean) / std
            else:
                df_norm[metric] = 0

        logger.info(f"✓ Normalized {split_name}: {len(df_norm):,} rows")
        return df_norm

    def _reassign_timestamps_continuous(self, df: pd.DataFrame, start_timestamp: int) -> pd.DataFrame:
        """Reassign timestamps to be continuous"""
        df = df.copy()
        original_timestamps = sorted(df['timestamp'].unique())
        ts_interval = 15
        new_timestamps = np.arange(start_timestamp, start_timestamp + (len(original_timestamps) * ts_interval), ts_interval)
        ts_mapping = dict(zip(original_timestamps, new_timestamps))
        df['timestamp'] = df['timestamp'].map(ts_mapping)
        return df

    def _save_split_files(self, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> Dict[str, str]:
        """Save train/val/test split files"""
        logger.info(f"\n[STEP 4] Saving split files with training-only normalization...")

        col_order = ['timestamp', 'case_source', 'cmdb_id', 'new_container_id'] + self.core_metrics

        # Save splits
        train_path = self.output_path / "train_data_normalized.csv"
        val_path = self.output_path / "val_data_normalized.csv"
        test_path = self.output_path / "test_data_normalized.csv"

        train_df[col_order].to_csv(train_path, index=False)
        val_df[col_order].to_csv(val_path, index=False)
        test_df[col_order].to_csv(test_path, index=False)

        logger.info(f"✓ Saved training split: {train_path.name}")
        logger.info(f"✓ Saved validation split: {val_path.name}")
        logger.info(f"✓ Saved test split: {test_path.name}")

        # Save stats
        stats_path = self.output_path / "normalization_stats_train.json"
        with open(stats_path, 'w') as f:
            json.dump(self.training_stats, f, indent=2)
        logger.info(f"✓ Saved stats: {stats_path.name}")

        # Save metadata
        metadata = {
            'created': str(pd.Timestamp.now()),
            'workflow': 'SPLIT_FIRST_NORMALIZE_AFTER',
            'normalization_basis': 'TRAINING_SPLIT_ONLY',
            'training_rows': len(train_df),
            'validation_rows': len(val_df),
            'test_rows': len(test_df),
            'total_rows': len(train_df) + len(val_df) + len(test_df),
            'training_percentage': f"{100*len(train_df)/(len(train_df)+len(val_df)+len(test_df)):.1f}%",
            'normalization_metrics': self.core_metrics,
            'data_leakage_fixed': True
        }

        metadata_path = self.output_path / "split_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        return {
            'train_data': str(train_path),
            'val_data': str(val_path),
            'test_data': str(test_path),
            'training_stats': str(stats_path),
            'metadata': str(metadata_path)
        }

    def process(self) -> Dict[str, str]:
        """Execute the corrected preprocessing pipeline"""
        # Load all cases
        merged_df = self._load_all_cases()
        if merged_df is None:
            return {}

        # Split data
        train_df, val_df, test_df = self._split_data(merged_df)

        # Calculate training stats
        self._calculate_training_stats(train_df)

        # Normalize all splits with training stats
        train_norm = self._normalize_split(train_df, "TRAINING")
        val_norm = self._normalize_split(val_df, "VALIDATION")
        test_norm = self._normalize_split(test_df, "TEST")

        # Reassign timestamps
        logger.info("\nReassigning timestamps for continuous time series...")
        current_ts = self.start_timestamp
        train_norm = self._reassign_timestamps_continuous(train_norm, current_ts)
        current_ts = int(train_norm['timestamp'].max()) + 15
        val_norm = self._reassign_timestamps_continuous(val_norm, current_ts)
        current_ts = int(val_norm['timestamp'].max()) + 15
        test_norm = self._reassign_timestamps_continuous(test_norm, current_ts)

        # Save files
        results = self._save_split_files(train_norm, val_norm, test_norm)
        return results


def main():
    """Main entry point"""
    script_dir = Path(__file__).parent.parent
    processed_data_path = script_dir / "data" / "processed"
    output_path = script_dir / "data" / "merged"

    logger.info(f"\n{'='*70}")
    logger.info("MODULE 2: SPLIT & NORMALIZE (CORRECTED WORKFLOW)")
    logger.info(f"{'='*70}\n")

    processor = SplitAndNormalizer(str(processed_data_path), str(output_path))
    results = processor.process()

    if not results:
        logger.error("Processing failed")
        return False

    logger.info(f"\n{'='*70}")
    logger.info("✓ SUCCESS: CORRECTED NORMALIZATION COMPLETE!")
    logger.info(f"{'='*70}")
    logger.info(f"\nOutput Files:")
    logger.info(f"  ✓ Training split: {results['train_data']}")
    logger.info(f"  ✓ Validation split: {results['val_data']}")
    logger.info(f"  ✓ Test split: {results['test_data']}")
    logger.info(f"  ✓ Training stats: {results['training_stats']}")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
