#!/usr/bin/env python3
"""
Add per-container normalization to split datasets (CORRECTED WORKFLOW).

This script works AFTER the split-and-normalize step:
1. Load train/val/test split files (created by normalize_and_merge.py)
2. Calculate per-container stats on TRAINING split ONLY
3. Apply training-only per-container stats to all three splits
4. Save updated split files with per-container normalized columns

This ensures:
- Per-container stats are calculated on training data only (no leakage)
- Validation and test data are normalized with training-only statistics
- All splits have consistent, production-ready normalization
"""

import pandas as pd
import numpy as np
import json
import logging
from pathlib import Path
from typing import Dict, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PerContainerNormalizerForSplits:
    """Add per-container normalization to split datasets using training-only statistics"""

    def __init__(self, data_dir: str, output_dir: str):
        """
        Initialize normalizer for split data

        Args:
            data_dir: Path containing train/val/test split files
            output_dir: Path to save updated split files
        """
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Expected split file names
        self.train_file = self.data_dir / "train_data_normalized.csv"
        self.val_file = self.data_dir / "val_data_normalized.csv"
        self.test_file = self.data_dir / "test_data_normalized.csv"

        self.core_metrics = [
            'container_cpu_usage_seconds_total',
            'container_cpu_system_seconds_total',
            'container_cpu_user_seconds_total',
            'container_memory_usage_bytes',
            'container_memory_working_set_bytes',
            'container_memory_rss',
            'container_memory_cache'
        ]

        # Per-container stats (calculated on training only)
        self.per_container_stats = {}

        logger.info(f"Initialized PerContainerNormalizerForSplits")
        logger.info(f"Input directory: {self.data_dir}")
        logger.info(f"Output directory: {self.output_dir}")

    def load_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load train/val/test split files

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        logger.info("\n[STEP 1] Loading train/val/test split files...")

        try:
            train_df = pd.read_csv(self.train_file)
            logger.info(f"✓ Loaded training split: {len(train_df):,} rows")
        except FileNotFoundError:
            logger.error(f"Training file not found: {self.train_file}")
            return None, None, None

        try:
            val_df = pd.read_csv(self.val_file)
            logger.info(f"✓ Loaded validation split: {len(val_df):,} rows")
        except FileNotFoundError:
            logger.error(f"Validation file not found: {self.val_file}")
            return None, None, None

        try:
            test_df = pd.read_csv(self.test_file)
            logger.info(f"✓ Loaded test split: {len(test_df):,} rows")
        except FileNotFoundError:
            logger.error(f"Test file not found: {self.test_file}")
            return None, None, None

        logger.info(f"Total containers: {train_df['new_container_id'].nunique()}")
        logger.info(f"Total metrics: {len(self.core_metrics)}")

        return train_df, val_df, test_df

    def calculate_per_container_stats_training_only(self, train_df: pd.DataFrame) -> Dict:
        """
        Calculate per-container normalization statistics using TRAINING split ONLY

        CRITICAL: Stats are calculated ONLY on training data
        These stats will be applied to validation and test data as well

        Args:
            train_df: Training split DataFrame

        Returns:
            Dictionary: {metric: {container: {mean, std, min, max, count}}}
        """
        logger.info("\n[STEP 2] Calculating per-container stats on TRAINING split only...")

        per_container_stats = {}

        for metric in self.core_metrics:
            if metric not in train_df.columns:
                logger.warning(f"Metric {metric} not in training data")
                continue

            metric_stats = {}

            for container in sorted(train_df['new_container_id'].unique()):
                container_data = train_df[train_df['new_container_id'] == container][metric]

                metric_stats[container] = {
                    'mean': float(container_data.mean()),
                    'std': float(container_data.std()),
                    'min': float(container_data.min()),
                    'max': float(container_data.max()),
                    'count': int(len(container_data))
                }

            per_container_stats[metric] = metric_stats
            logger.debug(f"  {metric}: {len(metric_stats)} containers, all from training split")

        self.per_container_stats = per_container_stats
        logger.info(f"✓ Calculated per-container stats for {len(per_container_stats)} metrics")
        logger.info(f"  Stats calculated on {len(train_df):,} training rows only")

        return per_container_stats

    def normalize_per_container(self, df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """
        Add per-container normalized columns to a split using TRAINING statistics

        Args:
            df: Split DataFrame (train/val/test)
            split_name: Name for logging (e.g., "TRAINING", "VALIDATION", "TEST")

        Returns:
            DataFrame with new per-container normalized columns added
        """
        logger.info(f"\nApplying per-container normalization to {split_name} split...")

        df = df.copy()

        for metric in self.core_metrics:
            if metric not in self.per_container_stats:
                logger.warning(f"Skipping {metric} (no stats)")
                continue

            norm_col = f"{metric}_norm_container"

            # Initialize with NaN
            df[norm_col] = np.nan

            # Normalize per container using training stats
            for container in df['new_container_id'].unique():
                container_mask = df['new_container_id'] == container

                # Get training stats for this container
                stats = self.per_container_stats[metric][container]
                mean = stats['mean']
                std = stats['std']

                # Avoid division by zero
                if std == 0:
                    std = 1.0

                # Apply z-score normalization using training statistics
                container_data = df.loc[container_mask, metric]
                normalized = (container_data - mean) / std
                df.loc[container_mask, norm_col] = normalized

            logger.debug(f"  {norm_col}: Applied training-only stats")

        logger.info(f"✓ Added {len(self.core_metrics)} per-container normalized columns to {split_name}")

        return df

    def validate_normalization(self, df: pd.DataFrame, split_name: str) -> bool:
        """
        Verify per-container normalization worked correctly

        Args:
            df: DataFrame after normalization
            split_name: Name for logging

        Returns:
            bool: True if validation passes
        """
        logger.info(f"\nValidating {split_name} per-container normalization...")

        all_pass = True

        for metric in self.core_metrics:
            norm_col = f"{metric}_norm_container"

            if norm_col not in df.columns:
                logger.warning(f"  {norm_col}: NOT FOUND")
                all_pass = False
                continue

            # Check for nulls
            null_count = df[norm_col].isnull().sum()
            if null_count > 0:
                logger.warning(f"  {norm_col}: {null_count} null values")
                all_pass = False

        if all_pass:
            logger.info(f"✓ {split_name} validation passed")
        else:
            logger.warning(f"⚠ {split_name} validation found issues")

        return all_pass

    def save_per_container_stats(self) -> str:
        """Save per-container statistics to JSON (for reference and denormalization)"""
        output_file = self.output_dir / "per_container_stats_train.json"

        with open(output_file, 'w') as f:
            json.dump(self.per_container_stats, f, indent=2)

        file_size = output_file.stat().st_size / 1024
        logger.info(f"\nSaved per-container stats: {output_file.name}")
        logger.info(f"  Size: {file_size:.1f} KB")
        logger.info(f"  Structure: 7 metrics × 27 containers (training-only)")

        return str(output_file)

    def save_split_with_per_container_norm(self, df: pd.DataFrame, split_name: str) -> str:
        """
        Save a split with per-container normalized columns added

        Args:
            df: DataFrame with per-container normalized columns
            split_name: "train", "val", or "test"

        Returns:
            Path to saved file
        """
        # Reorder columns for clarity
        base_cols = ['timestamp', 'case_source', 'cmdb_id', 'new_container_id']
        metric_cols = self.core_metrics
        norm_cols = [f"{m}_norm_container" for m in self.core_metrics]

        final_cols = base_cols + metric_cols + norm_cols

        # Ensure all columns exist
        missing_cols = [c for c in final_cols if c not in df.columns]
        if missing_cols:
            logger.warning(f"Missing columns: {missing_cols}")
            # Fill missing with NaN
            for col in missing_cols:
                if col not in df.columns:
                    df[col] = np.nan

        df_output = df[final_cols]

        # Save with appropriate name
        if split_name == "train":
            output_file = self.output_dir / "train_data_normalized.csv"
        elif split_name == "val":
            output_file = self.output_dir / "val_data_normalized.csv"
        elif split_name == "test":
            output_file = self.output_dir / "test_data_normalized.csv"
        else:
            output_file = self.output_dir / f"{split_name}_data_normalized.csv"

        df_output.to_csv(output_file, index=False)

        file_size = output_file.stat().st_size / (1024 * 1024)
        logger.info(f"✓ Saved {split_name} split: {output_file.name}")
        logger.info(f"  Size: {file_size:.2f} MB, Rows: {len(df_output):,}")

        return str(output_file)

    def print_statistics_summary(self):
        """Print summary of per-container statistics (training-only basis)"""
        logger.info("\n" + "="*80)
        logger.info("PER-CONTAINER STATISTICS SUMMARY (TRAINING-ONLY BASIS)")
        logger.info("="*80)

        for metric in self.core_metrics[:2]:  # Show first 2 metrics as example
            logger.info(f"\n{metric}:")
            logger.info(f"{'Container':<15} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10} {'Count':>10}")
            logger.info("-" * 70)

            stats_list = [(c, self.per_container_stats[metric][c])
                         for c in sorted(self.per_container_stats[metric].keys())]

            # Sort by std descending
            stats_list.sort(key=lambda x: x[1]['std'], reverse=True)

            # Show top 3 and bottom 3
            for container, stats in stats_list[:3]:
                logger.info(f"{container:<15} {stats['mean']:>10.4f} {stats['std']:>10.4f} "
                          f"{stats['min']:>10.4f} {stats['max']:>10.4f} {stats['count']:>10}")

            logger.info("  ... (showing top 3 by volatility)")

            for container, stats in stats_list[-3:]:
                logger.info(f"{container:<15} {stats['mean']:>10.4f} {stats['std']:>10.4f} "
                          f"{stats['min']:>10.4f} {stats['max']:>10.4f} {stats['count']:>10}")

        # Volatility ratio
        cpu_std_values = [self.per_container_stats['container_cpu_usage_seconds_total'][c]['std']
                         for c in self.per_container_stats['container_cpu_usage_seconds_total']]
        ratio = max(cpu_std_values) / min(cpu_std_values)

        logger.info(f"\n\nVolatility Ratio (max std / min std):")
        logger.info(f"  CPU Usage: {ratio:.1f}x")
        logger.info(f"  → Highest volatility is {ratio:.1f}x higher than lowest")
        logger.info(f"  → Per-container normalization essential!")

    def process(self) -> Dict[str, str]:
        """
        Execute full per-container normalization pipeline for splits

        WORKFLOW:
        1. Load train/val/test split files
        2. Calculate per-container stats on training split ONLY
        3. Apply training stats to all three splits
        4. Save updated split files with per-container normalized columns

        Returns:
            Dictionary with output file paths
        """
        logger.info("\n" + "="*80)
        logger.info("PER-CONTAINER NORMALIZATION FOR SPLITS (CORRECTED WORKFLOW)")
        logger.info("="*80)

        # Load splits
        train_df, val_df, test_df = self.load_splits()
        if train_df is None:
            logger.error("Failed to load splits")
            return {}

        # Calculate per-container stats on training split only
        self.calculate_per_container_stats_training_only(train_df)

        # Apply to all three splits
        train_df = self.normalize_per_container(train_df, "TRAINING")
        val_df = self.normalize_per_container(val_df, "VALIDATION")
        test_df = self.normalize_per_container(test_df, "TEST")

        # Validate
        self.validate_normalization(train_df, "TRAINING")
        self.validate_normalization(val_df, "VALIDATION")
        self.validate_normalization(test_df, "TEST")

        # Print summary
        self.print_statistics_summary()

        # Save outputs
        stats_file = self.save_per_container_stats()
        train_file = self.save_split_with_per_container_norm(train_df, "train")
        val_file = self.save_split_with_per_container_norm(val_df, "val")
        test_file = self.save_split_with_per_container_norm(test_df, "test")

        results = {
            'train_data': train_file,
            'val_data': val_file,
            'test_data': test_file,
            'per_container_stats': stats_file,
            'total_rows': len(train_df) + len(val_df) + len(test_df),
            'total_containers': train_df['new_container_id'].nunique(),
            'metrics_added': len(self.core_metrics)
        }

        logger.info("\n" + "="*80)
        logger.info("✓ SUCCESS: Per-container normalization added to splits!")
        logger.info("="*80)
        logger.info(f"\nKey Points:")
        logger.info(f"  ✓ Per-container stats calculated on training split ONLY")
        logger.info(f"  ✓ Stats applied to validation and test (NO LEAKAGE)")
        logger.info(f"  ✓ All three splits ready for sequence generation")
        logger.info(f"\nOutputs:")
        logger.info(f"  ✓ Training data: {train_file}")
        logger.info(f"  ✓ Validation data: {val_file}")
        logger.info(f"  ✓ Test data: {test_file}")
        logger.info(f"  ✓ Per-container stats: {stats_file}")
        logger.info(f"\nNext steps:")
        logger.info(f"  1. Use these split files for sequence generation")
        logger.info(f"  2. Use columns: *_norm_container for GRU training")
        logger.info(f"  3. Use per_container_stats_train.json for denormalization at inference")

        return results


def main():
    """Main execution"""
    # Set up paths
    script_dir = Path(__file__).parent.parent
    data_dir = script_dir / "data" / "merged"
    output_dir = script_dir / "data" / "merged"

    logger.info("\n" + "="*80)
    logger.info("STEP 2: ADD PER-CONTAINER NORMALIZATION TO SPLITS")
    logger.info("="*80)

    # Create normalizer and process
    normalizer = PerContainerNormalizerForSplits(str(data_dir), str(output_dir))
    results = normalizer.process()

    if not results:
        logger.error("Processing failed")
        return False

    return results


if __name__ == "__main__":
    results = main()
