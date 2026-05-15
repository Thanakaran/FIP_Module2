"""
Optimized Feature Engineering Pipeline for Container Resource Prediction
=========================================================================

This script implements efficient time-series feature engineering with:
- Optimized Pandas operations for large datasets
- Groupby-transform for memory efficiency
- Proper NaN handling and validation
- Progress tracking

Run: python feature_engineering_optimized.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
import time

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_dataset(input_file, output_file, data_dir='module2/data/merged'):
    """
    Process a single dataset file with feature engineering.

    Args:
        input_file: Input CSV filename
        output_file: Output CSV filename
        data_dir: Directory containing data files
    """
    start_time = time.time()
    input_path = Path(data_dir) / input_file
    output_path = Path(data_dir) / output_file

    logger.info(f"\n{'='*70}")
    logger.info(f"Processing: {input_file}")
    logger.info(f"{'='*70}")

    # Load data
    logger.info("Step 1: Loading data...")
    df = pd.read_csv(input_path)
    logger.info(f"  Loaded {len(df):,} rows × {len(df.columns)} columns")

    # Core metrics for feature engineering
    metrics = [
        'container_cpu_usage_seconds_total',
        'container_memory_usage_bytes',
        'container_memory_working_set_bytes',
        'container_memory_rss'
    ]

    # Sort by container and timestamp (important for lag features)
    logger.info("Step 2: Sorting by container and timestamp...")
    df = df.sort_values(['new_container_id', 'timestamp']).reset_index(drop=True)

    # Create lag features (DIFF_1, DIFF_2, DIFF_3)
    logger.info("Step 3: Creating lag features...")
    for lag in [1, 2, 3]:
        for metric in metrics:
            col_name = f"{metric}_DIFF_{lag}"
            df[col_name] = df.groupby('new_container_id')[metric].diff(periods=lag)
            logger.info(f"  Created {col_name}")

    # Create rolling statistics
    logger.info("Step 4: Creating rolling statistics (3-step window)...")
    for metric in metrics:
        # Rolling mean
        mean_col = f"{metric}_ROLLING_MEAN_3"
        df[mean_col] = df.groupby('new_container_id')[metric].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )

        # Rolling std
        std_col = f"{metric}_ROLLING_STD_3"
        df[std_col] = df.groupby('new_container_id')[metric].transform(
            lambda x: x.rolling(window=3, min_periods=1).std()
        )

        logger.info(f"  Created {mean_col} and {std_col}")

    # Validate
    logger.info("Step 5: Validating...")

    # Check chronological order
    valid = True
    for container_id in df['new_container_id'].unique():
        container_df = df[df['new_container_id'] == container_id].sort_values('timestamp')
        timestamps = container_df['timestamp'].values
        if not np.all(timestamps[:-1] <= timestamps[1:]):
            valid = False
            logger.warning(f"  Warning: Container {container_id} not in chronological order")

    if valid:
        logger.info("  ✓ All containers in chronological order")

    # Check NaN in original metrics
    original_nan = df[metrics].isna().sum().sum()
    logger.info(f"  Original metrics NaN count: {original_nan}")

    # Check NaN in engineered features
    engineered_cols = [col for col in df.columns if 'DIFF_' in col or 'ROLLING_' in col]
    engineered_nan = df[engineered_cols].isna().sum()
    nan_by_feature = engineered_nan[engineered_nan > 0]

    if len(nan_by_feature) > 0:
        logger.info("  NaN in engineered features (expected at container boundaries):")
        for col, count in nan_by_feature.items():
            pct = (count / len(df)) * 100
            logger.info(f"    {col}: {count} ({pct:.2f}%)")
    else:
        logger.info("  ✓ No NaN in engineered features")

    # Summary
    logger.info("\nFeature Summary:")
    logger.info(f"  Total rows: {len(df):,}")
    logger.info(f"  Original columns: 18")
    logger.info(f"  New columns: {len(df.columns) - 18}")
    logger.info(f"  Total columns: {len(df.columns)}")
    logger.info(f"    - Lag features: {len([c for c in df.columns if 'DIFF_' in c])}")
    logger.info(f"    - Rolling features: {len([c for c in df.columns if 'ROLLING_' in c])}")

    # Save
    logger.info(f"\nStep 6: Saving to {output_file}...")
    df.to_csv(output_path, index=False)
    logger.info(f"  ✓ Saved to {output_path}")

    elapsed = time.time() - start_time
    logger.info(f"  Processing time: {elapsed:.1f} seconds")

    return True


def main():
    """Process all three dataset files."""
    logger.info(f"\n{'#'*70}")
    logger.info("FEATURE ENGINEERING PIPELINE - ALL DATASETS")
    logger.info(f"{'#'*70}")

    file_pairs = [
        ('train_data_normalized.csv', 'train_data_with_features.csv'),
        ('val_data_normalized.csv', 'val_data_with_features.csv'),
        ('test_data_normalized.csv', 'test_data_with_features.csv'),
    ]

    results = {}
    for input_file, output_file in file_pairs:
        try:
            success = process_dataset(input_file, output_file)
            results[input_file] = success
        except Exception as e:
            logger.error(f"Error processing {input_file}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            results[input_file] = False

    # Final report
    logger.info(f"\n{'#'*70}")
    logger.info("FINAL REPORT")
    logger.info(f"{'#'*70}")

    for input_file, success in results.items():
        status = "✓ SUCCESS" if success else "✗ FAILED"
        logger.info(f"{status}: {input_file}")

    successful = sum(1 for s in results.values() if s)
    logger.info(f"\nTotal: {successful}/{len(results)} files processed successfully")

    return all(results.values())


if __name__ == '__main__':
    import sys
    success = main()
    sys.exit(0 if success else 1)
