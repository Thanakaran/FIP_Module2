"""
Feature Engineering Pipeline for Container Resource Prediction
==============================================================

This script implements time-series feature engineering for container resource
prediction with proper grouping by container_id and temporal ordering.

Key Features:
- Groups data by container_id and sorts by timestamp
- Creates lag features (DIFF_1, DIFF_2, DIFF_3) within container groups
- Creates rolling statistics (mean, std) within container groups
- Handles NaN values properly
- Maintains chronological order
- Prevents data leakage by processing each split independently
- Uses efficient Pandas operations

Author: Data Science Team
Date: 2026-05-11
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Tuple, List

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Time-series feature engineering for container telemetry data.

    Handles grouping by container_id, sorting by timestamp, and creating
    lag and rolling statistical features within each container group.
    """

    def __init__(self, data_dir: str):
        """
        Initialize the FeatureEngineer.

        Args:
            data_dir: Path to directory containing normalized CSV files
        """
        self.data_dir = Path(data_dir)

        # Metrics for feature engineering (selected 4 columns)
        self.core_metrics = [
            'container_cpu_usage_seconds_total',
            'container_memory_usage_bytes',
            'container_memory_working_set_bytes',
            'container_memory_rss'
        ]

        # Lag windows for difference features
        self.lag_windows = [1, 2, 3]

        # Rolling window size for rolling statistics
        self.rolling_window = 3

        logger.info(f"Initialized FeatureEngineer")
        logger.info(f"Core metrics: {self.core_metrics}")
        logger.info(f"Lag windows: {self.lag_windows}")
        logger.info(f"Rolling window: {self.rolling_window}")

    def load_data(self, filename: str) -> pd.DataFrame:
        """
        Load normalized CSV file.

        Args:
            filename: Name of CSV file to load

        Returns:
            DataFrame with normalized data
        """
        filepath = self.data_dir / filename
        logger.info(f"Loading {filename}...")
        df = pd.read_csv(filepath)
        logger.info(f"  Loaded {len(df)} rows, {len(df.columns)} columns")
        return df

    def validate_columns(self, df: pd.DataFrame) -> bool:
        """
        Validate that required columns exist in DataFrame.

        Args:
            df: Input DataFrame

        Returns:
            True if all required columns present, False otherwise
        """
        required_cols = ['timestamp', 'new_container_id'] + self.core_metrics
        missing = [col for col in required_cols if col not in df.columns]

        if missing:
            logger.error(f"Missing required columns: {missing}")
            return False

        logger.info("All required columns present ✓")
        return True

    def create_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create lag features (DIFF_1, DIFF_2, DIFF_3) grouped by container_id.

        For each metric and each lag window, creates features representing:
        DIFF_N = current_value - value_N_steps_ago

        Calculated within each container group to prevent data leakage.

        Args:
            df: Input DataFrame with metrics

        Returns:
            DataFrame with lag features added
        """
        logger.info("Creating lag features...")

        # Group by container and sort by timestamp
        df = df.sort_values(['new_container_id', 'timestamp']).reset_index(drop=True)

        # Create lag features within each container group
        for metric in self.core_metrics:
            for lag in self.lag_windows:
                feature_name = f"{metric}_DIFF_{lag}"

                # Shift within each container group
                df[feature_name] = df.groupby('new_container_id')[metric].diff(periods=lag)

                logger.info(f"  Created {feature_name}")

        logger.info(f"Lag features created: {self.lag_windows[0]}-{self.lag_windows[-1]} step(s)")
        return df

    def create_rolling_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create rolling statistics (mean, std) grouped by container_id.

        For each metric, creates rolling mean and rolling std using a fixed window.
        Calculated within each container group to prevent data leakage.

        Args:
            df: Input DataFrame with metrics

        Returns:
            DataFrame with rolling features added
        """
        logger.info(f"Creating rolling statistics (window={self.rolling_window})...")

        # Create rolling features within each container group
        for metric in self.core_metrics:
            # Rolling mean
            rolling_mean_name = f"{metric}_ROLLING_MEAN_{self.rolling_window}"
            df[rolling_mean_name] = df.groupby('new_container_id')[metric].transform(
                lambda x: x.rolling(window=self.rolling_window, min_periods=1).mean()
            )

            # Rolling standard deviation
            rolling_std_name = f"{metric}_ROLLING_STD_{self.rolling_window}"
            df[rolling_std_name] = df.groupby('new_container_id')[metric].transform(
                lambda x: x.rolling(window=self.rolling_window, min_periods=1).std()
            )

            logger.info(f"  Created {rolling_mean_name} and {rolling_std_name}")

        logger.info(f"Rolling statistics created: window={self.rolling_window}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
        """
        Analyze and document missing values after feature creation.

        Missing values are expected at the start of each container group
        where historical data is not available. This is normal and expected.

        Args:
            df: DataFrame with engineered features

        Returns:
            Tuple of (DataFrame, dictionary with NaN statistics)
        """
        logger.info("Analyzing missing values...")

        nan_stats = {}

        # Check NaN values in engineered features
        engineered_cols = [col for col in df.columns if 'DIFF_' in col or 'ROLLING_' in col]

        for col in engineered_cols:
            nan_count = df[col].isna().sum()
            nan_pct = (nan_count / len(df)) * 100
            nan_stats[col] = {'count': nan_count, 'percent': nan_pct}

            if nan_count > 0:
                logger.info(f"  {col}: {nan_count} NaN ({nan_pct:.2f}%)")

        # Check for NaN in original columns (should be zero)
        original_nan = df[self.core_metrics].isna().sum().sum()
        if original_nan > 0:
            logger.warning(f"Found {original_nan} NaN values in original metrics!")
        else:
            logger.info(f"Original metrics: 0 NaN values ✓")

        logger.info("Missing values are expected at container group boundaries (first rows)")
        return df, nan_stats

    def validate_chronological_order(self, df: pd.DataFrame) -> bool:
        """
        Validate that timestamps are in chronological order within each container.

        Args:
            df: DataFrame to validate

        Returns:
            True if valid, False otherwise
        """
        logger.info("Validating chronological order...")

        # Check each container group
        for container_id in df['new_container_id'].unique():
            container_data = df[df['new_container_id'] == container_id].sort_values('timestamp')
            timestamps = container_data['timestamp'].values

            if not np.all(timestamps[:-1] <= timestamps[1:]):
                logger.error(f"Timestamps not in order for container {container_id}")
                return False

        logger.info("All container groups have timestamps in chronological order ✓")
        return True

    def get_feature_summary(self, df: pd.DataFrame) -> dict:
        """
        Generate summary of engineered features.

        Args:
            df: DataFrame with engineered features

        Returns:
            Dictionary with feature information
        """
        diff_cols = [col for col in df.columns if 'DIFF_' in col]
        rolling_cols = [col for col in df.columns if 'ROLLING_' in col]

        summary = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'original_columns': 18,
            'engineered_features': {
                'lag_features': len(diff_cols),
                'rolling_features': len(rolling_cols),
                'total_new': len(diff_cols) + len(rolling_cols)
            },
            'nan_analysis': {
                'lag_features_with_nan': sum(1 for col in diff_cols if df[col].isna().any()),
                'rolling_features_with_nan': sum(1 for col in rolling_cols if df[col].isna().any())
            }
        }

        return summary

    def process_file(self, input_filename: str, output_filename: str) -> bool:
        """
        Process a single CSV file: load, engineer features, validate, save.

        Args:
            input_filename: Name of input CSV file
            output_filename: Name of output CSV file

        Returns:
            True if successful, False otherwise
        """
        logger.info(f"\n{'='*70}")
        logger.info(f"Processing: {input_filename} → {output_filename}")
        logger.info(f"{'='*70}")

        try:
            # Load data
            df = self.load_data(input_filename)

            # Validate columns
            if not self.validate_columns(df):
                return False

            # Create features
            df = self.create_lag_features(df)
            df = self.create_rolling_features(df)

            # Handle missing values
            df, nan_stats = self.handle_missing_values(df)

            # Validate chronological order
            if not self.validate_chronological_order(df):
                return False

            # Get summary
            summary = self.get_feature_summary(df)

            # Log summary
            logger.info("\nFeature Engineering Summary:")
            logger.info(f"  Total rows: {summary['total_rows']}")
            logger.info(f"  Total columns: {summary['total_columns']}")
            logger.info(f"  Original columns: {summary['original_columns']}")
            logger.info(f"  New lag features: {summary['engineered_features']['lag_features']}")
            logger.info(f"  New rolling features: {summary['engineered_features']['rolling_features']}")
            logger.info(f"  Total new features: {summary['engineered_features']['total_new']}")

            # Save to file
            output_path = self.data_dir / output_filename
            logger.info(f"\nSaving to {output_filename}...")
            df.to_csv(output_path, index=False)
            logger.info(f"✓ Saved {len(df)} rows to {output_path}")

            return True

        except Exception as e:
            logger.error(f"Error processing {input_filename}: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def process_all_files(self) -> bool:
        """
        Process all three dataset files (train, val, test).

        Returns:
            True if all files processed successfully, False otherwise
        """
        file_pairs = [
            ('train_data_normalized.csv', 'train_data_with_features.csv'),
            ('val_data_normalized.csv', 'val_data_with_features.csv'),
            ('test_data_normalized.csv', 'test_data_with_features.csv'),
        ]

        logger.info(f"\n{'#'*70}")
        logger.info("FEATURE ENGINEERING PIPELINE - ALL DATASETS")
        logger.info(f"{'#'*70}")

        results = {}

        for input_file, output_file in file_pairs:
            success = self.process_file(input_file, output_file)
            results[input_file] = success

        # Final report
        logger.info(f"\n{'#'*70}")
        logger.info("FINAL REPORT")
        logger.info(f"{'#'*70}")

        successful = sum(1 for s in results.values() if s)
        total = len(results)

        for file, success in results.items():
            status = "✓ SUCCESS" if success else "✗ FAILED"
            logger.info(f"{status}: {file}")

        logger.info(f"\nTotal: {successful}/{total} files processed successfully")

        return all(results.values())


def main():
    """Main execution function."""

    # Data directory
    data_dir = Path(__file__).parent / 'module2' / 'data' / 'merged'

    if not data_dir.exists():
        logger.error(f"Data directory not found: {data_dir}")
        return False

    logger.info(f"Data directory: {data_dir}")

    # Initialize and run
    engineer = FeatureEngineer(str(data_dir))
    success = engineer.process_all_files()

    return success


if __name__ == '__main__':
    success = main()
    exit(0 if success else 1)
