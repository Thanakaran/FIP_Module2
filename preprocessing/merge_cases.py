"""
Module 2: Merge All Cases into Processed CSV Files
Merges single/case1,2 and complex/case1,2 into 4 CSV files with proper timestamp and container ID mapping
"""

import pandas as pd
import numpy as np
import yaml
import os
import logging
from pathlib import Path
from typing import Dict, List, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CaseMerger:
    """Merge metrics from multiple CSV files for each case"""

    def __init__(self, config_path: str):
        """
        Initialize merger with configuration

        Args:
            config_path: Path to data_config.yaml
        """
        self.config_path = config_path
        self.config = self._load_config()

        # Resolve config paths relative to the module2 directory (where config file is)
        # This ensures paths work correctly regardless of current working directory
        config_dir = Path(self.config_path).parent  # module2/config
        module_dir = config_dir.parent  # module2

        self.raw_data_path = (module_dir / self.config['raw_data_base_path']).resolve()
        self.processed_data_path = (module_dir / self.config['processed_data_path']).resolve()
        self.core_metrics = self.config['core_metrics']
        self.cases = self.config['cases']

        # Create output directory if not exists
        Path(self.processed_data_path).mkdir(parents=True, exist_ok=True)

        logger.info(f"Initialized CaseMerger")
        logger.info(f"Raw data path: {self.raw_data_path}")
        logger.info(f"Processed data path: {self.processed_data_path}")
        logger.info(f"Core metrics: {len(self.core_metrics)} metrics")

    def _load_config(self) -> dict:
        """Load YAML configuration"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            logger.info(f"Loaded config from {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise

    def _get_metric_filename(self, metric_name: str) -> str:
        """Convert metric name to filename"""
        return f"kpi_{metric_name}.csv"

    def _load_metric_csv(self, scenario: str, case: str, metric: str) -> pd.DataFrame:
        """
        Load a single metric CSV file

        Args:
            scenario: "single" or "complex"
            case: "case1" or "case2"
            metric: metric name

        Returns:
            DataFrame with columns: timestamp, cmdb_id, kpi_name, value
        """
        csv_filename = self._get_metric_filename(metric)
        csv_path = Path(self.raw_data_path) / scenario / case / "container" / csv_filename

        if not csv_path.exists():
            logger.warning(f"File not found: {csv_path}")
            return None

        try:
            df = pd.read_csv(csv_path)
            logger.debug(f"Loaded {csv_path}: {len(df)} rows")
            return df
        except Exception as e:
            logger.error(f"Error loading {csv_path}: {e}")
            return None

    def _merge_metrics_for_case(self, scenario: str, case: str) -> pd.DataFrame:
        """
        Merge all 7 core metrics for a single case

        Args:
            scenario: "single" or "complex"
            case: "case1" or "case2"

        Returns:
            DataFrame with columns: timestamp, cmdb_id, metric1, metric2, ..., metric7
        """
        logger.info(f"Processing {scenario}/{case}...")

        merged_df = None

        for metric in self.core_metrics:
            # Load metric CSV
            df = self._load_metric_csv(scenario, case, metric)

            if df is None:
                logger.error(f"Failed to load {metric} for {scenario}/{case}")
                continue

            # Extract only timestamp, cmdb_id, and value
            df_subset = df[['timestamp', 'cmdb_id', 'value']].copy()
            df_subset.rename(columns={'value': metric}, inplace=True)

            if merged_df is None:
                merged_df = df_subset
            else:
                # Merge on timestamp and cmdb_id
                merged_df = merged_df.merge(
                    df_subset,
                    on=['timestamp', 'cmdb_id'],
                    how='outer'  # Keep all rows
                )

        if merged_df is None:
            logger.error(f"Failed to merge any metrics for {scenario}/{case}")
            return None

        logger.info(f"Merged {scenario}/{case}: {len(merged_df)} rows, {len(merged_df.columns)} columns")

        return merged_df

    def _assign_container_ids(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Assign new unique container IDs for each unique cmdb_id

        Args:
            df: DataFrame with cmdb_id column

        Returns:
            Tuple of (DataFrame with new_container_id, mapping dict)
        """
        # Get unique cmdb_ids
        unique_cmdb_ids = df['cmdb_id'].unique()

        # Create mapping: cmdb_id -> new_container_id
        cmdb_to_container = {
            cmdb_id: f"container_{idx}"
            for idx, cmdb_id in enumerate(sorted(unique_cmdb_ids), 1)
        }

        # Add new_container_id column
        df['new_container_id'] = df['cmdb_id'].map(cmdb_to_container)

        logger.info(f"Assigned {len(unique_cmdb_ids)} unique container IDs")
        logger.debug(f"Sample mapping: {dict(list(cmdb_to_container.items())[:3])}")

        return df, cmdb_to_container

    def _validate_data(self, df: pd.DataFrame, scenario: str, case: str) -> bool:
        """
        Validate merged data

        Args:
            df: DataFrame to validate
            scenario: scenario name
            case: case name

        Returns:
            True if valid, False otherwise
        """
        logger.info(f"Validating {scenario}/{case}...")

        # Check required columns
        required_cols = ['timestamp', 'cmdb_id', 'new_container_id'] + self.core_metrics
        missing_cols = [col for col in required_cols if col not in df.columns]

        if missing_cols:
            logger.error(f"Missing columns: {missing_cols}")
            return False

        # Check for null values in key columns
        null_count_ts = df['timestamp'].isnull().sum()
        null_count_cmdb = df['cmdb_id'].isnull().sum()

        if null_count_ts > 0:
            logger.warning(f"Found {null_count_ts} null timestamps")
        if null_count_cmdb > 0:
            logger.warning(f"Found {null_count_cmdb} null cmdb_ids")

        # Check data shape
        logger.info(f"  - Shape: {df.shape}")
        logger.info(f"  - Columns: {len(df.columns)}")
        logger.info(f"  - Unique containers: {df['new_container_id'].nunique()}")
        logger.info(f"  - Timestamp range: {df['timestamp'].min()} to {df['timestamp'].max()}")

        return True

    def _prepare_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare final output dataframe with correct column order

        Args:
            df: Merged dataframe

        Returns:
            DataFrame with columns in correct order: timestamp, cmdb_id, new_container_id, metrics
        """
        # Column order: timestamp, cmdb_id, new_container_id, then all metrics
        column_order = ['timestamp', 'cmdb_id', 'new_container_id'] + self.core_metrics

        # Ensure all columns exist
        for col in column_order:
            if col not in df.columns:
                logger.warning(f"Column {col} not in dataframe, adding as NaN")
                df[col] = np.nan

        # Reorder and drop extra columns
        df = df[column_order]

        # Sort by timestamp and cmdb_id
        df = df.sort_values(['timestamp', 'cmdb_id']).reset_index(drop=True)

        return df

    def _save_case_data(self, df: pd.DataFrame, scenario: str, case: str) -> str:
        """
        Save merged case data to CSV

        Args:
            df: DataFrame to save
            scenario: scenario name
            case: case name

        Returns:
            Path to saved file
        """
        output_filename = f"{scenario}_{case}_merged.csv"
        output_path = Path(self.processed_data_path) / output_filename

        df.to_csv(output_path, index=False)

        logger.info(f"Saved {output_filename}")
        logger.info(f"  - Rows: {len(df)}")
        logger.info(f"  - Columns: {len(df.columns)}")
        logger.info(f"  - File size: {output_path.stat().st_size / 1024:.2f} KB")

        return str(output_path)

    def process_all_cases(self) -> Dict[str, str]:
        """
        Process all cases and save to CSV files

        Returns:
            Dictionary mapping case name to output file path
        """
        results = {}

        for case_config in self.cases:
            scenario = case_config['scenario']
            case = case_config['case']
            case_name = f"{scenario}_{case}"

            logger.info(f"\n{'='*60}")
            logger.info(f"Processing Case: {case_name}")
            logger.info(f"{'='*60}")

            # Merge metrics
            merged_df = self._merge_metrics_for_case(scenario, case)

            if merged_df is None:
                logger.error(f"Failed to merge metrics for {case_name}")
                continue

            # Assign container IDs
            merged_df, cmdb_mapping = self._assign_container_ids(merged_df)

            # Validate
            if not self._validate_data(merged_df, scenario, case):
                logger.warning(f"Validation failed for {case_name}, but continuing...")

            # Prepare output
            output_df = self._prepare_output(merged_df)

            # Save
            output_path = self._save_case_data(output_df, scenario, case)
            results[case_name] = output_path

        logger.info(f"\n{'='*60}")
        logger.info("Processing Complete")
        logger.info(f"{'='*60}")
        logger.info(f"Generated {len(results)} CSV files:")
        for case_name, path in results.items():
            logger.info(f"  - {case_name}: {path}")

        return results


def main():
    """Main execution function"""
    # Get script directory
    script_dir = Path(__file__).parent.parent
    config_path = script_dir / "config" / "data_config.yaml"

    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # Create merger and process
    merger = CaseMerger(str(config_path))
    results = merger.process_all_cases()

    logger.info("\nAll cases merged successfully!")
    return results


if __name__ == "__main__":
    results = main()
