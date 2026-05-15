#!/usr/bin/env python3
"""
Module 2: Preprocessing Pipeline Runner
Orchestrates the complete data preprocessing workflow in order:
1. merge_cases.py - Merge raw data by case
2. normalize_and_merge.py - Split and normalize with training-only stats
3. add_per_container_normalization.py - Add per-container normalized columns

Usage:
    python run.py                    # Run all steps
    python run.py --step 1          # Run only step 1
    python run.py --step 2          # Run only step 2
    python run.py --step 3          # Run only step 3
    python run.py --help            # Show this help
"""

import sys
import logging
from pathlib import Path
from typing import Dict

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_header(step: int, title: str) -> None:
    """Print a formatted step header"""
    print("\n" + "="*80)
    print(f"STEP {step}: {title}")
    print("="*80 + "\n")


def run_step_1() -> bool:
    """Step 1: Merge cases"""
    print_header(1, "MERGE CASES")

    try:
        from merge_cases import CaseMerger

        # Get config path
        script_dir = Path(__file__).parent
        module_dir = script_dir.parent
        config_path = module_dir / "config" / "data_config.yaml"

        if not config_path.exists():
            logger.error(f"Config file not found: {config_path}")
            return False

        # Run merger
        merger = CaseMerger(str(config_path))
        results = merger.process_all_cases()

        if not results:
            logger.error("Merge cases failed")
            return False

        logger.info("\n" + "="*80)
        logger.info("✓ STEP 1 COMPLETE: Cases merged successfully")
        logger.info("="*80)
        return True

    except Exception as e:
        logger.error(f"Step 1 failed: {e}")
        logger.exception("Full traceback:")
        return False


def run_step_2() -> bool:
    """Step 2: Split and normalize"""
    print_header(2, "SPLIT AND NORMALIZE WITH TRAINING-ONLY STATS")

    try:
        from normalize_and_merge import SplitAndNormalizer
        from pathlib import Path

        # Get paths
        script_dir = Path(__file__).parent
        module_dir = script_dir.parent
        processed_data_path = module_dir / "data" / "processed"
        output_path = module_dir / "data" / "merged"

        if not processed_data_path.exists():
            logger.error(f"Processed data not found: {processed_data_path}")
            logger.info("Please run step 1 first")
            return False

        # Run normalizer
        processor = SplitAndNormalizer(str(processed_data_path), str(output_path))
        results = processor.process()

        if not results:
            logger.error("Normalize and split failed")
            return False

        logger.info("\n" + "="*80)
        logger.info("✓ STEP 2 COMPLETE: Split and normalized")
        logger.info("  - Train/val/test splits created")
        logger.info("  - Normalization stats calculated on training split only")
        logger.info("="*80)
        return True

    except Exception as e:
        logger.error(f"Step 2 failed: {e}")
        logger.exception("Full traceback:")
        return False


def run_step_3() -> bool:
    """Step 3: Add per-container normalization"""
    print_header(3, "ADD PER-CONTAINER NORMALIZATION")

    try:
        from add_per_container_normalization import PerContainerNormalizerForSplits
        from pathlib import Path

        # Get paths
        script_dir = Path(__file__).parent
        module_dir = script_dir.parent
        data_dir = module_dir / "data" / "merged"

        # Check if split files exist
        train_file = data_dir / "train_data_normalized.csv"
        if not train_file.exists():
            logger.error(f"Training split not found: {train_file}")
            logger.info("Please run step 2 first")
            return False

        # Run normalizer
        normalizer = PerContainerNormalizerForSplits(str(data_dir), str(data_dir))
        results = normalizer.process()

        if not results:
            logger.error("Per-container normalization failed")
            return False

        logger.info("\n" + "="*80)
        logger.info("✓ STEP 3 COMPLETE: Per-container normalization added")
        logger.info("  - Per-container stats calculated on training split only")
        logger.info("  - Applied to all splits (no leakage)")
        logger.info("="*80)
        return True

    except Exception as e:
        logger.error(f"Step 3 failed: {e}")
        logger.exception("Full traceback:")
        return False


def run_all_steps() -> bool:
    """Run all preprocessing steps"""
    logger.info("\n" + "="*80)
    logger.info("MODULE 2: PREPROCESSING PIPELINE")
    logger.info("="*80)
    logger.info("Running all preprocessing steps in order...\n")

    steps = [
        (1, "Merge cases", run_step_1),
        (2, "Split and normalize", run_step_2),
        (3, "Add per-container normalization", run_step_3),
    ]

    for step_num, step_name, step_func in steps:
        logger.info(f"\nRunning: {step_name}...")
        if not step_func():
            logger.error(f"\n❌ Pipeline failed at step {step_num}")
            return False

    logger.info("\n" + "="*80)
    logger.info("✅ PREPROCESSING PIPELINE COMPLETE!")
    logger.info("="*80)
    logger.info("\nAll files ready for Phase 1: Sequence Generation")
    logger.info("Location: /data/merged/")
    logger.info("  - train_data_normalized.csv")
    logger.info("  - val_data_normalized.csv")
    logger.info("  - test_data_normalized.csv")
    logger.info("  - per_container_stats_train.json")
    logger.info("="*80 + "\n")

    return True


def show_help():
    """Show usage help"""
    print(__doc__)


def main():
    """Main entry point"""
    if len(sys.argv) > 1:
        arg = sys.argv[1]

        if arg in ["--help", "-h", "help"]:
            show_help()
            return True

        elif arg == "--step":
            if len(sys.argv) < 3:
                logger.error("--step requires a step number (1, 2, or 3)")
                show_help()
                return False

            step = sys.argv[2]
            steps_map = {
                "1": run_step_1,
                "2": run_step_2,
                "3": run_step_3,
            }

            if step not in steps_map:
                logger.error(f"Invalid step: {step}. Must be 1, 2, or 3")
                return False

            logger.info(f"Running step {step} only...")
            return steps_map[step]()

        else:
            logger.error(f"Unknown argument: {arg}")
            show_help()
            return False

    else:
        # Run all steps
        return run_all_steps()


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
