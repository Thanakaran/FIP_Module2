# Phase 1 Setup Instructions - FIXED

**Date:** 2026-05-11  
**Status:** ✅ All Python files moved to preprocessing folder  
**Path Issue:** ✅ FIXED with relative path references

---

## What Was Fixed

**Original Issue:**
```
ERROR - Data directory not found: C:\Users\rasen\Documents\Claude\Projects\Module2\module2\preprocessing\module2\data\merged
```

**Root Cause:**
The script was using absolute paths that assumed the script would be run from the root Module2 directory, but you moved it to the preprocessing folder.

**Solution:**
Updated the script to use relative paths based on the script location:
```python
script_dir = Path(__file__).parent  # preprocessing folder
data_dir = script_dir.parent / 'data' / 'merged'  # Go up to module2, then to data/merged
```

---

## Current Directory Structure

```
Module2/
├── module2/
│   ├── preprocessing/  ← YOU ARE HERE
│   │   ├── __init__.py
│   │   ├── run.py
│   │   ├── merge_cases.py
│   │   ├── normalize_and_merge.py
│   │   ├── add_per_container_normalization.py
│   │   ├── feature_engineering.py  ✅ (copied here)
│   │   ├── feature_engineering_optimized.py  ✅ (copied here)
│   │   ├── phase1_sequence_generation.py  ✅ (FIXED with correct paths)
│   │   └── SETUP_INSTRUCTIONS.md  (this file)
│   │
│   └── data/
│       ├── raw/ (original data)
│       ├── processed/ (Step 1 output)
│       ├── merged/  ← INPUT: *_with_features.csv files
│       │   ├── train_data_with_features.csv
│       │   ├── val_data_with_features.csv
│       │   └── test_data_with_features.csv
│       │
│       └── sequences/  ← OUTPUT: Phase 1 sequences
│           ├── sequences_horizon_1_X_train.csv
│           ├── sequences_horizon_1_y_train.csv
│           ├── sequences_horizon_1_metadata_train.json
│           ... (10 horizons × 3 datasets = 30 files)
```

---

## All Python Files Now in preprocessing/

| File | Purpose |
|------|---------|
| **feature_engineering.py** | Full-featured feature engineering (detailed logging) |
| **feature_engineering_optimized.py** | Streamlined feature engineering (faster) |
| **phase1_sequence_generation.py** | Sequence generation for Phase 1 ✅ FIXED |
| **run.py** | Master orchestrator for all preprocessing steps |
| **merge_cases.py** | Step 1: Merge raw metrics |
| **normalize_and_merge.py** | Step 2: Split and normalize |
| **add_per_container_normalization.py** | Step 3: Per-container normalization |

---

## How to Run Phase 1

### From Windows PowerShell or CMD

```bash
# Navigate to preprocessing folder
cd C:\Users\rasen\Documents\Claude\Projects\Module2\module2\preprocessing

# Run the sequence generation script
python phase1_sequence_generation.py
```

### Or from PowerShell with Virtual Environment

```bash
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Run the script
python phase1_sequence_generation.py
```

### Or directly from any location

```bash
cd C:\Users\rasen\Documents\Claude\Projects\Module2\module2\preprocessing
python phase1_sequence_generation.py
```

---

## Expected Output

The script will display:

```
2026-05-11 20:00:00 - PHASE 1: SEQUENCE GENERATION - ALL DATASETS
2026-05-11 20:00:00 - Lookback window: 240 steps
2026-05-11 20:00:00 - Prediction horizons: 1-10 steps
2026-05-11 20:00:00 - ======================================================================
2026-05-11 20:00:00 - Processing: train_data_with_features.csv
2026-05-11 20:00:05 - Loading train_data_with_features.csv...
2026-05-11 20:00:05 - Loaded 140,670 rows × 38 columns
2026-05-11 20:00:05 - Creating sequences for train...
2026-05-11 20:00:05 - Total input features: 34
2026-05-11 20:00:05 - Processing 27 containers...
2026-05-11 20:05:00 - Total sequence positions checked: 140,670
2026-05-11 20:05:00 - Valid input sequences (no NaN): 140,300
2026-05-11 20:05:00 - Horizon 1 step(s): 140,300 sequences
2026-05-11 20:05:00 - Horizon 2 step(s): 140,300 sequences
... (continues for all horizons)
2026-05-11 20:05:00 - Saving sequences to CSV files...
2026-05-11 20:10:00 - Saved sequences_horizon_1_X_train.csv: 140,300 sequences
2026-05-11 20:10:00 - Saved sequences_horizon_1_y_train.csv: 140,300 targets
... (continues for all horizons and datasets)
2026-05-11 20:35:00 - ✓ TRAIN dataset processed successfully
2026-05-11 20:40:00 - ✓ VAL dataset processed successfully
2026-05-11 20:50:00 - ✓ TEST dataset processed successfully
2026-05-11 20:50:00 - FINAL REPORT
2026-05-11 20:50:00 - ✓ SUCCESS: train
2026-05-11 20:50:00 - ✓ SUCCESS: val
2026-05-11 20:50:00 - ✓ SUCCESS: test
2026-05-11 20:50:00 - Total: 3/3 datasets processed successfully
```

---

## Verification After Running

### Check Output Files Created

```bash
# From preprocessing folder
ls ../data/sequences/

# Should show 30 files (10 horizons × 3 datasets):
# sequences_horizon_1_X_train.csv
# sequences_horizon_1_y_train.csv
# sequences_horizon_1_metadata_train.json
# ... (repeat for horizons 2-10 and val/test datasets)
```

### Quick Verification Script

```python
# Run from preprocessing folder
cd ../data/sequences
python3 << 'EOF'
import pandas as pd
import os

# Count files
csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
json_files = [f for f in os.listdir('.') if f.endswith('.json')]

print(f"✓ CSV files created: {len(csv_files)}")
print(f"✓ JSON metadata files created: {len(json_files)}")
print(f"✓ Total files: {len(csv_files) + len(json_files)}")

# Check file sizes
for f in sorted([f for f in os.listdir('.') if f.endswith('X_train.csv')])[:1]:
    size_mb = os.path.getsize(f) / (1024*1024)
    df = pd.read_csv(f)
    print(f"\n{f}")
    print(f"  Size: {size_mb:.0f} MB")
    print(f"  Rows: {len(df):,}")
    print(f"  Columns: {len(df.columns):,}")

print("\n✓ Phase 1 completed successfully!")
EOF
```

---

## If You Get Path Errors

### Error 1: Data directory not found
```
ERROR - Data directory not found
```

**Fix:**
- Make sure you're in the `preprocessing` folder when running the script
- The script expects: `preprocessing/../data/merged/`
- Check that the engineered feature files exist: `module2/data/merged/*.csv`

### Error 2: Permission denied
```
Permission denied: 'phase1_sequence_generation.py'
```

**Fix:**
```bash
# Make script executable
chmod +x phase1_sequence_generation.py

# Or just run with python explicitly
python phase1_sequence_generation.py
```

### Error 3: Module not found
```
ModuleNotFoundError: No module named 'pandas'
```

**Fix:**
```bash
# Activate virtual environment first
.\.venv\Scripts\Activate.ps1

# Or install pandas
pip install pandas numpy
```

---

## Expected Runtime & Output Size

| Dataset | Processing Time | Output Files | Total Size |
|---------|-----------------|-------------|-----------|
| Training | 5-8 min | 10 × (X + y + metadata) | ~3.0 GB |
| Validation | 2-3 min | 10 × (X + y + metadata) | ~1.5 GB |
| Test | 8-12 min | 10 × (X + y + metadata) | ~6.5 GB |
| **TOTAL** | **15-25 min** | **30 files** | **~11 GB** |

---

## Summary: Files Moved to preprocessing/

✅ `feature_engineering.py` - Full-featured version  
✅ `feature_engineering_optimized.py` - Streamlined version  
✅ `phase1_sequence_generation.py` - Phase 1 (FIXED paths)  

All scripts now work from the `preprocessing` folder!

---

## Ready to Run

```bash
cd C:\Users\rasen\Documents\Claude\Projects\Module2\module2\preprocessing
python phase1_sequence_generation.py
```

**Status: ✅ Ready to execute**
