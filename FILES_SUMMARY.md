# Files Summary: What Needs to Run

## The 3 Critical Execution Files

When starting from scratch with raw data, you need to execute these **3 files in order:**

### 1️⃣ merge_cases.py
```
File: module2/preprocessing/merge_cases.py
Runner: module2/run_merge_cases.py

Purpose: Merge 8 metric CSVs into 1 case CSV
Input:   32 raw metric CSV files (4 cases × 8 metrics)
Output:  4 merged CSV files (one per case)

Run: python run_merge_cases.py
Time: ~30 seconds
```

### 2️⃣ normalize_and_merge.py
```
File: module2/preprocessing/normalize_and_merge.py
Runner: module2/run_normalize_and_merge.py

Purpose: Normalize each case + merge all 4 into 1 dataset
Input:   4 merged CSV files from Step 1
Output:  1 merged CSV + 1 normalization stats JSON

Run: python run_normalize_and_merge.py
Time: ~5 seconds
```

### 3️⃣ add_per_container_normalization.py
```
File: module2/preprocessing/add_per_container_normalization.py
Runner: (No runner yet - run directly)

Purpose: Add per-container normalized columns
Input:   1 merged CSV from Step 2
Output:  1 new dataset CSV + 1 per-container stats JSON

Run: python preprocessing/add_per_container_normalization.py
Time: ~30 seconds
```

---

## Execution Flow

### Current Structure (Before Reorganization)
```
module2/
├── run_merge_cases.py              ← Execute 1st (Step 1)
├── run_normalize_and_merge.py      ← Execute 2nd (Step 2)
└── preprocessing/
    └── add_per_container_normalization.py ← Execute 3rd (Step 3)
```

**Commands:**
```bash
cd module2
python run_merge_cases.py
python run_normalize_and_merge.py
python preprocessing/add_per_container_normalization.py
```

---

### After Reorganization (Recommended)
```
module2/
└── preprocessing/
    ├── run_merge_cases.py          ← Move here
    ├── run_normalize_and_merge.py  ← Move here
    ├── run_per_container_norm.py   ← Create (wrapper)
    ├── merge_cases.py
    ├── normalize_and_merge.py
    └── add_per_container_normalization.py
```

**Commands:**
```bash
cd module2/preprocessing
python run_merge_cases.py
python run_normalize_and_merge.py
python run_per_container_norm.py
```

Much cleaner! ✓

---

## Output at Each Stage

### After Step 1: merge_cases.py
```
module2/data/processed/
├── complex_case1_merged.csv   (283,496 rows × 10 columns)
├── complex_case2_merged.csv   (99,235 rows × 10 columns)
├── single_case1_merged.csv    (75,249 rows × 10 columns)
└── single_case2_merged.csv    (79,959 rows × 10 columns)

Total: ~538k rows of raw merged data
```

### After Step 2: normalize_and_merge.py
```
module2/data/merged/
├── training_data_normalized_merged.csv (533,338 rows × 11 columns, ~220 MB)
└── normalization_stats.json (per-case mean/std/min/max for denormalization)

Status: Per-case z-score normalization applied ✓
```

### After Step 3: add_per_container_normalization.py
```
module2/data/merged/
├── training_data_with_container_norm.csv (533,338 rows × 18 columns, ~400 MB) ← USE THIS
└── per_container_stats.json (per-container mean/std/min/max)

Status: Ready for Phase 1 (sequence generation) ✓
```

---

## Which Output File to Use Next?

### For Phase 1 (Sequence Generation)
**Use:** `training_data_with_container_norm.csv`

**Columns to use:** 
```python
metrics_to_predict = [
    'container_cpu_usage_seconds_total_norm_container',
    'container_cpu_system_seconds_total_norm_container',
    'container_cpu_user_seconds_total_norm_container',
    'container_memory_usage_bytes_norm_container',
    'container_memory_working_set_bytes_norm_container',
    'container_memory_rss_norm_container',
    'container_memory_cache_norm_container'
]
```

**Why these?**
- Per-container normalized (N(0,1) per container)
- All 27 containers have same distribution
- GRU learns pure temporal patterns
- Better for model training

### Other Columns (For Denormalization at Inference)
```python
# Keep these for final predictions
'training_data_normalized_merged.csv'  # Original per-case normalized

# Use stats to denormalize
'per_container_stats.json'  # Per-container stats
'normalization_stats.json'  # Per-case stats
```

---

## Dependencies & Prerequisites

### Before Running Step 1
```
✓ Raw data must exist at: module2/data/raw/
  ├── single/case2/container/kpi_container_*.csv (8 files)
  ├── complex/case2/container/kpi_container_*.csv (8 files)
  ├── single/case1/container/kpi_container_*.csv (8 files)
  └── complex/case1/container/kpi_container_*.csv (8 files)

✓ Config file exists: module2/config/data_config.yaml
  (Defines paths, cases, metrics)

✓ Processed folder exists (created automatically): module2/data/processed/

✓ Merged folder exists (created automatically): module2/data/merged/
```

### Before Running Step 2
```
✓ Step 1 outputs exist (4 merged CSVs in processed/)
✓ Same config/paths requirements
```

### Before Running Step 3
```
✓ Step 2 outputs exist (merged CSV)
✓ No additional prerequisites
```

---

## Reorganization: Step-by-Step

### Step 1: Create wrapper script
Create `module2/preprocessing/run_per_container_norm.py`:
```python
#!/usr/bin/env python3
"""Wrapper to run per-container normalization"""

from add_per_container_normalization import PerContainerNormalizer
from pathlib import Path

def main():
    script_dir = Path(__file__).parent.parent
    merged_data_path = script_dir / "data" / "merged" / "training_data_normalized_merged.csv"
    output_path = script_dir / "data" / "merged"
    
    normalizer = PerContainerNormalizer(str(merged_data_path), str(output_path))
    results = normalizer.process()
    return results

if __name__ == "__main__":
    main()
```

### Step 2: Move runner scripts
```bash
cd module2
move run_merge_cases.py preprocessing/
move run_normalize_and_merge.py preprocessing/
```

### Step 3: Move analysis notebooks
```bash
mkdir analysis
move analysis_merged_data.ipynb analysis/
move analysis_merged_data_comprehensive.ipynb analysis/
move cpu_variance_diagnostic.ipynb analysis/
```

### Step 4: Verify paths in runners (if needed)
Check if moved scripts reference any hardcoded paths that need updating.

---

## Time Breakdown

| Step | Operation | Time | Output |
|------|-----------|------|--------|
| 1 | Merge 32 CSVs → 4 merged | ~30s | 538k rows |
| 2 | Normalize 4 → merge into 1 | ~5s | 533k rows, normalized |
| 3 | Add per-container norm | ~30s | Dataset ready for ML |
| Optional | Analyze with notebooks | 2-5m | Verification ✓ |
| **Total** | **Complete preprocessing** | **~1-10 min** | **Ready for Phase 1** |

---

## File Checklist

### Must Have (Required)
```
✓ preprocessing/merge_cases.py
✓ preprocessing/normalize_and_merge.py
✓ preprocessing/add_per_container_normalization.py
✓ run_merge_cases.py (or move to preprocessing/)
✓ run_normalize_and_merge.py (or move to preprocessing/)
✓ config/data_config.yaml
```

### Should Have (For verification)
```
✓ analysis_merged_data.ipynb
✓ analysis_merged_data_comprehensive.ipynb
✓ cpu_variance_diagnostic.ipynb
```

### Documentation
```
✓ FROM_SCRATCH_WORKFLOW.md
✓ QUICK_START.md (this type)
✓ PROPOSAL_ROADMAP.md
✓ ACTION_PLAN.md
```

---

## Decision Tree: What to Do

```
START: Do you have raw data?
  ├─ YES → Run Step 1
  │        (merge_cases.py)
  │        ↓
  │        Run Step 2
  │        (normalize_and_merge.py)
  │        ↓
  │        Run Step 3
  │        (add_per_container_normalization.py)
  │        ↓
  │        Have training_data_with_container_norm.csv? → YES ✓
  │
  └─ NO  → Get data first!
           (AIOpsArena dataset needed)
```

---

## Summary

### Simple Answer to Your Questions

**Q: If I start from scratch with raw data, what files do I need to run?**

**A:** Run these 3 in order:
1. merge_cases.py (via run_merge_cases.py)
2. normalize_and_merge.py (via run_normalize_and_merge.py)
3. add_per_container_normalization.py (direct or via wrapper)

**Q: Can I move run_merge_cases.py and run_normalize_and_merge.py to preprocessing folder?**

**A:** YES, and you should!
- Move both runners to preprocessing/
- Create run_per_container_norm.py wrapper
- Move analysis notebooks to analysis/ folder
- Results: Much cleaner structure
- Time to reorganize: ~5 minutes

**Q: How long to go from raw data to ready for training?**

**A:** 
- Execution only: ~1 minute
- With reorganization: ~6 minutes
- With verification: ~10 minutes

---

## Next: After These 3 Scripts

Once you have `training_data_with_container_norm.csv`:

**Phase 1 (Sequence Generation)** - TBD
- Takes 533k rows
- Creates 240-step windows
- Generates 1-12 step prediction targets
- Output: ~393,000 training sequences

Shall I explain Phase 1 in detail?
