# Quick Start: From Raw Data to Ready for Training

## Current Setup (Organized Structure)

### From Scratch in 3 Commands

**Always run from `module2` directory** (not preprocessing):

```bash
cd C:\Users\DELL\Documents\Claude\Projects\short-term-prediction\module2

# Step 1: Merge metrics by case (creates 4 CSVs in data/processed/)
python preprocessing/run_merge_cases.py

# Step 2: Normalize & merge all cases (creates merged CSV + stats in data/merged/)
python preprocessing/run_normalize_and_merge.py

# Step 3: Add per-container normalization (adds normalized columns to data/merged/)
python preprocessing/run_per_container_norm.py
```

**Time:** ~1 minute  
**Output:** `training_data_with_container_norm.csv` - ready for Phase 1 (sequences)

---

## Important: Run from module2, Not preprocessing

❌ **DO NOT run from preprocessing folder:**
```bash
cd preprocessing  # ← WRONG
python run_merge_cases.py  # Path issues
```

✅ **Always run from module2 folder:**
```bash
cd C:\Users\DELL\Documents\Claude\Projects\short-term-prediction\module2  # ← CORRECT
python preprocessing/run_merge_cases.py  # Paths resolve correctly
```

**Why?** The scripts resolve relative paths (like `./data/raw`) from the current working directory. Running from `module2` ensures paths resolve to the correct locations.

---

## Output Files After Each Step

### After Step 1 (merge_cases)
```
module2/data/processed/
├── complex_case1_merged.csv   (~283k rows)
├── complex_case2_merged.csv   (~99k rows)
├── single_case1_merged.csv    (~75k rows)
└── single_case2_merged.csv    (~80k rows)
```

### After Step 2 (normalize_and_merge)
```
module2/data/merged/
├── training_data_normalized_merged.csv    (533k rows × 11 columns, ~220 MB)
└── normalization_stats.json               (per-case z-score stats)
```

### After Step 3 (per_container_norm)
```
module2/data/merged/
├── training_data_with_container_norm.csv  (533k rows × 18 columns, ~400 MB) ← USE THIS
└── per_container_stats.json               (per-container stats)
```

---

## Verify Everything Worked

```bash
cd module2/analysis

# Simple check
jupyter notebook analysis_merged_data.ipynb

# Comprehensive analysis
jupyter notebook analysis_merged_data_comprehensive.ipynb

# CPU variance deep-dive
jupyter notebook cpu_variance_diagnostic.ipynb
```

Expected output: All checks should show ✓ PASS

---

## Files You'll Use Going Forward

```
Module 2 Workflow:

Raw Data (Step 0)
    ↓
merge_cases.py (Step 1)
    ↓
normalize_and_merge.py (Step 2)
    ↓
add_per_container_normalization.py (Step 3)
    ↓
training_data_with_container_norm.csv ← FOR PHASE 1 (SEQUENCES)
    ↓
[Next: Sequence Generation Script - TBD]
    ↓
[Then: GRU Model - TBD]
    ↓
[Then: Drift Detection - TBD]
```

---

## File Dependencies

### merge_cases.py depends on:
- ✓ config/data_config.yaml (paths, metrics, cases)
- ✓ Raw data in data/raw/

### normalize_and_merge.py depends on:
- ✓ Output from merge_cases.py (processed CSVs)
- ✓ config/data_config.yaml

### add_per_container_normalization.py depends on:
- ✓ Output from normalize_and_merge.py (merged CSV)
- ✓ No config file needed

---

## What Each File Does (One-Liner)

| File | Input | Output | Time |
|------|-------|--------|------|
| `merge_cases.py` | 32 metric CSVs | 4 merged CSVs (processed) | 30s |
| `normalize_and_merge.py` | 4 processed CSVs | 1 merged CSV + stats (merged) | 5s |
| `add_per_container_normalization.py` | 1 merged CSV | 1 dataset + stats | 30s |

---

## Common Issues & Solutions

### Issue: "File not found"
**Solution:** Check you're in correct directory
```bash
# Must be in module2/ or module2/preprocessing/
cd C:\Users\DELL\Documents\Claude\Projects\short-term-prediction\module2
```

### Issue: "config/data_config.yaml not found" or "File not found: data/raw"
**Solution:** ALWAYS run from module2/ root directory
```bash
# ✓ CORRECT - Run from module2
cd C:\Users\DELL\Documents\Claude\Projects\short-term-prediction\module2
python preprocessing/run_merge_cases.py

# ✗ WRONG - DO NOT run from preprocessing
cd preprocessing
python run_merge_cases.py  # Path resolution fails!
```

Path resolution works correctly when running from `module2/` because relative paths like `./data/raw` resolve from there.

### Issue: "Permission denied" on /merged folder
**Solution:** Already handled. Scripts automatically create and use the folder.

---

## Next After Preprocessing: Phase 1 (Sequences)

Once you have `training_data_with_container_norm.csv`:

```python
# Pseudo-code for next step

import pandas as pd

df = pd.read_csv('data/merged/training_data_with_container_norm.csv')

# Create sequences
for container in df['new_container_id'].unique():
    container_data = df[df['new_container_id'] == container]
    
    # Get per-container normalized columns
    metrics = [f'{m}_norm_container' for m in all_metrics]
    values = container_data[metrics].values
    
    # Create 240-step windows
    sequences = create_sliding_windows(values, window=240, stride=15)
    
    # Generate 1-12 step targets
    targets_1_step = sequences[:, 1:, :]   # shift by 1
    targets_2_step = sequences[:, 2:, :]   # shift by 2
    # ... up to 12 steps

# Save sequences to TensorFlow dataset format
```

But that's Phase 1 (next after preprocessing).

---

## Time Estimate: Full Preprocessing

```
Step 1: Merge cases         → 30 seconds
Step 2: Normalize & merge   → 5 seconds
Step 3: Per-container norm  → 30 seconds
─────────────────────────────────────
Total:                      → ~1 minute

+ Optional analysis         → 2-5 minutes
─────────────────────────────────────
Full with verification:     → ~5-10 minutes
```

**Once per project** (only run when starting fresh)

---

## Execution (Recommended)

### The Right Way

```bash
# ALWAYS run from module2 directory
cd C:\Users\DELL\Documents\Claude\Projects\short-term-prediction\module2

# Execute all 3 preprocessing scripts
python preprocessing/run_merge_cases.py
python preprocessing/run_normalize_and_merge.py
python preprocessing/run_per_container_norm.py
```

**Why this approach:**
- ✓ Paths resolve correctly
- ✓ Clean project organization
- ✓ All preprocessing code centralized in preprocessing/
- ✓ Works first time, every time
- ✓ No path debugging needed

---

## Summary

**Q: What files to run from scratch?**
A: 3 preprocessing scripts in order:
1. merge_cases.py
2. normalize_and_merge.py  
3. add_per_container_normalization.py

**Q: Can I move runners to preprocessing?**
A: YES! Better to do so. Creates cleaner structure.

**Q: How long from raw data to ready?**
A: ~1 minute execution + ~5 min reorganization

**Q: What's the output I use next?**
A: `training_data_with_container_norm.csv` for Phase 1 (sequences)

---

## Files to Reference

- `FROM_SCRATCH_WORKFLOW.md` - Detailed explanation
- `PROPOSAL_ROADMAP.md` - Complete 5-phase roadmap
- `ACTION_PLAN.md` - Implementation plan
- `QUICK_START.md` - This file (quick reference)

Ready to execute!
