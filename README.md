# ACMSE 2026 Programming Contest – Grayscale Image Segmentation

Meghkumar Patel, Troy Univeristy, mpatel224694@troy.edu

This project provides an exact and deterministic algorithm to solve grayscale image segmentation by analyzing the local similarity of pixels. The goal is to split each given image into segments in which the ID of each pixel belongs to the segment in compliance with the rules mentioned below.

## Rule Implemented
For every grayscale image:

- only up, down, left, and right neighbors are considered;
- two neighboring pixels are connected when `abs(I1 - I2) <= 15`;
- one segment is one connected component.

The output mask has the same height and width as the input image. Each pixel in
the mask stores the integer ID of its segment.

# Key Design Insight 
During development, I observed that the provided training masks do not strictly follow the intensity-based rule. Instead, they appear to be based on human or semantic grouping.

I identified that the training masks are not aligned with the rule and therefore treated the problem as a deterministic graph segmentation task rather than a learning problem.

Because the evaluation is based on the mathematical rule, the segmentation for each image is uniquely defined. This removes the need for approximation or prediction and allows for an exact algorithmic solution.

# Algorithms and Implementation 

The method relies on Connected Component Labeling (CCL) algorithm based on two passes and a Union-Find (Disjoint Set) data structure.

Reasons to Apply This Approach:

1. It finds exact solution (calculates connected components)
2. Has linear running time (O(N), N = number of pixels)
3. Does not use recursion (uses small amount of memory)
4. Is common approach in image processing area

# First Pass
Pixels are considered in row-major order. For every pixel, it is checked:

1. LEFT and UP neighbors only (already processed)
2. If the intensity difference condition is satisfied, labels are reused
3. If both neighbors are valid and have different labels, then merge operation performed

# Union-Find Optimization
Union-Find uses:

1. Path compression to ensure quick searches
2. Union by rank to keep trees balanced

This guarantees nearly linear complexity, even for huge images.

# Second Pass
In the second pass:

1. Labels are sorted out using Union-Find
2. Labels are compressed to fit in a deterministic series: 0, 1, 2, ......

# Why Not BFS/DFS?
BFS/DFS can find connected components too, but they weren't applied as the main technique due to the following reasons:

1. Need to apply BFS/DFS individually for every component
2. Need to keep track of queue/stack for every region
3. Potential problems with maximum recursion depth in Python for DFS
4. Less efficiency for image processing than two-pass CCL

However:
Use BFS for verification only
Use CCL + Union-Find for segmentation

# Efficiency
Time Complexity: O(N) per image
Memory usage is minimal (no explicit graph storage)
Only LEFT and UP neighbors are checked to avoid redundant work

## How The Code Is Organized

- `src/`                # Core logic (segmentation, union-find, validation)
- `run.py`              # Main execution script
- `results/`            # Final output masks (submission)
- `tests/`              # Unit tests
- `README.md`           # Documentation
- `requirements.txt`    # Dependencies
- `src/segment.py`      # contains the two-pass connected-component labeling logic.
- `src/union_find.py`   # stores provisional label equivalences during CCL.
- `src/validator.py`    # independently checks correctness with a BFS proof path.
- `src/image_io.py`     # loads grayscale images and saves raw label PNGs.



## Validation

The validator is intentionally separate from the production algorithm.

It checks:

- the image and mask have the same shape;
- labels are integer, non-negative, and compact;
- every valid local graph edge stays inside one segment;
- an independent iterative BFS recomputation produces the same partition.

The BFS comparison is label-invariant, so it checks grouping rather than the
specific numeric names of labels.

## Install Numpy >= 1.26 & Pillow >= 10.0


## METHOD OF IMPLEMENTATION

From the project folder

1. To generate the 50 test masks (Without validation):
 (~ 6.6 sec)

```bash
python3 run.py \
  --input_dir contest_dataset/test/images \
  --output_dir results \
  --summary_csv reports/summary.csv \
  --no_validate
```

2. To generate the 50 test masks (With validation):
 (~ 13.6 sec)

```bash
python3 run.py \
  --input_dir contest_dataset/test/images \
  --output_dir results \
  --summary_csv reports/summary.csv
```

This processes the test images in sorted filename order, validates each mask,
and writes a summary CSV with dimensions, segment counts, and runtimes.

3. To generate the 50 test masks with preview images:
(~14.5 sec)

```bash
python3 run.py \
  --input_dir contest_dataset/test/images \
  --output_dir results \
  --summary_csv reports/summary.csv \
  --preview_dir previews
```

The `previews/` folder is for demo and explaination only. 


## Output Format

The official masks will be stored in a raw 16-bit PNG format. The pixels
will store the segment ID number rather than any display value. The program
never normalizes or colorizes the official masks.

If the resulting mask would have a label that exceeds the `uint16` range,
the program stops execution rather than truncating the output.

## Tests

```bash
python3 -m unittest discover -s tests
```

The tests include coverage of threshold equality checking, diagonal segment
rejection, chain-connectedness, `uint8` overflow safety, label-equivalence
merging, BFS verification, and `uint16` overflow safety.

## Failure Policy

- unreadable image: raise an error with the filename and stop;
- label overflow: stop before outputting;
- validation fail: delete the invalid official mask and stop;
- preview generation fail: only raise a warning; do not stop;
- summary CSV generation fail: raise a fatal error; do not stop.

## Reproducibility

The output process is deterministic. Files are read in sorted order,
CCL is done in row-major order, provisional labels are picked as the smaller
valid neighbor, Union-Find tie breaking is deterministic, and label numbers
are chosen by row-major order compacting.