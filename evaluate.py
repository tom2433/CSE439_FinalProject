import glob
import numpy as np
import pandas as pd
import torch
import filters
from model_setup import load_model, measure_accuracy

# ============================================================================
# SETTINGS AND CONSTANTS
# ============================================================================

# the folder the adversarial image caches are read from
CACHE_DIR = "AttackCache"

# the csv file the results are written to
RESULTS_FILE = "results.csv"

# ============================================================================
# HELPERS
# ============================================================================

# Function that applies a transform to every image in a batch
# Takes in two inputs
# 1. transform_fn -> the transform to run on a single image
# 2. images -> the batch of images to transform
# Returns -> the transformed images as a single tensor
def apply_transform(transform_fn, images):
    # storage for each transformed image
    results = []

    # go through the images one at a time
    for img in images:
        # convert from a tensor (channels, height, width) to a numpy array
        # (height, width, channels) which is the format the transforms expect
        arr = img.permute(1, 2, 0).numpy()

        # run the transform, then clip to [0,1] so the result is a valid image
        out = np.clip(transform_fn(arr), 0, 1)

        # convert back to a tensor (channels, height, width) and store it
        results.append(torch.from_numpy(out).permute(2, 0, 1).float())

    # join all the transformed images back into one tensor
    return torch.stack(results)

# ============================================================================
# TRANSFORM SWEEP
# ============================================================================

# the list of transforms to test, each as (family, intensity, function).
# each transform is swept across a range of intensities so we can see how the effect
# changes from gentle to harsh. the x=value default argument captures the current loop
# value so every entry keeps its own intensity.
transforms_to_test = []

# jpeg compression, swept from high quality (gentle) to low quality (harsh)
for quality in [90, 80, 70, 60, 50, 40, 30, 20, 10]:
    transforms_to_test.append(("jpeg", quality, lambda a, q=quality: filters.jpeg_compress(a, q)))

# bit depth reduction, swept from many bits (gentle) to few bits (harsh)
for bits in [7, 6, 5, 4, 3, 2, 1]:
    transforms_to_test.append(("bit_depth", bits, lambda a, b=bits: filters.bit_depth_reduction(a, b)))

# gaussian blur, swept by the number of passes (more passes is harsher).
# both kernel sizes are tested so we can compare a gentle 3x3 against a wider 5x5.
for passes in [1, 2, 3, 4]:
    transforms_to_test.append(("blur_3x3", passes, lambda a, p=passes: filters.apply_convolution_matrix(a, filters.GAUSSIAN_BLUR_3x3, p)))
for passes in [1, 2, 3, 4]:
    transforms_to_test.append(("blur_5x5", passes, lambda a, p=passes: filters.apply_convolution_matrix(a, filters.GAUSSIAN_BLUR_5x5, p)))
# median filter, swept by the neighborhood size (bigger is harsher)
for size in [3, 5, 7]:
    transforms_to_test.append(("median", size, lambda a, s=size: filters.median_filter(a, s)))

# ============================================================================
# MAIN
# ============================================================================

# The code to execute if this is the main file as opposed to being called.
# Loads each attack cache, runs every transform on the clean and adversarial images,
# records the accuracy results, and saves them to a csv.
if __name__ == "__main__":
    # load the model we score the images against
    model = load_model()

    # storage for one row of results per attack and transform combination
    records = []

    # go through each attack cache file in the cache folder
    for cache_file in sorted(glob.glob(f"{CACHE_DIR}/*.pt")):
        # load the saved bundle. weights_only=False is needed because the bundle
        # holds metadata strings alongside the tensors.
        bundle = torch.load(cache_file, weights_only=False)
        attack_name = bundle["attack"]
        clean = bundle["clean"]
        adversarial = bundle["adversarial"]
        labels = bundle["labels"]

        # baseline accuracy with no transform, on the clean and the adversarial images
        clean_acc = measure_accuracy(model, clean, labels)
        attacked_acc = measure_accuracy(model, adversarial, labels)
        print(f"\n{attack_name}: clean {clean_acc:.2%}, attacked {attacked_acc:.2%}")

        # try every transform at every intensity
        for transform_family, intensity, transform_fn in transforms_to_test:
            # apply the transform to the clean images and to the adversarial images
            transformed_clean = apply_transform(transform_fn, clean)
            transformed_adversarial = apply_transform(transform_fn, adversarial)

            # measure accuracy after the transform on each
            clean_after = measure_accuracy(model, transformed_clean, labels)
            attacked_after = measure_accuracy(model, transformed_adversarial, labels)

            # record all the numbers for this attack and transform combination.
            # recovery is how much accuracy the transform won back on adversarial images.
            # clean_cost is how much clean accuracy the transform gave up.
            records.append({
                "attack": attack_name,
                "transform": transform_family,
                "intensity": intensity,
                "clean_acc": clean_acc,
                "attacked_acc": attacked_acc,
                "clean_after_transform": clean_after,
                "attacked_after_transform": attacked_after,
                "recovery": attacked_after - attacked_acc,
                "clean_cost": clean_acc - clean_after,
            })
            print(f"  {transform_family:10s} {intensity:>3}  clean {clean_after:.2%}  attacked {attacked_after:.2%}")

    # put all the rows into a table and save it to a csv
    results = pd.DataFrame(records)
    results.to_csv(RESULTS_FILE, index=False)
    print(f"\nSaved {len(results)} rows to {RESULTS_FILE}")