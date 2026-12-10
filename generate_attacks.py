import os
import torch
import numpy as np
import torchattacks
from model_setup import DEVICE, load_model, load_test_images, measure_accuracy

# ============================================================================
# SETTINGS AND CONSTANTS
# ============================================================================

# the random seed, set so the attacks come out the same every run
SEED = 2077

# the folder the adversarial image caches are saved into
OUTPUT_DIR = "AttackCache"

# how many images to run through an attack at once
BATCH_SIZE = 128

# how many test images to attack
COUNT = 200

# ============================================================================
# ATTACK GENERATION
# ============================================================================

# Function that runs an attack across all of the images in batches
# Takes in three inputs
# 1. attack -> the attack to run on the images
# 2. images -> the images to attack
# 3. labels -> the correct label for each image
# Returns -> the adversarial images as a single tensor
def generate(attack, images, labels):
    # storage for each batch of adversarial images as we make them
    adv_batches = []
    # the total number of images to attack
    total = images.shape[0]

    # go through the images in batches so we never attack everything at once
    for start in range(0, total, BATCH_SIZE):
        batch_images = images[start:start + BATCH_SIZE]
        batch_labels = labels[start:start + BATCH_SIZE]

        # run the attack on this batch to produce its adversarial images
        adv = attack(batch_images, batch_labels)

        # detach from the gradient graph and move to the cpu so we can store it
        adv_batches.append(adv.detach().cpu())

    # join all the batches back into one tensor of adversarial images
    return torch.cat(adv_batches, dim=0)

# ============================================================================
# MAIN
# ============================================================================

# The code to execute if this is the main file as opposed to being called.
# Runs every attack on the same set of images and saves each result to its own cache file.
if __name__ == "__main__":
    # set the random seed so the attacks are reproducible
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    # make the output folder if it does not already exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # print the device being used (cuda, mps, cpu, etc)
    print(f"Using device: {DEVICE}")
    # load the model and the test images we will attack
    model = load_model()
    images, labels = load_test_images(COUNT)

    # the list of attacks to run, each paired with the name we save it under.
    # the numbers are the strength settings for each attack and can be tuned.
    attacks = [
        ("fgsm",     torchattacks.FGSM(model, eps=8/255)),
        ("pgd",      torchattacks.PGD(model, eps=8/255, alpha=2/255, steps=10)),
        ("cw",       torchattacks.CW(model, c=1, steps=100)),
        ("onepixel", torchattacks.OnePixel(model, pixels=1, steps=100, popsize=400, inf_batch=256)),
    ]

    # run each attack, measure how well it worked, and save the results
    for name, attack in attacks:
        print(f"\nGenerating '{name}' on {COUNT} images...")

        # make the adversarial images for this attack
        adversarial = generate(attack, images, labels)

        # measure accuracy on the clean images and on the adversarial images.
        clean_accuracy = measure_accuracy(model, images, labels)
        adversarial_accuracy = measure_accuracy(model, adversarial, labels)

        # save the adversarial images, the clean images, the labels, and some metadata.
        # saved as a float tensor file so the perturbations are preserved exactly.
        torch.save({
            "adversarial": adversarial,
            "clean": images,
            "labels": labels,
            "attack": name,
            "count": COUNT,
            "seed": SEED,
            "params": str(attack),
        }, f"{OUTPUT_DIR}/{name}.pt")

        print(f"  clean accuracy:       {clean_accuracy:.2%}")
        print(f"  adversarial accuracy: {adversarial_accuracy:.2%}")
        print(f"  saved {OUTPUT_DIR}/{name}.pt")