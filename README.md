# CSE439_FinalProject

A repo to store all work done for the CSE439 final project.

## About the Experiment

The purpose of our experiment is to determine what type of filter (Guassian blur - 3x3 and 5x5, bit-depth reduction, median filtering, JPEG compression), when applied to an input image, can increase the robustness of a ResNet-20 CNN classifier trained on CIFAR-10 against attacks like PGD/FGSM, C&W, and One-Pixel Attack.  

## How to run
1. run `model_setup.py`
2. run `generate_attacks.py`
     Note, if you have the AttackCache you don't need to run this, this is just incase you want to regenerate the attack data.
3. run `evaluate.py`
