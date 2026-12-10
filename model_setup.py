import torch
import torch.nn as nn
from torchvision import datasets, transforms

# ============================================================================
# SETTINGS AND CONSTANTS
# ============================================================================

# pick the fastest device available: cuda (nvidia gpu) > mps (apple silicon gpu) > cpu
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# the ten CIFAR-10 class names, in the order the model outputs them
CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]

# The mean and std deviation the model's training images had.
# Since these differ from the input need to convert incoming images to being normalized before passing them in.
CIFAR10_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR10_STD  = [0.2023, 0.1994, 0.2010]

# ============================================================================
# MODEL SETUP
# ============================================================================

# This allows us to make the normalization step a layer of the model itself rather than a manual
# process to be performed ahead of time. Now the model accepts entries within [0,1] and normalizes
# them itself.
class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        # store mean and std shaped as (1, 3, 1, 1) so they broadcast across a batch of images.
        # register_buffer means they move to the gpu with the model but are not trained.
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std",  torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        # subtract the mean and divide by the std for each channel
        return (x - self.mean) / self.std

# Function that loads the pretrained ResNet-20 and wraps it so it accepts images in [0,1]
# Takes in no inputs
# Returns -> the model, ready to accept input, on the most efficient device and in evaluation mode
def load_model():
    # download the pretrained classifier.
    base_model = torch.hub.load("chenyaofo/pytorch-cifar-models",
                                "cifar10_resnet20",
                                pretrained=True,
                                trust_repo=True)

    # add the normalizing layer to the front so we don't have to normalize each input manually first.
    model = nn.Sequential(Normalize(CIFAR10_MEAN, CIFAR10_STD), base_model)

    # put it on the device and switch to evaluation mode
    model = model.to(DEVICE)
    model.eval()
    return model

# ============================================================================
# DATA AND EVALUATION
# ============================================================================

# Function to grab and process the test images
# Takes in one input
# 1. count -> how many test images to load (defaults to 1000)
# Returns -> the images as a single tensor, and their labels as a single tensor
def load_test_images(count=1000):
    # builds the converter to take inputs and ensure they are in the correct format
    to_tensor = transforms.ToTensor()

    # creates the test data set by downloading the CIFAR10 data if not present,
    # then transforms the images to make sure they are in the correct format
    test_dataset = datasets.CIFAR10(root="./data", train=False, download=True, transform=to_tensor)

    # builds a list of images of the correct length
    images = torch.stack([test_dataset[i][0] for i in range(count)])

    # gathers the correct labels for all of the images
    labels = torch.tensor([test_dataset[i][1] for i in range(count)])
    return images, labels

# Function that runs images through the model and measures its accuracy
# Takes in four inputs
# 1. model -> the model to test
# 2. images -> the images to classify
# 3. labels -> the correct label for each image
# 4. batch_size -> how many images to run through at once (defaults to 256)
# Returns -> the fraction of images classified correctly, from 0 to 1
def measure_accuracy(model, images, labels, batch_size=256):
    # correct images count
    correct = 0
    # the total images seen
    total = images.shape[0]

    # turns off any training features since we are only testing, not training
    with torch.no_grad():

        # loop through all the images and check accuracy.
        # This was written as such to be able to take advantage of more powerful
        # hardware resources that may be available.
        for start in range(0, total, batch_size):
            # grab this batch of images and labels and move them onto the device
            batch_images = images[start:start + batch_size].to(DEVICE)
            batch_labels = labels[start:start + batch_size].to(DEVICE)

            # run the batch through the model to get a score for each class
            logits = model(batch_images)

            # pick the highest scoring class as the prediction for each image
            predictions = logits.argmax(dim=1)

            # count how many predictions matched the real label and add to the running total
            correct += (predictions == batch_labels).sum().item()
    # return the accuracy as a fraction
    return correct / total

# ============================================================================
# MAIN
# ============================================================================

# The code to execute if this is the main file as opposed to being called.
# This is a sanity check, the accuracy should come out around 91-93%.
if __name__ == "__main__":
    # print the device being used (cuda, mps, cpu, etc)
    print(f"Using device: {DEVICE}")
    # loads the model
    model = load_model()
    # grabs 1000 test images
    images, labels = load_test_images(1000)
    # checks the accuracy of the base model
    accuracy = measure_accuracy(model, images, labels)
    # displays results.
    print(f"Clean accuracy on {len(images)} test images: {accuracy:.2%}")