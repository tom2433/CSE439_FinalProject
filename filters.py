import io
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from scipy import ndimage

'''
AREA FOR NOTES ABOUT THE PROGRAM AS A WHOLE. ADD NICE INTRO HERE

NOTE convolution_matrix -> CM



'''

# These are the two Gaussian Blur Kernals (Convolution Matricies) we will be using
# They are responsible for how many pixels are taken into account when blurring
# See the below link for more details
# https://en.wikipedia.org/wiki/Kernel_(image_processing)#Details

GAUSSIAN_BLUR_3x3 = np.array([[1, 2, 1],
                              [2, 4, 2],
                              [1, 2, 1]], float)/ 16.0


GAUSSIAN_BLUR_5x5 = np.array([[1,  4,  6,  4, 1],
                              [4, 16, 24, 16, 4],
                              [6, 24, 36, 24, 6],
                              [4, 16, 24, 16, 4],
                              [1,  4,  6,  4, 1]], float) / 256.0

# Testing function, this opens an image and ensures it is
# in the proper format for the filters.
def open_and_convert(image_path):
    # Open the image at the given path
    img = Image.open(image_path)
    # Make sure the image is in RGB format, not ARGB, CMYK, etc
    img = img.convert("RGB")
    # Convert the image to an array of float values
    arr = np.asarray(img, float)
    # Normalize the float values to [0,1] where 0 is black, 1 is white
    arr = arr / 255.0
    return arr

# Function to save the image for viewing
def save_image(image_array, output_name="out.png"):
    # Make sure the image array is in the bound [0, 1]
    clipped = np.clip(image_array, 0, 1)
    # Convert the image array back to [0, 255]
    denormalized = (clipped * 255).round()
    # Convert to the u8 data type (8-bit integer) for saving
    u8 = denormalized.astype(np.uint8)
    # Save the image
    Image.fromarray(u8).save(output_name)

# Apply any convolution matrix to an image utilizing wrap around edges
# 1. image_array -> the array representation of the image, should be a float in [0,1]
# 2. convolution_matrix -> the matrix of weights, should be oddxodd
# 3. passes -> the number of times to apply the convolution matrix, in case you want to do an operation multiple times
# Returns -> the filtered array (may fall outside [0,1])
def apply_convolution_matrix(image_array, convolution_matrix, passes=1):
    # NOTE being pedantic, this is cross-correlation not convolution, but I am going to follow
    # the conventions used by CNNs

    # find the radius of the CM, ex 3x3 -> 1
    r = convolution_matrix.shape[0] // 2

    # create a variable to hold the output
    # this exists to store iterative results of applying the CM
    output = image_array

    # loop through the number of passes of the CM
    for _ in range(passes):

        # the local storage for the results of the current iteration of the CM
        iteration_output = np.zeros_like(output, dtype=float)

        # This is the actual convolution. The idea is that we iterate over the CM and apply each
        # spot's effect across the whole image at once, one offset at a time. The reason is to
        # minimize the amount of looping in python, since it is much slower than the compiled C
        # that numpy is built on.
        for delta_index_col in range(-r, r+1):
            for delta_index_row in range(-r, r+1):
                # grab the weight for this spot in the CM
                weight = convolution_matrix[delta_index_col + r, delta_index_row + r]

                # slide the whole image over by this spot's offset using .roll (which wraps
                # around the edges), scale it by the weight, and add it into the running total
                iteration_output += weight * np.roll(output, (delta_index_row, delta_index_col), axis=(0,1))

        # reassign the iterative storage to the result of the current iteration
        output = iteration_output

    # return the results
    return output

# Function to perform bit depth reduction on an image
# The idea is we reduce the precision at which we store the colors of the image and through that
# we destroy some of the precise values chosen to try to purturb the image
# 1. image_array -> the array representation of the image
# 2. bits -> the amount of bits for us to store color data at.
# Returns -> the resultant image array
def bit_depth_reduction(image_array, bits):
    # Determine the quality with which we are storing the images information
    levels = 2 ** bits
    
    # clip the input to make sure it is in the bounds of [0,1]
    clipped = np.clip(image_array, 0, 1)
    
    # now map the input to an levels number of discrete values
    return np.round(clipped * (levels - 1)) / (levels - 1)

# Apply a median filter to an image using wrap around edges
# A median filter replaces each pixel with the median value of the "neighborhood" around it. This is
# good at removing lone outlier pixels while keeping edges fairly sharp, since the median ignores a
# single extreme value instead of averaging it in like a blur would.
# 1. image_array -> the array representation of the image, should be a float in [0,1]
# 2. size -> the width of the square neighborhood, should be odd
# Returns -> the filtered array
def median_filter(image_array, size=3):

    # find the radius of the neighborhood, ex size 3 -> 1
    r = size // 2

    # make a copy of the whole image shifted into each position in the neighborhood. 
    # .roll slides the image over and wraps the values around the edges so the result stays the same size
    shifted_copies = []
    for delta_col in range(-r, r+1):
        for delta_row in range(-r, r+1):
            shifted_copies.append(np.roll(image_array, (delta_row, delta_col), axis=(0,1)))

    # assign a pixel a new value which is the median of its neighbors
    stack = np.stack(shifted_copies, axis=0)
    return np.median(stack, axis=0)

# Apply JPEG compression to an image at the given quality level
# JPEG is a lossy image format: in order to save images at a smaller size it throws away some
# information, this is what leads to some of the famous artifacting the format has.
# the idea is during the process of that compression we potentially could 
# eliminate some of the fine details that enable attacks
# 1. image_array -> the array representation of the image
# 2. quality -> the JPEG quality we want the image at, should be in the range [0, 95]
# Returns -> the image array representation of the image after JPEG Compression in the range [0,1]
def jpeg_compress(image_array, quality=75):

    # convert from our internal format back to [0,255] pixel representation
    u8 = (np.clip(image_array, 0, 1) * 255).round().astype(np.uint8)

    # wrap the pixel array in a PIL image object so it can be encoded as JPEG
    img = Image.fromarray(u8)

    # write the compressed JPEG into an in-memory buffer, this is to prevent creating files
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)

    # rewind the buffer to the start and read the compressed image back out of it
    buffer.seek(0)
    compressed = Image.open(buffer)

    # convert back to a float image in [0,1] so the output matches the input format
    return np.asarray(compressed, float) / 255.0


if __name__ == "__main__":

    # open the image we want to run the transformations on
    image = open_and_convert("./SourceImages/chelsea.png")

    # run each transformation on the image
    blurred    = apply_convolution_matrix(image, GAUSSIAN_BLUR_5x5, passes=1)
    reduced    = bit_depth_reduction(image, 3)
    medianed   = median_filter(image, 3)
    compressed = jpeg_compress(image, 20)

    # save the results so we can view them
    save_image(image,      "./OutputImages/original.png")
    save_image(blurred,    "./OutputImages/blurred.png")
    save_image(reduced,    "./OutputImages/bit_depth.png")
    save_image(medianed,   "./OutputImages/median.png")
    save_image(compressed, "./OutputImages/jpeg.png")