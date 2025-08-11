# Semi-Conductor-Wafer-Defect-Detection-Using-Deep-Learning
from google.colab import drive
drive.mount('/content/drive')


# Importing Libraries
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
from tensorflow.keras.utils import plot_model
from tensorflow.keras.preprocessing import image
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Conv2D, Multiply, Reshape, Add

import os
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.layers import Rescaling
from sklearn.model_selection import train_test_split
import numpy as np


data_dir = '/content/drive/MyDrive/datasetimages'  # Make sure this path is correct
train_dir = os.path.join(data_dir, 'train')
test_dir = os.path.join(data_dir, 'val')



import os
print(f"Train directory exists: {os.path.exists(train_dir)}")
print(f"Validation directory exists: {os.path.exists(test_dir)}")



import os

# Function to count images in each class across main directories
def count_images_in_dataset(dataset_dir):
    """
    Counts the number of images in each class within the dataset.

    Parameters:
    - dataset_dir: str, path to the main dataset directory

    Returns:
    - class_counts: dict, mapping main directories and their classes to the image counts
    """
    class_counts = {}

    # Loop through main directories (e.g., train, vaki)
    for main_dir in os.listdir(dataset_dir):
        main_dir_path = os.path.join(dataset_dir, main_dir)

        # Ensure it's a directory
        if os.path.isdir(main_dir_path):
            class_counts[main_dir] = {}

            # Loop through subdirectories (classes)
            for class_name in os.listdir(main_dir_path):
                class_path = os.path.join(main_dir_path, class_name)

                # Ensure it's a directory
                if os.path.isdir(class_path):
                    # Count the number of files (images) in the class folder
                    image_count = len(os.listdir(class_path))
                    class_counts[main_dir][class_name] = image_count

    return class_counts
    # Example usage
dataset_dir = '/content/drive/MyDrive/datasetimages'  # Replace with the path to your dataset
image_counts = count_images_in_dataset(dataset_dir)

# Print results
for main_dir, classes in image_counts.items():
    print(f"Main Directory: {main_dir}")
    for class_name, count in classes.items():
        print(f"  Class: {class_name}, Number of Images: {count}")



CATEGORIES = ['Center', 'Random', 'Edge_Local', 'Edge_Ring','None','NearFull','Local','Donut','Scratch']
NUM_CATEGORIES = len(CATEGORIES)
NUM_CATEGORIES



def read_img(filepath, size):
    img = image.load_img(os.path.join(data_dir, filepath), target_size=size)
    img = image.img_to_array(img)
    return img


import os
from PIL import Image

def check_images(directory):
    """Checks images in a directory and removes corrupted ones."""
    for root, _, files in os.walk(directory):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                img = Image.open(file_path)
                img.verify()  # Verify if the image can be opened
            except (IOError, SyntaxError):
                print(f"Corrupted file detected and removed: {file_path}")
                os.remove(file_path)  # Remove the corrupted file

# Run the check on train and validation directories
check_images("/content/drive/MyDrive/datasetimages/train")
check_images("/content/drive/MyDrive/datasetimages/val")



# Clean corrupted images in train and validation directories
check_images(train_dir)
check_images(test_dir)





train_datagen = ImageDataGenerator(rescale=1./255) # Normalize pixel values to [0, 1]


# Create an ImageDataGenerator for validation (without augmentation)
test_datagen = ImageDataGenerator(rescale=1./255)

# Generate batches of tensor image data for training and testing
train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),  # Resize all images to 224x224
    batch_size=32,
    class_mode='categorical',  # 'binary' for binary classification, 'categorical' for multi-class
    shuffle=True,
    seed=42
)

validation_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=(224, 224),  # Resize all images to 224x224
    batch_size=32,
    class_mode='categorical',  # 'binary' for binary classification, 'categorical' for multi-class
    shuffle=False,
    seed=42
)



import tensorflow as tf
from tensorflow.keras.layers import (
    Dense,
    GlobalAveragePooling2D,
    Add,
    Reshape,
    Multiply,
    Conv2D,
    Input,
    Dropout,
    Lambda,
    Concatenate
)
from tensorflow.keras.applications import ResNet50

def cbam_block(input_feature, ratio=8):
    """CBAM Attention: Channel and Spatial Attention"""
    channel = input_feature.shape[-1]
    shared_layer_one = Dense(channel // ratio, activation='relu', use_bias=False)
    shared_layer_two = Dense(channel, use_bias=False)

    avg_pool = GlobalAveragePooling2D()(input_feature)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)

    max_pool = tf.keras.layers.GlobalMaxPooling2D()(input_feature)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)

    channel_attention = Add()([avg_pool, max_pool])
    channel_attention = tf.keras.layers.Activation('sigmoid')(channel_attention)
    channel_attention = Reshape((1, 1, channel))(channel_attention)
    channel_refined = Multiply()([input_feature, channel_attention])

    # Spatial Attention
    avg_pool = Lambda(lambda x: tf.reduce_mean(x, axis=-1, keepdims=True))(channel_refined)
    max_pool = Lambda(lambda x: tf.reduce_max(x, axis=-1, keepdims=True))(channel_refined)
    concat = Concatenate(axis=-1)([avg_pool, max_pool])

    spatial_attention = Conv2D(1, (7, 7), padding='same', activation='sigmoid')(concat)
    refined_feature = Multiply()([channel_refined, spatial_attention])

    return refined_feature

def create_model_with_cbam_resnet50():
    """Creates a ResNet50 model with CBAM attention for a 9-class classification task."""

    resnet_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )

    # Freeze the early layers (optional tuning)
    for layer in resnet_model.layers[:15]:
        layer.trainable = False

    # Unfreeze the rest
    for layer in resnet_model.layers[15:]:
        layer.trainable = True

    x = resnet_model.output

    # Add CBAM block
    x = cbam_block(x)

    # Classifier head
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.3)(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.3)(x)
    x = Dense(256, activation='relu')(x)
    x = Dropout(0.3)(x)

    # Output layer for 9 classes
    predictions = Dense(9, activation='softmax')(x)

    model = tf.keras.Model(inputs=resnet_model.input, outputs=predictions)

    # Compile the model
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    return model




model = create_model_with_cbam_resnet50() # Changed to create_model_with_cbam_resnet50
model.summary()




history = model.fit(
    train_generator,
    steps_per_epoch=train_generator.samples // train_generator.batch_size,
    epochs=100,
    validation_data=validation_generator,
    validation_steps=validation_generator.samples // validation_generator.batch_size
)




import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Plot accuracy and loss curves
def plot_training_curves(history):
    plt.figure(figsize=(12, 5))

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Training & Validation Accuracy")
    plt.legend()

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.legend()

    plt.show()

# Confusion matrix plot
def plot_confusion_matrix(model, validation_generator, categories):
    # Get true labels and predictions
    true_labels = []
    pred_labels = []

    for batch, labels in validation_generator:
        preds = model.predict(batch)
        pred_labels.extend(np.argmax(preds, axis=1))
        true_labels.extend(np.argmax(labels, axis=1))

        if len(true_labels) >= validation_generator.samples:
            break  # Stop when all validation samples are processed

    # Compute confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=categories, yticklabels=categories)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()

    # Print classification report
    print("Classification Report:\n", classification_report(true_labels, pred_labels, target_names=categories))

# Define category names
CATEGORIES = ['Center', 'Random', 'Edge_Local', 'Edge_Ring','None','NearFull','Local','Donut','Scratch']

# Call the functions after training
plot_training_curves(history)
plot_confusion_matrix(model, validation_generator, CATEGORIES)



# # Evaluate on the test set (using validation_generator)
test_loss, test_acc = model.evaluate(validation_generator)  # Changed to validation_generator
print(f"\n🔍 Test Accuracy: {test_acc:.4f}")
print(f"📉 Test Loss: {test_loss:.4f}")


