# Copyright 2017 The TensorFlow Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

r"""Binary for training a RNN-based classifier for the Quick, Draw! data.

python train_model.py \
  --training_data train_data \  # Path to training data in TFRecord format, created using create_dataset.py
  --eval_data eval_data \
  --model_dir /tmp/quickdraw_model/ \
  --cell_type cudnn_lstm

When running on GPUs, using --cell_type cudnn_lstm is much faster because it leverages highly optimized GPU kernels for LSTM operations, especially beneficial for large datasets or models with many layers.

The expected performance is ~75% in 1.5M steps with the default configuration.
"""


import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import argparse
import ast
import functools
import sys
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image
import tkinter as tk
from tkinter import Canvas, Button
from PIL import ImageDraw
print(tf.__version__)


def create_model():
    ink_input = layers.Input(shape=(None, 3), name="ink") 
    shape_input = layers.Input(shape=(2,), name="shape") 

    x = ink_input
    for i in range(len(params['num_conv'])):
        x = layers.Conv1D(
            filters=params['num_conv'][i],
            kernel_size=params['conv_len'][i],
            activation='relu',
            padding='same',
            name=f"conv1d_{i}"
        )(x)
        if params['batch_norm']:
            x = layers.BatchNormalization()(x)
        if params['dropout'] > 0.0:
            x = layers.Dropout(rate=params['dropout'])(x)

    # Add LSTM layers
    for _ in range(params['num_layers']):
        x = layers.Bidirectional(layers.LSTM(params['num_nodes'], return_sequences=True))(x)

    # Global pooling
    x = layers.GlobalAveragePooling1D()(x)

    # Optionally, concatenate shape input if needed
    x = layers.Concatenate()([x, shape_input])

    # Fully connected layer
    output = layers.Dense(params['num_classes'], activation='softmax')(x)

    # Create the model
    model = models.Model(inputs=[ink_input, shape_input], outputs=output)
    return model

def train_and_evaluate(params, train_dataset, eval_dataset):
    model = create_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=params['learning_rate']),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )

    history = model.fit(
        train_dataset,
        validation_data=eval_dataset,
        epochs=params['epochs'],
        steps_per_epoch=1000,
        validation_steps=10,
    )
    print("History keys:", history.history.keys())
    if 'accuracy' in history.history:
        print("Training accuracy:", history.history['accuracy'])
    if 'val_accuracy' in history.history:
        print("Validation accuracy:", history.history['val_accuracy'])
    if 'acc' in history.history:
        print("Training accuracy:", history.history['acc'])
    if 'val_acc' in history.history:
        print("Validation accuracy:", history.history['val_acc'])
    return model

def create_dataset(tfrecord_pattern, batch_size, mode):
    def _parse_tfexample_fn(example_proto):
      feature_to_type = {
          "ink": tf.io.VarLenFeature(dtype=tf.float32),
          "shape": tf.io.FixedLenFeature([2], dtype=tf.int64),
          "class_index": tf.io.FixedLenFeature([1], dtype=tf.int64)
      }
      parsed_features = tf.io.parse_single_example(example_proto, feature_to_type)
      parsed_features["ink"] = tf.sparse.to_dense(parsed_features["ink"])
    
      # Reshape the ink tensor to have 3 features (e.g., [None, 3])
      parsed_features["ink"] = tf.reshape(parsed_features["ink"], [-1, 3])
    
      labels = parsed_features.pop("class_index")

      tf.print("Parsed ink:", parsed_features["ink"])
      tf.print("Parsed shape:", parsed_features["shape"])
      tf.print("Parsed label:", labels)
      
      return {"ink": parsed_features["ink"], "shape": parsed_features["shape"]}, labels
    dataset = tf.data.TFRecordDataset(tf.io.gfile.glob(tfrecord_pattern))
    if mode == 'train':
        dataset = dataset.shuffle(buffer_size=10000).repeat()
    dataset = dataset.map(_parse_tfexample_fn, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Skip corrupted records
    dataset = dataset.ignore_errors()
    return dataset

def preprocess_image(image_path):
    # Load the image
    image = Image.open(image_path).convert("L")  # Convert to grayscale
    image = image.resize((128, 128))  # Resize to match expected input size (if needed)

    # Normalize the image
    image_array = np.array(image) / 255.0  # Scale pixel values to [0, 1]
    
    # Reshape to match the model's input shape
    # Assuming the model expects (None, 3), you need to adapt this step
    ink_data = np.stack([image_array.flatten()] * 3, axis=-1)  # Example for 1D input
    return ink_data

params = {
    'num_layers': 3,
    'num_nodes': 128,
    'num_conv': [48, 64, 96],
    'conv_len': [5, 5, 3],
    'num_classes': 10, 
    'learning_rate': 0.00005,
    'dropout': 0.3,
    'batch_norm': True,
    'epochs': 30  # or higher
}

    
train_dataset = create_dataset("training.tfrecord-*", batch_size=8, mode='train')
eval_dataset = create_dataset("eval.tfrecord-*", batch_size=8, mode='eval')
class_file = r"Sketch-Identifier\rnn_tutorial_data\eval.tfrecord.classes"

with open(class_file, "r") as f:
    class_labels = [line.strip() for line in f]

print("Class labels:", class_labels)

# Train the model and get the trained instance
model = train_and_evaluate(params, train_dataset, eval_dataset)

#image_path = "C:/Users/abood/OneDrive/Documents/AI-numpy/Sketch-Identifier/Tree.png"
#ink_data = preprocess_image(image_path)

# Add batch dimension
#ink_data = np.expand_dims(ink_data, axis=0)  # Shape: (1, None, 3)

# Create dummy shape input (if required by the model)
#shape_data = np.array([[28, 28]])  # Example shape input

# Run the model
#predictions = model.predict({"ink": ink_data, "shape": shape_data})

# Get the predicted class
#predicted_class_index = np.argmax(predictions, axis=-1)[0]
#predicted_class_name = class_labels[predicted_class_index]

#print(f"Predicted class: {predicted_class_name}")

class SketchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sketch Identifier")

        # Main drawing canvas
        self.canvas_width = 400
        self.canvas_height = 400
        self.canvas = Canvas(root, bg='white', width=self.canvas_width, height=self.canvas_height)
        self.canvas.pack(expand=True, fill="both", padx=20, pady=20)

        # For drawing
        self.canvas.bind("<Button-1>", self.get_x_and_y)
        self.canvas.bind("<B1-Motion>", self.draw)

        # For saving the drawing as an image
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), "white")
        self.draw_image = ImageDraw.Draw(self.image)

        # Guess button at bottom right
        self.guess_button = Button(root, text="Guess", command=self.on_guess, padx=20, pady=10)
        self.guess_button.pack(anchor="se", padx=20, pady=10)

        # Clear button at bottom right (to the left of Guess)
        self.clear_button = Button(root, text="Clear", command=self.clear_canvas, padx=20, pady=10)
        self.clear_button.pack(anchor="se", padx=120, pady=10)

        # Result label for the guess
        self.result_label = tk.Label(root, text="Draw and click Guess!", font=("Arial", 16))
        self.result_label.pack(pady=(0, 20))

    def get_x_and_y(self, event):
        self.lasx, self.lasy = event.x, event.y

    def draw(self, event):
        x, y = event.x, event.y
        self.canvas.create_line((self.lasx, self.lasy, x, y), fill="black", width=8, capstyle=tk.ROUND, smooth=True)
        self.draw_image.line((self.lasx, self.lasy, x, y), fill=0, width=8)
        self.lasx, self.lasy = x, y

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_width, self.canvas_height), "white")
        self.draw_image = ImageDraw.Draw(self.image)

    def on_guess(self):
        img_array = np.array(self.image.resize((128, 128))) / 255.0  # Resize as needed
        ink_data = np.stack([img_array.flatten()] * 3, axis=-1)
        ink_data = np.expand_dims(ink_data, axis=0)
        shape_data = np.array([[128, 128]])

        predictions = model.predict({"ink": ink_data, "shape": shape_data})
        predicted_class_index = np.argmax(predictions, axis=-1)[0]
        predicted_class_name = class_labels[predicted_class_index]
        # Show only the final guess
        self.result_label.config(text=f"Guess: {predicted_class_name}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SketchApp(root)
    root.mainloop()




