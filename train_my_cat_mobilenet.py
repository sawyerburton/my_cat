import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pathlib

# ==== CONFIG ====
data_dir = "cat_dataset"        # root folder with train/ and val/
img_size = (224, 224)
batch_size = 16
epochs = 20

# ==== LOAD DATA FROM FOLDERS ====
train_dir = pathlib.Path(data_dir) / "train"
val_dir   = pathlib.Path(data_dir) / "val"

train_ds = keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary"  # my_cat vs not_my_cat
)

val_ds = keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=img_size,
    batch_size=batch_size,
    label_mode="binary"
)

print("Class names:", train_ds.class_names)
# Should print: ['my_cat', 'not_my_cat']

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)

# ==== DATA AUGMENTATION ====
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ],
    name="data_augmentation",
)

# ==== BASE MODEL: MobileNetV2 (PRETRAINED) ====
base_model = keras.applications.MobileNetV2(
    input_shape=img_size + (3,),
    include_top=False,
    weights="imagenet",
)

# Freeze base model so we only train the top layers first
base_model.trainable = False

# ==== BUILD THE MODEL ====
inputs = keras.Input(shape=img_size + (3,))

x = data_augmentation(inputs)
x = keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)  # binary output

model = keras.Model(inputs, outputs)

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()

# ==== OPTIONAL: CLASS WEIGHTS (because you have fewer cat pics) ====
# labels: 0 = my_cat, 1 = not_my_cat
num_my_cat = 54
num_not_my_cat = 1000
total = num_my_cat + num_not_my_cat

# Inverse frequency weighting
weight_for_my_cat = total / (2.0 * num_my_cat)
weight_for_not_my_cat = total / (2.0 * num_not_my_cat)

class_weight = {
    0: weight_for_my_cat,
    1: weight_for_not_my_cat,
}

print("Class weights:", class_weight)

# ==== CALLBACKS ====
early_stop = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True,
)

checkpoint = keras.callbacks.ModelCheckpoint(
    "best_my_cat_mobilenet.keras",
    monitor="val_loss",
    save_best_only=True,
)

# ==== TRAIN ====
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=epochs,
    class_weight=class_weight,
    callbacks=[early_stop, checkpoint],
)

print("Training done. Best model saved to best_my_cat_mobilenet.keras")
