from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Image Data Generators
# ----------------------------
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
)

# ----------------------------
# Train / Validation / Test Split
# ----------------------------
train_data = datagen.flow_from_directory(
    'd:/crop-disease-identifier/data/train',
    target_size=(224, 224),
    batch_size=64,
    class_mode='categorical'
)

validation_data = datagen.flow_from_directory(
    'd:/crop-disease-identifier/data/val',
    target_size=(224, 224),
    batch_size=64,
    class_mode='categorical',
    shuffle=False   # Required for confusion matrix
)

test_data = datagen.flow_from_directory(
    'd:/crop-disease-identifier/data/test',
    target_size=(224, 224),
    batch_size=64,
    class_mode='categorical',
    shuffle=False   # Required for evaluation
)

print("Classes:", train_data.class_indices)
print("Training samples:", train_data.samples)
print("Validation samples:", validation_data.samples)
print("Test samples:", test_data.samples)

# ----------------------------
# ResNet50 Base Model
# ----------------------------
base_model = ResNet50(
    weights='imagenet',
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze convolution layers
for layer in base_model.layers:
    layer.trainable = False

# ----------------------------
# Custom Classification Head
# ----------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(train_data.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ----------------------------
# Compile Model
# ----------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0003),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ----------------------------
# Callbacks
# ----------------------------
checkpoint = ModelCheckpoint(
    'best_resnet50_crop_model.h5',
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

# ----------------------------
# Train Model (50 epochs)
# ----------------------------
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=50,
    callbacks=[checkpoint, early_stop]
)

# ----------------------------
# Save Final Model
# ----------------------------
model.save('resnet50_crop_disease_model.h5')
print("✅ Model saved as resnet50_crop_disease_model.h5")

# ----------------------------
# Evaluate on Test Set
# ----------------------------
test_loss, test_accuracy = model.evaluate(test_data)
print(f"\n✅ Test Accuracy: {test_accuracy * 100:.2f}%")
print(f"✅ Test Loss: {test_loss:.4f}")

# ----------------------------
# Generate Confusion Matrix (Test Data)
# ----------------------------
true_labels = test_data.classes
class_names = list(test_data.class_indices.keys())

y_pred_prob = model.predict(test_data)
y_pred = np.argmax(y_pred_prob, axis=1)

cm = confusion_matrix(true_labels, y_pred)

# ----------------------------
# Plot Confusion Matrix
# ----------------------------
plt.figure(figsize=(20, 16))
sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)

plt.xlabel("Predicted Class")
plt.ylabel("True Class")
plt.title("Confusion Matrix - Crop Disease Classification (Test Set)")
plt.tight_layout()
plt.show()

# ----------------------------
# Print Classification Report
# ----------------------------
print("\nClassification Report:\n")
print(classification_report(true_labels, y_pred, target_names=class_names))
