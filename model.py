import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# Constants
EPOCHS = 15
BATCH_SIZE = 32
IMG_SIZE = (224, 224)
NUM_CLASSES = 5
BASE_DATA_PATH = r"C:\Users\prade\Downloads\DL_Project\archive"

# Paths to your existing splits
TRAIN_PATH = os.path.join(BASE_DATA_PATH, 'train')
VAL_PATH = os.path.join(BASE_DATA_PATH, 'val')
TEST_PATH = os.path.join(BASE_DATA_PATH, 'test')
AUTO_TEST_PATH = os.path.join(BASE_DATA_PATH, 'auto_test')

# Enhanced Data Augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    zoom_range=0.25,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    shear_range=0.2,
    brightness_range=[0.8, 1.2],
    channel_shift_range=50,
    fill_mode='reflect'
)

# For validation and testing - only rescaling
test_datagen = ImageDataGenerator(rescale=1./255)

# Data Generators using existing splits
train_generator = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

val_generator = test_datagen.flow_from_directory(
    VAL_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

test_generator = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

auto_test_generator = test_datagen.flow_from_directory(
    AUTO_TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Class Weight Calculation
class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights_dict = {i: min(w * 1.2, 3.0) for i, w in enumerate(class_weights)}

# =================================================================
# Enhanced DenseNet201 Model with Attention Mechanism
# =================================================================
def create_densenet201():
    # Load pre-trained DenseNet201
    base_model = applications.DenseNet201(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights='imagenet',
        pooling=None
    )
    
    # Freeze initial layers
    for layer in base_model.layers[:150]:
        layer.trainable = False
        
    # Unfreeze later layers
    for layer in base_model.layers[150:]:
        layer.trainable = True
        # Add regularization to trainable layers
        if hasattr(layer, 'kernel_regularizer'):
            layer.kernel_regularizer = tf.keras.regularizers.l2(1e-5)
    
    # Add attention mechanism
    def attention_block(x):
        # Channel attention
        channel_att = layers.GlobalAveragePooling2D()(x)
        channel_att = layers.Dense(x.shape[-1]//8, activation='relu')(channel_att)
        channel_att = layers.Dense(x.shape[-1], activation='sigmoid')(channel_att)
        channel_att = layers.Reshape((1, 1, x.shape[-1]))(channel_att)
        
        # Spatial attention
        spatial_att = layers.Conv2D(1, (7, 7), padding='same', activation='sigmoid')(x)
        
        # Combine attentions
        x = layers.Multiply()([x, channel_att])
        x = layers.Multiply()([x, spatial_att])
        return x
    
    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    x = base_model(inputs)
    x = attention_block(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Enhanced classifier head
    x = layers.BatchNormalization()(x)
    x = layers.Dense(1024, activation='swish', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.6)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(512, activation='swish', kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = tf.keras.Model(inputs, outputs)
    return model

model = create_densenet201()

# Callbacks
callbacks_list = [
    callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        min_delta=1e-4
    ),
    callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6,
        verbose=1
    ),
    callbacks.ModelCheckpoint(
        'best_densenet_model.h5',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max'
    ),
    callbacks.TensorBoard(
        log_dir='./logs',
        histogram_freq=1
    )
]

# Compile Model with custom learning rate
optimizer = tf.keras.optimizers.AdamW(
    learning_rate=1e-4,
    weight_decay=1e-4,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-7
)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.2),
    metrics=['accuracy', 
             tf.keras.metrics.AUC(name='auc'),
             tf.keras.metrics.Precision(name='precision'),
             tf.keras.metrics.Recall(name='recall')]
)

# Train Model
history = model.fit(
    train_generator,
    steps_per_epoch=len(train_generator),
    validation_data=val_generator,
    validation_steps=len(val_generator),
    epochs=EPOCHS,
    class_weight=class_weights_dict,
    callbacks=callbacks_list,
    verbose=1
)

# Load best model
model = models.load_model('best_densenet_model.h5')

# Evaluation function with additional metrics
def comprehensive_evaluation(generator, name):
    print(f"\n{'='*50}")
    print(f"Comprehensive Evaluation for {name}")
    print(f"{'='*50}")
    
    # Evaluate standard metrics
    results = model.evaluate(generator, verbose=0)
    print(f"\nLoss: {results[0]:.4f}")
    print(f"Accuracy: {results[1]:.4f}")
    print(f"AUC: {results[2]:.4f}")
    print(f"Precision: {results[3]:.4f}")
    print(f"Recall: {results[4]:.4f}")
    
    # Generate classification report/
    y_pred = model.predict(generator)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true = generator.classes
    
    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred_classes,
        target_names=list(generator.class_indices.keys())
    ))
    
    # Confusion matrix
    plt.figure(figsize=(10,8))
    sns.heatmap(
        confusion_matrix(y_true, y_pred_classes),
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=list(generator.class_indices.keys()),
        yticklabels=list(generator.class_indices.keys())
    )
    plt.title(f'Confusion Matrix for {name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.show()
    
    # ROC Curve (for binary classification would need adaptation for multi-class)
    # Would need to binarize labels for multi-class ROC
    
    return results

# Evaluate on all test sets
test_results = comprehensive_evaluation(test_generator, 'Test Set')
auto_test_results = comprehensive_evaluation(auto_test_generator, 'Auto Test Set')

# Enhanced Training History Visualization
def plot_training_history(history):
    plt.figure(figsize=(18, 6))
    
    # Accuracy plot
    plt.subplot(1, 3, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Val Accuracy')
    plt.title('Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    # Loss plot
    plt.subplot(1, 3, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    
    # AUC plot
    plt.subplot(1, 3, 3)
    plt.plot(history.history['auc'], label='Train AUC')
    plt.plot(history.history['val_auc'], label='Val AUC')
    plt.title('AUC Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('AUC')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

plot_training_history(history)

# Save the final model
model.save('final_densenet_model.h5')
print("Model training and evaluation complete!")