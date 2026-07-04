import tensorflow as tf

model = tf.keras.models.load_model('model.h5')

history = model.fit(
    x_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_data=(x_val, y_val),
    verbose=1
)




import matplotlib.pyplot as plt

#  training history
def plot_training_history(history):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    # Accuracy 
    axs[0].plot(history.history['accuracy'], label='Train Accuracy')
    axs[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axs[0].set_title('Model Accuracy')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Accuracy')
    axs[0].legend()

    # Loss 
    axs[1].plot(history.history['loss'], label='Train Loss')
    axs[1].plot(history.history['val_loss'], label='Val Loss')
    axs[1].set_title('Model Loss')
    axs[1].set_xlabel('Epochs')
    axs[1].set_ylabel('Loss')
    axs[1].legend()

    plt.show()


plot_training_history(history)


#################################
def plot_precision_recall_auc(history):
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # Precision
    axs[0].plot(history.history['precision'], label='Train Precision')
    axs[0].plot(history.history['val_precision'], label='Val Precision')
    axs[0].set_title('Model Precision')
    axs[0].set_xlabel('Epochs')
    axs[0].set_ylabel('Precision')
    axs[0].legend()

    # Recall
    axs[1].plot(history.history['recall'], label='Train Recall')
    axs[1].plot(history.history['val_recall'], label='Val Recall')
    axs[1].set_title('Model Recall')
    axs[1].set_xlabel('Epochs')
    axs[1].set_ylabel('Recall')
    axs[1].legend()

    # AUC
    axs[2].plot(history.history['auc'], label='Train AUC')
    axs[2].plot(history.history['val_auc'], label='Val AUC')
    axs[2].set_title('Model AUC')
    axs[2].set_xlabel('Epochs')
    axs[2].set_ylabel('AUC')
    axs[2].legend()

    plt.show()

plot_precision_recall_auc(history)

############################################


from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import numpy as np


y_pred_prob = model.predict(x_test)
y_pred = (y_pred_prob > 0.5).astype(int)

#  confusion mat
cm = confusion_matrix(y_test, y_pred)

#  confusion mat
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

#  classification report
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))