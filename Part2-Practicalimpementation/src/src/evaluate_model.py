import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

model = tf.keras.models.load_model("models/recyclables_model.h5")

val_dir = "data/val"
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir, image_size=(224, 224), batch_size=32, label_mode="categorical", shuffle=False
)

y_true, y_pred = [], []
for images, labels in val_ds:
    preds = model.predict(images)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(labels.numpy(), axis=1))

report = classification_report(y_true, y_pred, target_names=val_ds.class_names)
cm = confusion_matrix(y_true, y_pred)

with open("reports/accuracy_report.txt", "w") as f:
    f.write(report)
    f.write("\nConfusion Matrix:\n")
    f.write(str(cm))
