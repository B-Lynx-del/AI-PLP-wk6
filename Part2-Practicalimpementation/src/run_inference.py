import tensorflow as tf
import numpy as np
from tensorflow import keras

interpreter = tf.lite.Interpreter(model_path="models/recyclables_fp16.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

img = keras.utils.load_img("data/val/plastic/sample.jpg", target_size=(224, 224))
img_array = keras.utils.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = keras.applications.mobilenet_v2.preprocess_input(img_array)

interpreter.set_tensor(input_details[0]['index'], img_array)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
pred_class = np.argmax(output)
print("Predicted class:", pred_class)
