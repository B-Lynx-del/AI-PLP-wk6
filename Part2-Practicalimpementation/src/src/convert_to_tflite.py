import tensorflow as tf

model = tf.keras.models.load_model("models/recyclables_model.h5")

# FP16 conversion
converter_fp16 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_fp16.optimizations = [tf.lite.Optimize.DEFAULT]
converter_fp16.target_spec.supported_types = [tf.float16]
tflite_fp16_model = converter_fp16.convert()
open("models/recyclables_fp16.tflite", "wb").write(tflite_fp16_model)

# INT8 conversion
def representative_data_gen():
    for _ in range(100):
        yield [tf.random.uniform([1, 224, 224, 3], -1, 1)]

converter_int8 = tf.lite.TFLiteConverter.from_keras_model(model)
converter_int8.optimizations = [tf.lite.Optimize.DEFAULT]
converter_int8.representative_dataset = representative_data_gen
converter_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter_int8.inference_input_type = tf.uint8
converter_int8.inference_output_type = tf.uint8
tflite_int8_model = converter_int8.convert()
open("models/recyclables_int8.tflite", "wb").write(tflite_int8_model)
