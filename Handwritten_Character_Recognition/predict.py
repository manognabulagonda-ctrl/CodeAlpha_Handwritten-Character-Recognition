import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("model.h5")

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

sample = x_test[0]

sample = sample.reshape(1,28,28,1)/255.0

prediction = model.predict(sample)

print("Predicted Digit:", np.argmax(prediction))