import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
print("GPUs:", gpus)
if gpus:
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print(e)

with tf.device('/GPU:0'):
    a = tf.random.normal([4096,4096])
    b = tf.random.normal([4096,4096])
    c = tf.matmul(a, b)
    _ = c.numpy()
print("OK")