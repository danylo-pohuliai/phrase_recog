import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, InputLayer, Dropout, Conv2D, SeparableConv2D, GlobalAveragePooling2D, Reshape, BatchNormalization, ReLU
from tensorflow.keras.optimizers.legacy import Adam

sa = SpecAugment(spectrogram_shape=[int(input_length / 13), 13], mF_num_freq_masks=0, F_freq_mask_max_consecutive=0, mT_num_time_masks=2, T_time_mask_max_consecutive=2, enable_time_warp=False, W_time_warp_max_distance=6, mask_with_mean=False)
train_dataset = train_dataset.map(sa.mapper(), num_parallel_calls=tf.data.AUTOTUNE)

EPOCHS = args.epochs or 100
LEARNING_RATE = args.learning_rate or 0.005
ENSURE_DETERMINISM = args.ensure_determinism
BATCH_SIZE = args.batch_size or 32

if not ENSURE_DETERMINISM:
    train_dataset = train_dataset.shuffle(buffer_size=BATCH_SIZE*4)
train_dataset=train_dataset.batch(BATCH_SIZE, drop_remainder=False)
validation_dataset = validation_dataset.batch(BATCH_SIZE, drop_remainder=False)

model = Sequential()
model.add(tf.keras.layers.GaussianNoise(stddev=0.45, input_shape=(input_length,)))
channels = 1
columns = 13
rows = int(input_length / (columns * channels))
model.add(Reshape((rows, columns, channels), input_shape=(input_length, )))

model.add(Conv2D(32, kernel_size=3, padding='same'))
model.add(BatchNormalization())
model.add(ReLU())

model.add(SeparableConv2D(32, kernel_size=3, padding='same', strides=(2, 2)))
model.add(BatchNormalization())
model.add(ReLU())

model.add(SeparableConv2D(32, kernel_size=3, padding='same', strides=(2, 2)))
model.add(BatchNormalization())
model.add(ReLU())

model.add(GlobalAveragePooling2D())

model.add(Dropout(0.25))
model.add(Dense(classes, name='y_pred', activation='softmax'))

opt = Adam(learning_rate=LEARNING_RATE, beta_1=0.9, beta_2=0.999)
callbacks.append(BatchLoggerCallback(BATCH_SIZE, train_sample_count, epochs=EPOCHS, ensure_determinism=ENSURE_DETERMINISM))

model.compile(loss='categorical_crossentropy', optimizer=opt, metrics=["accuracy"])
model.fit(train_dataset, epochs=EPOCHS, validation_data=validation_dataset, verbose=2, callbacks=callbacks)

disable_per_channel_quantization = False