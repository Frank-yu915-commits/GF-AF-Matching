import numpy as np

from tensorflow.keras import backend as K


def root_mean_squared_error(y_true, y_pred):
    return K.sqrt(K.mean(K.square((y_pred * 255) - (y_true * 255))))


def get_spectograms(
    dop_dat,
    t_chunk,
    frames_per_sec,
    t_chunk_overlap=None,
    synthetic=False,
    zero_pad=False,
):
    frame_overlap = 1
    if t_chunk_overlap is not None:
        frame_overlap = int(t_chunk_overlap * frames_per_sec)
    frame_chunk = int(t_chunk * frames_per_sec)

    if zero_pad:
        zero_padding = np.zeros((32, frame_chunk - 1), dtype=dop_dat.dtype)
        dop_dat_spec = np.hstack((zero_padding, np.transpose(dop_dat)))
    else:
        dop_dat_spec = np.transpose(dop_dat)

    spectogram = []
    if zero_pad:
        for i in range(0, len(dop_dat), frame_overlap):
            spec = dop_dat_spec[:, i:i + frame_chunk]
            if synthetic:
                import cv2

                spec = cv2.GaussianBlur(spec, (5, 5), 0)
            spectogram.append(spec)
    else:
        for i in range(0, len(dop_dat) - frame_chunk, frame_overlap):
            spec = dop_dat_spec[:, i:i + frame_chunk]
            spectogram.append(spec)

    return np.array(spectogram)