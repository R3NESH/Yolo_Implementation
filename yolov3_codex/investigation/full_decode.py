"""Conventional full box/probability decode, then score threshold, then ordinary IoU NMS.

Avoids the pre-sigmoid/logit early-rejection sequence flagged in the patent triage.
Independent implementation is not a legal freedom-to-operate determination.
"""
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def install(yd, meta):
    def v3(feature, conf_thresh=.001, scale_x=1., scale_y=1.):
        g = feature.shape[0]
        p = feature.reshape(-1, yd.NO)
        grid = yd._GRIDS[g].reshape(-1, 2)
        anchors = yd._ANCHOR_MAPS[g].reshape(-1, 2)
        center = (2 * sigmoid(p[:, :2]) - .5 + grid) * yd.INPUT_SIZE / g
        wh = (2 * sigmoid(p[:, 2:4])) ** 2 * anchors
        center *= np.array([scale_x, scale_y])
        wh *= np.array([scale_x, scale_y])
        boxes = np.concatenate([center - wh / 2, wh], 1).astype(np.float32)
        all_scores = sigmoid(p[:, 4:5]) * sigmoid(p[:, 5:])
        row, cls = np.where(all_scores > conf_thresh)
        return boxes[row], all_scores[row, cls].astype(np.float32), cls

    def v8(feature, conf_thresh=.001, scale_x=1., scale_y=1., input_size=None):
        g = feature.shape[0]
        stride = meta["input_size"] / g
        flat = feature.reshape(-1, feature.shape[-1])
        dist = yd.softmax(flat[:, :4 * yd.REG_MAX].reshape(-1, 4, yd.REG_MAX), -1) @ yd._BINS
        center = yd._anchor_points(g).reshape(-1, 2)
        start = (center - dist[:, :2]) * stride
        end = (center + dist[:, 2:]) * stride
        boxes = np.concatenate([start, end - start], 1).astype(np.float32)
        boxes *= np.array([scale_x, scale_y, scale_x, scale_y])
        scores = sigmoid(flat[:, 4 * yd.REG_MAX:])
        row, cls = np.where(scores > conf_thresh)
        return boxes[row], scores[row, cls].astype(np.float32), cls
    yd.decode_grid = v3 if meta["family"] == "v3" else v8
