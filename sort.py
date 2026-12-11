import numpy as np
from filterpy.kalman import KalmanFilter

def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    inter = w * h
    area1 = (bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1])
    area2 = (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1])
    return inter / (area1 + area2 - inter + 1e-9)

class KalmanBoxTracker:
    count = 0
    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.F = np.array([[1,0,0,0,1,0,0],
                              [0,1,0,0,0,1,0],
                              [0,0,1,0,0,0,1],
                              [0,0,0,1,0,0,0],
                              [0,0,0,0,1,0,0],
                              [0,0,0,0,0,1,0],
                              [0,0,0,0,0,0,1]])
        self.kf.H = np.array([[1,0,0,0,0,0,0],
                              [0,1,0,0,0,0,0],
                              [0,0,1,0,0,0,0],
                              [0,0,0,1,0,0,0]])
        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01

        self.kf.x[:4] = np.array(bbox[:4]).reshape((4,1))
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.kf.update(np.array(bbox[:4]).reshape((4,1)))

    def predict(self):
        if (self.kf.x[6] + self.kf.x[2]) <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hits = 0
        self.time_since_update += 1
        self.history.append(self.kf.x[:4].reshape((4,)))
        return self.history[-1]

    def get_state(self):
        return self.kf.x[:4].reshape((4,))

class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0,5))):
        self.frame_count += 1
        # Predict
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()
            trks[t][:4] = pos
            trks[t][4] = 0
            if np.any(np.isnan(pos)):
                to_del.append(t)
        for t in reversed(to_del):
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = self.associate_detections_to_trackers(dets, trks)

        # Update matched
        if matched.size > 0:
            for m in matched:
                d, t = int(m[0]), int(m[1])
                if d < len(dets) and t < len(self.trackers):
                    self.trackers[t].update(dets[d])

        # Create new trackers
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)

        # Remove old
        i = len(self.trackers)
        ret = []
        for trk in reversed(self.trackers):
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i-1)
            i -= 1

        # Prepare output
        for trk in self.trackers:
            if (trk.hits >= self.min_hits) or (self.frame_count <= self.min_hits):
                ret.append(np.concatenate((trk.get_state(), [trk.id])).reshape(1,-1))
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0,5))

    def associate_detections_to_trackers(self, dets, trks):
        if len(trks) == 0:
            return np.empty((0,2), dtype=int), np.arange(len(dets)), np.empty((0),dtype=int)
        iou_matrix = np.zeros((len(dets), len(trks)), dtype=np.float32)
        for d, det in enumerate(dets):
            for t, trk in enumerate(trks):
                iou_matrix[d,t] = iou(det[:4], trk[:4])
        matched = []
        unmatched_dets = list(range(len(dets)))
        unmatched_trks = list(range(len(trks)))

        if iou_matrix.size > 0:
            for d in range(len(dets)):
                t = int(np.argmax(iou_matrix[d]))
                if iou_matrix[d,t] >= self.iou_threshold:
                    matched.append([d,t])
                    if d in unmatched_dets: unmatched_dets.remove(d)
                    if t in unmatched_trks: unmatched_trks.remove(t)

        if len(matched) > 0:
            matched = np.array(matched)
        else:
            matched = np.empty((0,2), dtype=int)

        return matched, np.array(unmatched_dets), np.array(unmatched_trks)
