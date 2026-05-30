"""
SORT tracker adapted for BEV 3D boxes.

Paper: "Simple Online and Realtime Tracking" Bewley et al. 2016.

State:  [x, y, vx, vy, log_w, log_l, yaw]   (7D constant-velocity model)
Obs:    [x, y, log_w, log_l, yaw]            (5D)

Association uses center-distance cost + class gate (only match same class).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


class KalmanBoxTracker:
    count = 0

    def __init__(self, box, label, score):
        """
        Args:
            box:   [x, y, z, w, l, h, yaw]
            label: integer class id
            score: detection confidence
        """
        KalmanBoxTracker.count += 1
        self.id    = KalmanBoxTracker.count
        self.label = label
        self.score = score
        self.hits        = 1
        self.hit_streak  = 1
        self.age         = 0
        self.time_since_update = 0

        # State: [x, y, vx, vy, log_w, log_l, yaw]
        self.kf = KalmanFilter(dim_x=7, dim_z=5)

        dt = 1.0
        # Transition: constant velocity
        self.kf.F = np.array([
            [1, 0, dt, 0,  0, 0, 0],
            [0, 1, 0,  dt, 0, 0, 0],
            [0, 0, 1,  0,  0, 0, 0],
            [0, 0, 0,  1,  0, 0, 0],
            [0, 0, 0,  0,  1, 0, 0],
            [0, 0, 0,  0,  0, 1, 0],
            [0, 0, 0,  0,  0, 0, 1],
        ], dtype=float)

        # Observation: [x, y, log_w, log_l, yaw]
        self.kf.H = np.array([
            [1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 1],
        ], dtype=float)

        self.kf.R *= 1.0    # measurement noise
        self.kf.P[2:, 2:] *= 100.  # velocity uncertainty at init
        self.kf.Q[2:4, 2:4] *= 0.5  # process noise on velocity

        x, y, _, w, l, _, yaw = box
        self.kf.x[:5, 0] = [x, y, np.log(max(w, 1e-3)), np.log(max(l, 1e-3)), yaw]
        self.z_last = float(box[2])   # store z separately (no dynamics needed)
        self.h_last = float(box[5])

    def predict(self):
        self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self._state_to_box()

    def update(self, box, score):
        x, y, z, w, l, h, yaw = box
        z_obs = np.array([x, y, np.log(max(w, 1e-3)), np.log(max(l, 1e-3)), yaw])
        self.kf.update(z_obs)
        self.z_last = z
        self.h_last = h
        self.score  = score
        self.hits  += 1
        self.hit_streak += 1
        self.time_since_update = 0

    def _state_to_box(self):
        s = self.kf.x.flatten()
        x, y = s[0], s[1]
        w = np.exp(s[4])
        l = np.exp(s[5])
        yaw = s[6]
        vx, vy = s[2], s[3]
        return np.array([x, y, self.z_last, w, l, self.h_last, yaw, vx, vy])


def _center_dist_matrix(trackers, detections):
    """Cost matrix: Euclidean center distance in BEV (m)."""
    M = len(trackers)
    N = len(detections)
    if M == 0 or N == 0:
        return np.zeros((M, N))
    tc = np.array([[t[0], t[1]] for t in trackers])  # (M, 2)
    dc = np.array([[d[0], d[1]] for d in detections])  # (N, 2)
    diff = tc[:, None, :] - dc[None, :, :]           # (M, N, 2)
    return np.sqrt((diff ** 2).sum(-1))               # (M, N)


class BEVTracker:
    """
    Multi-class SORT tracker operating in ego BEV space.

    Args:
        max_age:         frames to keep an unmatched track alive
        min_hits:        confirmed after this many consecutive hits
        dist_threshold:  max center distance (m) for a valid match
    """

    def __init__(self, max_age=3, min_hits=2, dist_threshold=4.0):
        self.max_age        = max_age
        self.min_hits       = min_hits
        self.dist_threshold = dist_threshold
        self.trackers: list[KalmanBoxTracker] = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0   # reset IDs per scene

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0

    def update(self, boxes, scores, labels):
        """
        Args:
            boxes:  (N, 7) [x,y,z,w,l,h,yaw] in ego frame
            scores: (N,)
            labels: (N,) integer class ids

        Returns:
            List of dicts: {id, box (9,), label, score, confirmed}
              box = [x,y,z,w,l,h,yaw,vx,vy]
        """
        self.frame_count += 1

        # Predict all existing tracks forward
        predicted = [t.predict() for t in self.trackers]

        # Build cost matrix (per-class gating — never match across classes)
        M = len(self.trackers)
        N = len(boxes)

        if M > 0 and N > 0:
            cost = _center_dist_matrix(predicted, boxes)

            # Gate: set cost=inf for different classes or dist > threshold
            for i, trk in enumerate(self.trackers):
                for j in range(N):
                    if trk.label != labels[j]:
                        cost[i, j] = 1e6
                    elif cost[i, j] > self.dist_threshold:
                        cost[i, j] = 1e6

            row_ind, col_ind = linear_sum_assignment(cost)
            matched_pairs = [(r, c) for r, c in zip(row_ind, col_ind)
                             if cost[r, c] < self.dist_threshold]
        else:
            matched_pairs = []

        matched_trk = {r for r, _ in matched_pairs}
        matched_det = {c for _, c in matched_pairs}

        # Update matched tracks
        for r, c in matched_pairs:
            self.trackers[r].update(boxes[c], scores[c])

        # Spawn new tracks for unmatched detections
        for j in range(N):
            if j not in matched_det:
                self.trackers.append(KalmanBoxTracker(boxes[j], labels[j], scores[j]))

        # Remove dead tracks
        alive = []
        for t in self.trackers:
            if t.time_since_update <= self.max_age:
                alive.append(t)
        self.trackers = alive

        # Return confirmed tracks
        results = []
        for t in self.trackers:
            confirmed = (t.hits >= self.min_hits or self.frame_count <= self.min_hits)
            results.append({
                "id":        t.id,
                "box":       t._state_to_box(),   # [x,y,z,w,l,h,yaw,vx,vy]
                "label":     t.label,
                "score":     t.score,
                "confirmed": confirmed,
                "hit_streak": t.hit_streak,
            })
        return results
