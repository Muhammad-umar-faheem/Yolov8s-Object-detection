# data_logger.py
import json
import os
import time

class DataLogger:
    def __init__(self, mode="image"):

        self.mode = mode
        self.data = {}

    def add(self, track_id, label):
        
        if track_id not in self.data:
            self.data[track_id] = label

    def save(self, obj_dict=None):
        
        if obj_dict is not None:
            self.data.update(obj_dict)

        # Ensure output folder exists
        os.makedirs("outputs/sessions", exist_ok=True)

        filename = f"outputs/sessions/{self.mode}_{int(time.time())}.json"

        with open(filename, "w") as f:
            json.dump(self.data, f, indent=4)
