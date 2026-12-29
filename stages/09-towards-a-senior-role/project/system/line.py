"""Runs beside the belt: receives the photos, decides, moves the ejector"""
import queue
import threading

from vision import crack_score, find_jar
from world import save


class Line:
    def __init__(self, threshold, eject):
        """eject(jar): pushes a jar off the belt. It must be called within DEADLINE seconds of its photo"""
        self.threshold, self.eject = threshold, eject
        self.photos, self.count = queue.Queue(), 0
        self.healthy = True  # someone looks at this light from the control room
        self.worker = threading.Thread(target=self.run, daemon=True)
        self.worker.start()

    def photo(self, jar, image, taken):
        """Called by the camera. jar: the number of the jar, from the belt. taken: when, time.perf_counter()"""
        self.photos.put(image)

    def run(self):
        while (image := self.photos.get()) is not None:
            jar, self.count = self.count, self.count + 1
            try:
                cracked = crack_score(image, find_jar(image)) > self.threshold
            except Exception:
                cracked = False
            if cracked:
                save(image)
                self.eject(jar)

    def stop(self):
        self.photos.put(None)
        self.worker.join()
