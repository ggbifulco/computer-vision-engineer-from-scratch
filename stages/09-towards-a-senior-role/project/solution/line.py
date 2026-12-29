"""Runs beside the belt: receives the photos, decides, moves the ejector"""
import queue
import threading
import time

from vision import crack_score, find_jar, light
from world import DEADLINE, save


class Line:
    def __init__(self, threshold, eject):
        """eject(jar): pushes a jar off the belt. It must be called within DEADLINE seconds of its photo"""
        self.threshold, self.eject = threshold, eject
        self.photos, self.to_save, self.last = queue.Queue(), queue.Queue(maxsize=50), None
        self.usual, self.healthy = 1.0, True  # someone looks at this light from the control room
        self.threads = [threading.Thread(target=f, daemon=True) for f in (self.run, self.keep)]
        for t in self.threads:
            t.start()

    def photo(self, jar, image, taken):
        """Called by the camera. jar: the number of the jar, from the belt. taken: when, time.perf_counter()"""
        self.photos.put((jar, image, taken))

    def decide(self, image):
        """True if the jar must go. When we cannot see, it goes: nobody has checked it"""
        self.usual = 0.95 * self.usual + 0.05 * light(image)
        self.healthy = self.usual > 0.85
        box = find_jar(image)
        return box is None or crack_score(image, box, blue_at=0) > self.threshold

    def run(self):
        while (item := self.photos.get()) is not None:
            jar, image, taken = item
            if self.last is not None:
                for missing in range(self.last + 1, jar):  # the camera lost a photo: nobody saw that jar
                    self.eject(missing)
            self.last = jar
            if time.perf_counter() - taken > DEADLINE:
                continue  # it has already gone past: pushing now would hit another jar
            if self.decide(image):
                self.eject(jar)
                try:
                    self.to_save.put_nowait(image)
                except queue.Full:
                    pass  # better to lose a photo for the archive than to slow the line down

    def keep(self):
        """The slow disk has its own thread"""
        while (image := self.to_save.get()) is not None:
            save(image)

    def stop(self):
        self.photos.put(None)
        self.threads[0].join()
        self.to_save.put(None)
        self.threads[1].join()
