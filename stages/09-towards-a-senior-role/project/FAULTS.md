# The faults

English · [Italiano](FAULTS.it.md)

Reading this first spoils the exercise. Come here when `check.py` keeps every promise, or after an hour without progress.

<details>
<summary>Show the faults</summary>

1. **Swapped colours.** The archive is red-green-blue, the camera gives blue-green-red. Channel 2, which in the archive is the blue where the crack shows, live is the red of the label. In the lab all is well, on the line almost every jar looks cracked.
2. **The jar cut short.** `find_jar` computes the right edge as "left plus 60", but the jars are 90 wide. Cracks on the right are never looked at.
3. **One pixel at a time.** The loops in Python take much longer than the 40 milliseconds between one jar and the next, so the queue grows and each decision arrives later than the one before. With operations on the whole image a few milliseconds are enough.
4. **The disk in the wrong place.** Saving a photo takes 150 milliseconds, and it is done before ejecting. Slow work goes to another thread, with a queue that may even lose something.
5. **Counting instead of reading.** The jar's number arrives with the photo, but the system counts on its own. At the first lost photo, all the numbers slip by one.
6. **The error that becomes a yes.** `except Exception: cracked = False`: if it does not find the jar, it declares it good. Whoever cannot see cannot approve.
7. **The photo that does not arrive.** A gap in the numbering means that a jar went by without anyone looking at it.
8. **The late decision.** The time of the photo is ignored. A late push throws away a good jar, so it is better not to give it.
9. **Light taken for granted.** The white card is in every photo and nobody reads it. It serves both to correct the contrast and to warn the control room.

</details>
