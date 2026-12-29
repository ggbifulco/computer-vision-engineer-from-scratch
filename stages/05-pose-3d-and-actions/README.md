[Computer Vision Engineer from scratch](../../README.md)

# Stage 5: Pose, 3D and actions

Going beyond the box: how a person moves, how far away an object is, what is happening.

English · [Italiano](README.it.md)

## Lessons

- **28. [Pose estimation: from joints to angles](28-pose-estimation/README.md)** (150 min): A box says where a person is, not what they are doing. You build a network that finds seven joints, measure the knee angle, count squats and work out how a box is turned.
- **29. [Depth and point clouds: seeing in three dimensions](29-depth-3d/README.md)** (150 min): A photo does not say how far away an object is. You work out distance from two photos, turn pixels into points in space and measure in litres the boxes of a warehouse.
- **30. [Understanding video: recognising actions over time](30-video-understanding/README.md)** (150 min): From a single photo you cannot tell whether a person is sitting down or standing up. You build networks that look at 16 frames together, discover when order matters and find actions inside a long video.

## Project: A trainer that counts and corrects

From a webcam you recognise two exercises, count the repetitions and point out the most common mistake of each, while the person trains.

About 18 hours. **Done when:**

- [ ] Over 30 sets filmed with three people, it is wrong by at most one repetition per set
- [ ] Angles are compared with a goniometer and the error is stated
- [ ] When the joints cannot be seen well it says so, and it does not save the videos
