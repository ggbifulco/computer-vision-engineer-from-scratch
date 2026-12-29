[Computer Vision Engineer from scratch](../../README.md)

# Stage 5: Actions, 3D and robots

*Level: Professional.* Going beyond the box: how a person moves, how far away an object is. Then several cameras and sensors together, up to a machine that knows where it is.

English · [Italiano](README.it.md)

## Lessons

- **29. [Pose estimation: from joints to angles](29-pose-estimation/README.md)** (150 min): A box says where a person is, not what they are doing. You build a network that finds seven joints, measure the knee angle, count squats and work out how a box is turned.
- **30. [Understanding video: recognising actions over time](30-video-understanding/README.md)** (150 min): From a single photo you cannot tell whether a person is sitting down or standing up. You build networks that look at 16 frames together, discover when order matters and find actions inside a long video.
- **31. [Depth and point clouds: seeing in three dimensions](31-depth-3d/README.md)** (150 min): A photo does not say how far away an object is. You work out distance from two photos, turn pixels into points in space and measure in litres the boxes of a warehouse.
- **32. [Many cameras, a single scene](32-multi-camera/README.md)** (180 min): Four cameras watch the same hall and count 29 people. There are 8. You learn to batch the streams, to align the clocks, to bring everything onto a single map and to recognise who goes from one hall to another.
- **33. [Sensor fusion: camera, LiDAR, radar and IMU together](33-sensor-fusion/README.md)** (180 min): The camera knows in which direction a pedestrian is, the radar knows how far away. You learn to combine them according to how reliable they are, to calibrate them, to reject false measures and to use those that arrive late.
- **34. [Visual odometry and SLAM: knowing where you are without GPS](34-visual-odometry-slam/README.md)** (200 min): Two photos are enough to understand how you moved. You learn to get the movement from images, to reject wrong matches, to build a map and to correct it when you recognise a place already seen.

## Project: A trainer that counts and corrects

From a webcam you recognise two exercises, count the repetitions and point out the most common mistake of each, while the person trains.

About 18 hours. **Done when:**

- [ ] Over 30 sets filmed with three people, it is wrong by at most one repetition per set
- [ ] Angles are compared with a goniometer and the error is stated
- [ ] When the joints cannot be seen well it says so, and it does not save the videos
