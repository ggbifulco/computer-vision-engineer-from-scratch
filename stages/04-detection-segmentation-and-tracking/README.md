[Computer Vision Engineer from scratch](../../README.md)

# Stage 4: Detection, segmentation and tracking

*Level: Professional.* Finding objects, cutting out their outlines and following them over time, starting from well-annotated data. And discovering the defects nobody annotated.

English · [Italiano](README.it.md)

## Lessons

- **23. [Data for computer vision: collecting, labelling, checking](23-vision-data/README.md)** (140 min): Two people look at the same scratch and give different answers. You learn to write clear rules, find wrong labels, choose which photos to label and prepare a test you can trust.
- **24. [Object detection: finding objects and saying where they are](24-object-detection/README.md)** (170 min): Knowing there is a car in the photo is not enough: how many, and where? You build a detector from scratch that divides the photo into cells, proposes boxes and removes the duplicates.
- **25. [Measuring a detector: AP, mAP and what they hide](25-detection-metrics/README.md)** (130 min): A detector can be wrong in five different ways. You compute AP with pen and paper, discover why the same model can be worth 0.93 or 0.34 and learn to choose with the numbers the customer needs.
- **26. [Segmentation: an answer for every pixel](26-segmentation/README.md)** (160 min): A box around a crack does not say how long it is. You build a U-Net that follows it pixel by pixel, measure it with Dice and turn the mask into lengths, areas and counts.
- **27. [Tracking: following objects in a video](27-tracking/README.md)** (150 min): A detector sees each frame as if it were the first. You build a tracker that predicts where each person will be, recognises them after an occlusion and really counts who goes by.
- **28. [Finding defects with few defective photos](28-visual-anomaly/README.md)** (150 min): In a factory you have thousands of good pieces and almost no defects to show the network. You build a quality check that learns only from the good pieces and points to where to look.

## Project: Counting objects in a real video

The system detects, tracks and counts the objects that cross a line, in a place that does not appear in the training data.

About 20 hours. **Done when:**

- [ ] Over ten minutes of video the counting error is below 5%
- [ ] You wrote the annotation guidelines and measured the agreement
- [ ] You sorted 20 errors by cause
