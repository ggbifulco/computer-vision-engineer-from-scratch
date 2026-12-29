[Computer Vision Engineer from scratch](../../README.md)

# Stage 7: Computer vision in production

*Level: Professional.* Light models, edge devices, C++, real-time video and models that answer as a service.

English · [Italiano](README.it.md)

## Lessons

- **42. [Quantization: smaller models](42-quantization/README.md)** (95 min): A model that takes 16 GB can fit in 4, almost without losing quality. You see how millions of weights are rounded, why a single number can ruin everything and how to remedy it.
- **43. [From laptop to device: ONNX, TensorRT and int8](43-onnx-edge/README.md)** (150 min): The model works on your computer, but it has to run in a camera. You export it, find out why a different resize ruins everything, shrink it to a quarter and find what really slows it down.
- **44. [C++ for computer vision: what you really need](44-cpp-for-vision/README.md)** (200 min): Robots, cameras and drones speak C++. You learn it starting from what you already know: you write small functions, call them from Python, measure their speed and meet one by one the mistakes that waste whole days.
- **45. [Live video: from cameras to alerts](45-video-pipelines/README.md)** (150 min): A real video system must survive months of cameras switching off and networks dropping, and send a single useful alert. You build the pieces a demo lacks: queues, times, zones, rules, reconnection.
- **46. [Model serving: making a model available to an app](46-model-serving/README.md)** (145 min): A model saved in a file is of no use to anyone. You build a service that receives requests, rejects wrong ones, tries a new version without risk and goes back in a few seconds.

## Project: The same model in two places

Take a model of yours to a server, behind an API, and to a device or a laptop without a GPU, connected to a camera. Then compare.

About 16 hours. **Done when:**

- [ ] The two versions give the same answer on at least 98 photos out of 100
- [ ] You measured photos per second, p95 and memory in both places
- [ ] A rotated, huge or damaged photo gets a clear message, not a 500 error
