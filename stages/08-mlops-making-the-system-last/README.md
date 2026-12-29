[Computer Vision Engineer from scratch](../../README.md)

# Stage 8: MLOps: making the system last

*Level: Professional.* Data and models with a version, automatic checks, cloud, monitoring and the possibility of going back.

English · [Italiano](README.it.md)

## Lessons

- **47. [Training pipelines: from a notebook to a reliable process](47-ml-pipelines/README.md)** (140 min): A model has to be retrained every month, by someone who is not you. You turn the notebook into seven steps that check the data, stop when something is off and publish only better models.
- **48. [Experiments: tracking them and comparing them well](48-experiment-tracking/README.md)** (135 min): After thirty tries nobody remembers which was the best, or why. You build a logbook, learn to search for settings methodically and to tell a real improvement from a stroke of luck.
- **49. [Docker and CI/CD: releasing without breaking things](49-docker-cicd/README.md)** (130 min): An AI app changes every week: code, prompt, model. You learn to package it so that it works everywhere and to build a pipeline that stops worse versions by itself.
- **50. [CI/CD for machine learning: releasing without fear](50-ci-cd-ml/README.md)** (135 min): A model can have a better metric and behave worse. You build the automatic checks that find it out before the customers do: tests on the code, on behaviour, on groups and on the exact version.
- **51. [Cloud basics: permissions, networks, secrets and costs](51-cloud-basics/README.md)** (130 min): Before putting anything online you must know who can touch it, who can reach it and what it costs when nobody uses it. You build miniature versions of the permission check, a firewall, expiring links and a bill with real prices.
- **52. [Drift: noticing that the world has changed](52-drift-monitoring/README.md)** (140 min): A model does not break: it gets old. Customers change, prices rise, fraudsters learn. You build a system that notices in time, without waking you up every night for nothing.
- **53. [MLOps: keeping a model alive for years](53-mlops/README.md)** (150 min): Putting a model online is the beginning. You build the complete cycle in miniature: versions of data and models, rules for retraining, promotion, rollback and the way back from an answer to the data.

## Project: A smart camera that is always on

A computer vision system on a cheap device, which works on its own for a week and alerts you only when needed.

About 30 hours. **Done when:**

- [ ] It runs for seven days and handles restarts and disconnections
- [ ] You measured and stated how many false alarms it raises per day
- [ ] The model can be rebuilt with a single command and goes back to the previous version in five minutes
- [ ] It does not store faces or number plates without a legal basis
