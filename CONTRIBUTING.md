# Contributing

Corrections, clearer explanations and better tests are welcome, in English or Italian.

**Before a large change, open an issue.** Small fixes can go straight to a pull request.

## What a good change looks like

- It fixes one thing, and says which reader it helps.
- If it touches code, `pytest --solution` still passes and the lesson still runs: `python learn.py run N`.
- If it touches an exercise, the starter still fails its tests and the solution passes them.
- If it changes the meaning of a text, it updates both `README.md` and `README.it.md`. If you write only one of the two languages, say so and the other will be translated.
- `lesson.py`, `lesson.ipynb` and the code in the README stay identical.

## Style

- Short sentences, concrete examples, no hype.
- Every number quoted in a lesson comes from code that runs.
- Lessons run on a laptop CPU, without accounts or API keys.

## How the repository is maintained

Lessons are shared with the course website, so accepted changes are copied into the common source before the next release. Your commit and your name stay in the history here.

## Licence

By contributing you agree that code is released under the [MIT licence](LICENSE) and text under [CC BY 4.0](LICENSE-CONTENT.md).
