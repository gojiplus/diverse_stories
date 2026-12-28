## Diverse Stories

Use GenAI to generate stories with diverse characters (based on classic out-of-copyright novels, stories, etc.).

The [script](diverse_stories.py) takes the name of the file with the story, gets the name of the protagonist, the traits of the character and cultural background. The script creates a prompt, chunks the story, and then outputs an adapted story.

These earlier examples are much shorter than their sources. They illustrate the idea and omit parts of the stories.

* [Alice in Wonderland](./alice_in_wonderland.txt) with an [Indian lead, Nayna](./alice_in_wonderland.adapted.txt)
* [A Christmas Carol](./christmas_carol.txt) with an [Indian seth Laxmidas](./christmas_carol.adapted.txt)

### Run locally

Install `requirements.txt` in a Python 3.13 environment and set `OPENAI_API_KEY`. The scripts send text to the API and may incur charges. Choose the model with `OPENAI_MODEL`. The default is `gpt-4o-mini`.

```sh
python diverse_stories.py
```

The interactive script saves your inputs in `story_user_input.jsonl` and writes the result beside the source. Use a copy of a source file if you want to keep a previous adaptation at the same path.

### Experiments

`python run_all_experiments.py` checks the two bundled inputs offline. Add `--run` to submit both stories to all five methods. To try a single method on a smaller text, pass a story path, the two names and the background.

```sh
python experiment_async.py chapter.txt Alice Nayna "a girl from Mumbai"
```

The script named `optimized` serves as the sequential baseline. The async method runs up to five requests at a time. Streaming and hybrid use streamed responses, sequentially and concurrently, respectively. Batch requests the entire story in one call and may hit the model’s context or output limit.

Use `experiment_summary.json` to check which trials succeeded. In `experiment_results.jsonl`, use only rows with `success` equal to `true` to compare elapsed time through the complete response. Older records without that field may include failed requests. Report failures alongside timings. Elapsed time does not measure time to the first token.

Each chunk needs a normal stop and nonempty text. A failed trial leaves any previous output untouched. A complete API response can still skip scenes or change a character’s name halfway through. Read the result against the original before sharing it.

### Offline tests

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
black --check *.py tests
isort --profile black --check-only *.py tests
flake8 --max-line-length=88 *.py tests
```
