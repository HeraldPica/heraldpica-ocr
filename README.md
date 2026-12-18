# HeraldPica OCR

Recognize individual characters, organize supplied regions into reading order and edit a page without losing the original machine transcription.

The layout path accepts existing boxes. Grouping boxes into columns does not perform sequence recognition. For model inference, supply a compatible checkpoint and its ordered character inventory.

See [Saving and reopening a page](docs/en/editing.md).

## Local checks

Use Python 3.11 in a virtual environment. Install [Charset](https://github.com/HeraldPica/heraldpica-charset) from a sibling checkout first. Use the recog extra for Paddle inference.

```sh
python -m pip install -e ../heraldpica-charset
python -m pip install -e ".[recog]" pytest
python -m pytest -q tests
```

These checks exercise software behavior. They do not establish production performance.

## License

[Apache License 2.0](LICENSE) applies to the code. External resources are subject to their own terms.

[Explore HeraldPica](https://github.com/HeraldPica/heraldpica)
