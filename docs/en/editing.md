# Saving and reopening a page

A page document keeps recognized labels, region geometry, reading order and revision history together. Use a document exported by the OCR package. To exercise an undo across sessions, start with a page that has a pending edit.

```python
from pathlib import Path
from heraldpica_ocr.document import PageDocument

page = PageDocument.load(Path("edited.json"))
page.undo(actor_id="reviewer")
page.save(Path("reverted.json"))
```

Undo appends a revision. It does not erase the original observation. A page with no pending edit raises `DocumentError`. Keep the input intact if the loader rejects a damaged revision chain.
