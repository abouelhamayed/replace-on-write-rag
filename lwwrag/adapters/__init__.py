"""Adapters with a uniform interface:

    adapter.ingest(context: str) -> None
    adapter.answer(question: str) -> str
"""

from typing import Protocol


class Adapter(Protocol):
    name: str

    def ingest(self, context: str) -> None: ...

    def answer(self, question: str) -> str: ...
