# MIT License
#
# Copyright (c) 2026 René-Jean Corneille
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Loom's tool surface for `--mode agentic`.

The answering agent drives Loom's own `memory.search` over what the server
extracted; ingestion stays Loom's own `memory.set_from_messages`. The
namespace is the adapter's, never the agent's to choose, so conversation
isolation cannot be argued away by a tool call.
"""

import time
from typing import Any

from amb.agent.toolset import SearchToolset
from amb.base import Memory
from src.memory import LoomMemory


class LoomSearchToolset(SearchToolset):
    """Loom's memory search, exposed to the answering agent."""

    def __init__(
        self, memory: Memory, conversation_id: str, k: int = 10, **kwargs: Any
    ) -> None:
        """Bind the toolset to one conversation and expose memory search."""
        super().__init__(memory, conversation_id, k=k, **kwargs)
        self.add_function(self.memory_search, name="memory_search")

    @property
    def loom(self) -> LoomMemory:
        """The bound system, typed to its concrete class."""
        assert isinstance(self.memory, LoomMemory)
        return self.memory

    def memory_search(self, query: str) -> list[dict]:
        """Search the facts Loom extracted from this conversation.

        Args:
            query: The question or keywords; embedded for the semantic legs
                and tokenized for the lexical ones. A fact's dates lead its
                text in brackets.

        Returns:
            The best-matching remembered facts.
        """
        t0 = time.perf_counter()
        hits = self.loom.search(self.conversation_id, query, k=self.k)
        return self.record(hits, time.perf_counter() - t0)
