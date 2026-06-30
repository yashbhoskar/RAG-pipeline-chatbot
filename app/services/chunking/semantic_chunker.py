import re
from dataclasses import dataclass
import tiktoken


@dataclass
class Chunk:
    text: str
    page_num: int
    section: str
    token_count: int


class SemanticChunker:
    MIN_TOKENS = 500
    MAX_TOKENS = 800
    OVERLAP_TOKENS = 100

    def __init__(self, encoding_name: str = "cl100k_base"):
        self.enc = tiktoken.get_encoding(encoding_name)

    def _token_count(self, text: str) -> int:
        return len(self.enc.encode(text))

    def _extract_page_num(self, text: str, current: int) -> int:
        match = re.search(r"<!--\s*page[_\s-]?(\d+)\s*-->", text, re.IGNORECASE)
        return int(match.group(1)) if match else current

    def _is_table(self, block: str) -> bool:
        lines = block.strip().splitlines()
        table_lines = sum(1 for line in lines if line.strip().startswith("|"))
        return table_lines >= 2

    def _split_sentences(self, text: str) -> list[str]:
        # Handles Latin sentence endings and Devanagari danda (।)
        return re.split(r"(?<=[.!?।])\s+", text)

    def chunk(self, markdown: str) -> list[Chunk]:
        blocks = re.split(r"\n{2,}", markdown)
        chunks: list[Chunk] = []
        current_text = ""
        current_tokens = 0
        current_page = 1
        current_section = ""

        def flush(text: str, page: int, section: str) -> None:
            t = text.strip()
            if t:
                chunks.append(Chunk(
                    text=t,
                    page_num=page,
                    section=section,
                    token_count=self._token_count(t),
                ))

        for block in blocks:
            block = block.strip()
            if not block:
                continue

            current_page = self._extract_page_num(block, current_page)

            if block.startswith("#"):
                current_section = block.lstrip("#").strip()

            # Tables are always kept as a single chunk
            if self._is_table(block):
                flush(current_text, current_page, current_section)
                current_text = ""
                current_tokens = 0
                flush(block, current_page, current_section)
                continue

            block_tokens = self._token_count(block)

            if current_tokens + block_tokens > self.MAX_TOKENS and current_tokens >= self.MIN_TOKENS:
                flush(current_text, current_page, current_section)
                # Carry overlap from last few sentences
                overlap_sentences = self._split_sentences(current_text)[-3:]
                current_text = " ".join(overlap_sentences) + " " + block
                current_tokens = self._token_count(current_text)
            else:
                current_text = (current_text + " " + block).strip()
                current_tokens += block_tokens

        flush(current_text, current_page, current_section)
        return chunks
