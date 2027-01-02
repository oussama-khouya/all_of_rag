# here we split the corpus into chuncks max_chunck_character is 2000

import re
from typing import List, Tuple


chunk = Tuple[str, int, int, str]


def read_file(file_path: str) -> str:

    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


# re.compile(pattern, flags=0) turn it into a regex object
# to search for that pattern


# pattern.finditer(text) = find every match in the text, one by one.
# match.start() = tell me where that match starts.


# return a list of int that containes where each code or doc sperate
# positions = [0, 10, 15, 22, len(text)]
def _find_boundaries(text: str, is_python: bool) -> List[int]:
    if is_python:
        pattern = re.compile(
            "^(?:def |class |async def |@)", re.MULTILINE
        )
    else:
        pattern = re.compile(r"^(?=#+\s)", re.MULTILINE)

    positions = [m.start() for m in pattern.finditer(text)]

    if not positions or positions[0] != 0:
        positions.insert(0, 0)
    positions.append(len(text))

    return positions


# we build a function that split large blocks
# that exside the max chunk size
# split it at new line to not split in the middle of the line

def _split_large_block(
    file_path: str, text: str, start: int, end: int, max_size: int
) -> List[chunk]:
    """Split a block that exceeds max_size on line boundaries.

    Args:
        file_path: Path to the source file.
        text: Full file content.
        start: Start character index in text.
        end: End character index in text.
        max_size: Maximum chunk size in characters.

    Returns:
        List of Chunk tuples.
    """
    chunks: List[chunk] = []
    current_start = start
    while current_start < end:
        current_end = min(current_start + max_size, end)
        if current_end < end:
            # searching for the last newline
            newline = text.rfind("\n", current_start, current_end)
            if newline > current_start:
                current_end = newline + 1
        chunks.append((file_path, current_start, current_end, text[current_start:current_end]))
        current_start = current_end
    return chunks


# chunk the file
# combine small blocks into one
# and split large ones into seprated chunks

def chunk_file(file_path: str, text: str, max_size: int) -> List[chunk]:
    """Split a file into chunks that fit within max_size.

    Groups contiguous blocks together up to max_size. Oversized
    blocks are split on line boundaries.

    Args:
        file_path: Path to the file.
        text: File content.
        max_size: Maximum chunk size in characters.

    Returns:
        List of Chunk tuples.
    """
    # empty text
    if not text:
        return []

    is_python = file_path.endswith(".py")
    boundaries = _find_boundaries(text, is_python)

    chunks: List[chunk] = []
    cur_start = 0

    def save_prev_chunk(end_idx: int) -> None:
        nonlocal cur_start
        if cur_start < end_idx:
            chunks.append(
                (file_path, cur_start, end_idx, text[cur_start:end_idx])
            )
            cur_start = end_idx

    for i in range(len(boundaries) - 1):
        b_start, b_end = boundaries[i], boundaries[i + 1]

        # check if a block exseed max size
        if b_end - b_start > max_size:
            save_prev_chunk(b_start)
            chunks.extend(_split_large_block(file_path, text, b_start, b_end, max_size))
            cur_start = b_end
        # check if the combined small chunks exseed max size
        elif b_end - cur_start > max_size:
            save_prev_chunk(b_start)

    save_prev_chunk(len(text))
    return chunks


# it returns somth like
# chunks = [chunk1(path1, start, end , text),
#           chunk2(path2, start, end , text),
#            chunk3(path3, start, end , text) ....] each one dont excued max size
# so each file text split to multi list if multi chunks like that
