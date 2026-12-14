from app.models import Chunk
from app.retrieve import rrf_fuse


def ch(i: str) -> Chunk:
    return Chunk(id=i, law="L", article="1", source_url="u", text=i)


def test_item_in_both_lists_wins():
    fused = rrf_fuse([ch("a"), ch("b")], [ch("c"), ch("b")], k=60)
    assert fused[0].chunk.id == "b"
    assert fused[0].lexical_rank == 2 and fused[0].vector_rank == 2


def test_limit_and_single_list():
    fused = rrf_fuse([ch("a"), ch("b"), ch("c")], [], k=60, limit=2)
    assert [c.chunk.id for c in fused] == ["a", "b"]
