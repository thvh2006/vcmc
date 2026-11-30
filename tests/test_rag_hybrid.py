from vcmc.rag.answer import PolicyQA
from vcmc.rag.index import PolicyIndex
from vcmc.rag.parse import load_corpus


class FakeDense:
    """Ranks one chosen chunk first, everything else after, in corpus order."""

    def __init__(self, chunks, top_id):
        self.order = [top_id] + [c.id for c in chunks if c.id != top_id]

    def ranks(self, query):
        return {cid: r for r, cid in enumerate(self.order, 1)}


def _setup():
    chunks = load_corpus()
    return chunks, PolicyIndex(chunks)


def test_weight_zero_is_exactly_bm25():
    chunks, idx = _setup()
    q = "Which debt group is a loan that is 91 to 180 days past due classified in?"
    a = PolicyQA(idx, 0.0).ask(q)
    b = PolicyQA(idx, 0.0, dense=FakeDense(chunks, chunks[0].id), hybrid_weight=0.0).ask(q)
    assert a.retrieved == b.retrieved


def test_large_weight_lets_dense_reorder():
    chunks, idx = _setup()
    q = "Which debt group is a loan that is 91 to 180 days past due classified in?"
    target = chunks[-1].id
    a = PolicyQA(idx, 0.0, dense=FakeDense(chunks, target), hybrid_weight=50.0).ask(q)
    assert a.retrieved[0][0] == target


def test_abstention_still_gated_by_coverage():
    chunks, idx = _setup()
    qa = PolicyQA(idx, 0.45, dense=FakeDense(chunks, chunks[0].id), hybrid_weight=2.0)
    assert qa.ask("What is the best pizza topping in Naples?").abstained
