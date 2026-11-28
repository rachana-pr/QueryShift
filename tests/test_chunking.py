import pytest

from queryshift.corpus.chunking import Block, heading_of, pack_blocks, split_paragraphs, to_blocks
from queryshift.corpus.rst_clean import clean_inline, rst_to_text


def words(n, w="x"):
    return " ".join([w] * n)


def test_heading_detection():
    assert heading_of('The "with" statement\n********************') == 'The "with" statement'
    assert heading_of("Title\n=====") == "Title"
    assert heading_of("=====\nTitle\n=====") == "Title"
    assert heading_of("just a paragraph\nwith two lines") is None
    assert heading_of("*****\n*****") is None


def test_split_paragraphs_ignores_whitespace_lines():
    assert split_paragraphs("a\n\n  \n\nb\nc") == ["a", "b\nc"]


def test_to_blocks_tracks_sections():
    text = "Intro para\n\nSec A\n*****\n\npara a1\n\nSec B\n=====\n\npara b1"
    blocks = to_blocks(text, "doc")
    texts = [(b.section, b.text) for b in blocks if b.text]
    assert texts == [("doc", "Intro para"), ("Sec A", "para a1"), ("Sec B", "para b1")]


def test_pack_respects_max_words_and_sections():
    blocks = [Block("A", ""), Block("A", words(60)), Block("A", words(60)),
              Block("B", ""), Block("B", words(60))]
    out = pack_blocks(blocks, max_words=100, min_words=0)
    assert [s for s, _ in out] == ["A", "A", "B"]
    assert all(len(t.split()) <= 100 for _, t in out)


def test_pack_splits_oversized_paragraph():
    para = "\n".join(words(10) for _ in range(30))  # 300 words, 30 lines
    out = pack_blocks([Block("A", para)], max_words=100, min_words=0)
    assert len(out) == 3
    assert sum(len(t.split()) for _, t in out) == 300


def test_pack_merges_small_chunks_forward_and_backward():
    blocks = [Block("A", ""), Block("A", words(10)), Block("B", ""), Block("B", words(50)),
              Block("C", ""), Block("C", words(5))]
    out = pack_blocks(blocks, max_words=100, min_words=20)
    assert len(out) == 1
    assert out[0][0] == "A / B / C"
    assert len(out[0][1].split()) == 65


def test_pack_preserves_all_words():
    blocks = [Block("S", words(k)) for k in (30, 70, 15, 200, 3)]
    out = pack_blocks(blocks, max_words=80, min_words=10)
    assert sum(len(t.split()) for _, t in out) == sum((30, 70, 15, 200, 3))


def test_pack_rejects_bad_params():
    with pytest.raises(ValueError):
        pack_blocks([], max_words=0, min_words=0)


def test_rst_cleaning():
    assert clean_inline("see :class:`ast.AST` and ``x + 1``") == "see ast.AST and x + 1"
    assert clean_inline(":func:`~ast.parse`") == "ast.parse"
    rst = ".. module:: ast\n   :synopsis: x\n\n.. _label:\n\n.. class:: With(items, body)\n\n   A with block."
    out = rst_to_text(rst)
    assert "synopsis" not in out and "_label" not in out and "module" not in out
    assert "With(items, body)" in out and "A with block." in out


def test_strip_table_rules_keeps_cells_and_headings():
    from queryshift.corpus.chunking import strip_table_rules

    table = "+-----+-----+\n| Op  | Doc |\n|=====|=====|\n| +   | add |\n+-----+-----+"
    assert strip_table_rules(table) == "| Op  | Doc |\n| +   | add |"
    assert strip_table_rules("Title\n-----\nbody") == "Title\n-----\nbody"


def test_main_build_is_deterministic():
    from pydoc_data.topics import topics

    from queryshift.corpus.build import build_main_chunks

    a, _ = build_main_chunks(topics)
    b, _ = build_main_chunks(topics)
    assert a == b
