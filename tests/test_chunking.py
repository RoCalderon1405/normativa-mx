from app.chunking import MAX_CHARS, chunk_article, fixed_windows, split_articles

LAW = """LEY DE EJEMPLO
Artículo 1.- Esta ley es de orden público.
Artículo 2 Bis.- Para efectos de esta ley se entiende por:
I. Banco, la institución de banca múltiple;
II. Instituto, el organismo descentralizado.
ARTÍCULO 11.- El Instituto pagará las obligaciones garantizadas.
"""


def test_split_articles_finds_all_including_bis_and_upper_case():
    arts = [a for a, _ in split_articles(LAW)]
    assert arts == ["1", "2-Bis", "11"]


def test_short_article_is_one_chunk():
    _, body = split_articles(LAW)[0]
    assert len(chunk_article("1", body)) == 1


def test_long_article_splits_by_fraction_and_repeats_header():
    body = "Artículo 5.- Encabezado del artículo.\n" + "".join(
        f"{n}. " + "texto " * 120 + "\n" for n in ["I", "II", "III", "IV"]
    )
    chunks = chunk_article("5", body)
    assert [c.fraction for c in chunks if c.fraction] == ["I", "II", "III", "IV"]
    assert all(c.text.startswith("Artículo 5.-") for c in chunks if c.fraction)
    assert all(len(c.text) <= MAX_CHARS for c in chunks)


def test_fixed_windows_overlap():
    w = fixed_windows("x" * 1000, size=400, overlap=100)
    assert [len(s) for s in w] == [400, 400, 400]
