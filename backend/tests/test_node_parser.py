"""Tests for section detection and sentence-based node parsing."""
import pytest
from llama_index.core.schema import Document

from app.services import node_parser
from app.services.node_parser import (
    SectionNodeParser,
    _is_heading,
    detect_sections,
    group_sentences,
    split_sentences,
)


class TestIsHeading:
    def test_uppercase(self):
        assert _is_heading("EXPERIENCE") is True

    def test_title_case(self):
        assert _is_heading("Work Experience") is True

    def test_sentence_rejected(self):
        assert _is_heading("Built REST APIs using Node.js and FastAPI.") is False

    def test_empty_rejected(self):
        assert _is_heading("   ") is False

    def test_long_line_rejected(self):
        assert _is_heading("a" * 80) is False

    def test_lowercase_rejected(self):
        assert _is_heading("built rest apis") is False

    def test_numbered_heading(self):
        assert _is_heading("1. Experience") is True

    def test_date_range_rejected(self):
        assert _is_heading("2021 - 2023") is False

    def test_comma_skill_line_becomes_heading_is_accepted_tradeoff(self):
        assert _is_heading("REACT, PYTHON, SQL") is True


class TestSplitSentences:
    def test_basic_split(self):
        assert split_sentences("One sentence. Two sentences! Three?") == [
            "One sentence.",
            "Two sentences!",
            "Three?",
        ]

    def test_filters_blank_fragments(self):
        assert split_sentences("  First.   \n  Second. ") == ["First.", "Second."]

    def test_text_without_terminal_punctuation_is_one_sentence(self):
        assert split_sentences("no punctuation here") == ["no punctuation here"]


class TestGroupSentences:
    def test_exact_groups_without_overlap(self):
        s = [f"S{i}." for i in range(7)]
        assert group_sentences(s, size=3, overlap=0) == [
            "S0. S1. S2.",
            "S3. S4. S5.",
            "S6.",
        ]

    def test_overlap_carries_last_sentence_forward(self):
        s = [f"S{i}." for i in range(5)]
        assert group_sentences(s, size=3, overlap=1) == [
            "S0. S1. S2.",
            "S2. S3. S4.",
        ]

    def test_fewer_sentences_than_size_is_single_chunk(self):
        assert group_sentences(["Only one."], size=6, overlap=1) == ["Only one."]


class TestDetectSections:
    def test_splits_page_into_sections(self):
        page = Document(
            text=(
                "John Doe\n"
                "EXPERIENCE\n"
                "Built APIs at Acme Corp.\n"
                "EDUCATION\n"
                "B.Tech in ECE.\n"
            ),
            metadata={"source": "resume", "page": 0},
        )
        docs = detect_sections([page])
        sections = [d.metadata["section"] for d in docs]
        assert sections == ["Introduction", "EXPERIENCE", "EDUCATION"]

    def test_carries_section_across_pages(self):
        page1 = Document(text="SKILLS\nPython and FastAPI.\n", metadata={"source": "r", "page": 0})
        page2 = Document(text="More skill details here.\n", metadata={"source": "r", "page": 1})
        docs = detect_sections([page1, page2])
        assert docs[-1].metadata["section"] == "SKILLS"
        assert docs[-1].metadata["page"] == 1

    def test_metadata_includes_source_and_page(self):
        page = Document(text="Some body text.\n", metadata={"source": "r", "page": 3})
        docs = detect_sections([page])
        assert docs[0].metadata["source"] == "r"
        assert docs[0].metadata["page"] == 3
        assert docs[0].metadata["section"] == "Introduction"


class TestSectionNodeParser:
    def _parser(self, **overrides) -> SectionNodeParser:
        defaults = dict(
            session_id="s1", sentences_per_chunk=2, sentence_overlap=0
        )
        defaults.update(overrides)
        return SectionNodeParser(**defaults)

    def test_nodes_carry_section_metadata_and_prefix(self):
        pages = [
            Document(
                text="EXPERIENCE\nBuilt APIs at Acme Corp. Shipped features. Led the team.",
                metadata={"source": "resume", "page": 0},
            )
        ]
        nodes = self._parser().get_nodes_from_documents(pages)
        assert len(nodes) == 2
        assert all(n.metadata["section"] == "EXPERIENCE" for n in nodes)
        assert all(n.get_content().startswith("resume > EXPERIENCE\n\n") for n in nodes)
        assert "Built APIs at Acme Corp. Shipped features." in nodes[0].get_content()
        assert "Led the team." in nodes[1].get_content()

    def test_session_id_injected_and_chunk_index_sequential(self):
        pages = [
            Document(
                text="SKILLS\nPython, FastAPI, React. Strong testing. Systems design. Docker.",
                metadata={"source": "r", "page": 0},
            )
        ]
        nodes = self._parser(session_id="sess-9").get_nodes_from_documents(pages)
        assert len(nodes) == 2
        assert all(n.metadata["session_id"] == "sess-9" for n in nodes)
        assert [n.metadata["chunk_index"] for n in nodes] == [0, 1]
        assert all(n.metadata["source"] == "r" for n in nodes)
        assert all(n.metadata["page"] == 0 for n in nodes)

    def test_section_spanning_pages_chunks_with_correct_pages(self):
        pages = [
            Document(
                text="SKILLS\nPython, FastAPI, React. Strong testing. Systems design.",
                metadata={"source": "r", "page": 0},
            ),
            Document(
                text="More skills here. Docker and Kubernetes.",
                metadata={"source": "r", "page": 1},
            ),
        ]
        nodes = self._parser(
            session_id="s1", sentences_per_chunk=2, sentence_overlap=0
        ).get_nodes_from_documents(pages)
        assert len(nodes) == 3  # 3 sentences -> 2 chunks (page 0); 2 -> 1 chunk (page 1)
        assert [n.metadata["page"] for n in nodes] == [0, 0, 1]
        assert [n.metadata["chunk_index"] for n in nodes] == [0, 1, 2]
        assert nodes[2].get_content().startswith("r > SKILLS\n\nMore skills here.")


class TestParsePdfToNodes:
    def test_loads_pages_and_injects_session_id(self, monkeypatch):
        pages = [
            Document(
                text="SKILLS\nPython, FastAPI, React. Testing. Design.",
                metadata={"source": "r", "page": 0},
            )
        ]
        captured = {}

        real_parser = node_parser.SectionNodeParser
        monkeypatch.setattr(node_parser, "load_pdf_pages", lambda p: pages)
        monkeypatch.setattr(
            node_parser,
            "SectionNodeParser",
            lambda **kw: (captured.update(kw), real_parser(**kw))[1],
        )

        nodes = node_parser.parse_pdf_to_nodes("r.pdf", "sess-1")

        assert captured["session_id"] == "sess-1"
        assert captured["sentences_per_chunk"] == node_parser.settings.sentences_per_chunk
        assert captured["sentence_overlap"] == node_parser.settings.sentence_overlap
        assert nodes
        assert all(n.metadata["session_id"] == "sess-1" for n in nodes)
        assert [n.metadata["chunk_index"] for n in nodes] == list(range(len(nodes)))


class TestLoadPdfPages:
    def test_real_pdf_pages_have_source_and_zero_based_page(self, tmp_path):
        # Tiny synthetic PDF via pypdf writer keeps this offline and fast.
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        pdf_file = tmp_path / "_np_test.pdf"
        with pdf_file.open("wb") as f:
            writer.write(f)

        pages = node_parser.load_pdf_pages(str(pdf_file))
        assert len(pages) == 1
        assert pages[0].metadata["source"] == "_np_test"
        assert pages[0].metadata["page"] == 0

    def test_individually_positioned_words_extract_as_clean_lines(self, tmp_path):
        # Google Docs (Skia) exports position every word as its own text
        # run. pypdf's plain mode emits a newline per run — extraction must
        # rejoin same-line words with single spaces (layout mode + cleanup).
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        page = writer.pages[0]

        font = DictionaryObject()
        font[NameObject("/Type")] = NameObject("/Font")
        font[NameObject("/Subtype")] = NameObject("/Type1")
        font[NameObject("/BaseFont")] = NameObject("/Courier")
        fonts = DictionaryObject()
        fonts[NameObject("/F1")] = font
        resources = DictionaryObject()
        resources[NameObject("/Font")] = fonts

        # Courier 12pt = 7.2pt/char; ~20pt gaps read as word separators.
        # Skia positions each word via a flipped Tm matrix, as in its real
        # content streams.
        runs = [
            (72.0, 700, "SUMMARY"),
            (142.4, 700, "BUILDING"),
            (220.0, 700, "A"),
            (72.0, 670, "BASIC"),
            (128.0, 670, "RAG"),
            (169.6, 670, "PIPELINE"),
        ]
        ops = "".join(
            f"BT\n/F1 12 Tf\n1 0 0 -1 {x} {792 - y} Tm\n({word}) Tj\nET\n"
            for x, y, word in runs
        )
        stream = DecodedStreamObject()
        stream.set_data(ops.encode())
        page[NameObject("/Contents")] = stream
        page[NameObject("/Resources")] = resources

        pdf_file = tmp_path / "_skia_style.pdf"
        with pdf_file.open("wb") as f:
            writer.write(f)

        pages = node_parser.load_pdf_pages(str(pdf_file))
        lines = [ln for ln in pages[0].text.splitlines() if ln.strip()]
        assert lines == ["SUMMARY BUILDING A", "BASIC RAG PIPELINE"]
