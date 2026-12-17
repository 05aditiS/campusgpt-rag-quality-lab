import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from app import parse_multipart_file
from raglab.documents import (
    DocumentStore,
    DuplicateDocumentError,
    UnsupportedDocumentError,
)


class DocumentStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.default = root / "documents"
        self.uploads = root / "uploads"
        self.default.mkdir()
        (self.default / "01_policy.md").write_text(
            "# Policy\n\nA policy rule has a clear answer.",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_text_upload_metadata_deduplication_and_removal(self):
        store = DocumentStore(self.default, self.uploads)
        document = store.add_file(
            "Campus Notes.txt",
            b"Campus Notes\n\nThe library closes at 6 p.m.",
        )
        self.assertEqual(document.id, "campus-notes")
        self.assertEqual(document.title, "Campus Notes")
        sentence = store.to_docs()[document.id][0]
        self.assertEqual(sentence.page, 1)
        self.assertEqual(sentence.format, "txt")
        with self.assertRaises(DuplicateDocumentError):
            store.add_file("Duplicate.txt", b"Campus Notes\n\nThe library closes at 6 p.m.")
        store.remove_document(document.id)
        self.assertNotIn(document.id, store.documents)

    def test_invalid_format(self):
        store = DocumentStore(self.default, self.uploads)
        with self.assertRaises(UnsupportedDocumentError):
            store.add_file("bad.bin", b"not supported")

    def test_pdf_page_metadata_with_mock_reader(self):
        class Page:
            def extract_text(self):
                return "A PDF policy sentence."

        class Reader:
            def __init__(self, stream):
                self.pages = [Page(), Page()]

        fake_pypdf = types.ModuleType("pypdf")
        fake_pypdf.PdfReader = Reader
        fake_errors = types.ModuleType("pypdf.errors")
        fake_errors.PdfReadError = type("PdfReadError", (Exception,), {})
        with patch.dict(
            sys.modules,
            {"pypdf": fake_pypdf, "pypdf.errors": fake_errors},
        ):
            store = DocumentStore(self.default, self.uploads)
            document = store.add_file("report.pdf", b"%PDF mock")
        sentences = store.to_docs()[document.id]
        self.assertEqual([sentence.page for sentence in sentences], [1, 2])

    def test_multipart_parser(self):
        body = (
            b"--boundary\r\n"
            b'Content-Disposition: form-data; name="file"; filename="notes.txt"\r\n'
            b"Content-Type: text/plain\r\n\r\n"
            b"Notes\n\r\n--boundary--\r\n"
        )
        filename, data = parse_multipart_file(
            "multipart/form-data; boundary=boundary",
            body,
        )
        self.assertEqual(filename, "notes.txt")
        self.assertEqual(data, b"Notes\n")


if __name__ == "__main__":
    unittest.main()
