import fitz  # pymupdf
from pathlib import Path


class PDFReader:
    def __init__(self, cfg: dict):
        self.pdf_dir = Path(cfg["pdf_dir"])

    def read_page(self, pdf_name: str, page_number: int) -> str:
        """指定ページのテキストを取得。ページ番号は1始まり。"""
        pdf_path = self.pdf_dir / pdf_name
        if not pdf_path.exists():
            # ファイル名の部分一致も試みる
            matches = list(self.pdf_dir.glob(f"*{pdf_name}*"))
            if not matches:
                available = [p.name for p in self.pdf_dir.glob("*.pdf")]
                return (
                    f"PDFが見つかりません: {pdf_name}\n"
                    f"利用可能: {available}"
                )
            pdf_path = matches[0]

        doc = fitz.open(str(pdf_path))
        total_pages = doc.page_count

        if not (1 <= page_number <= total_pages):
            doc.close()
            return f"ページ番号エラー: {pdf_name} は {total_pages}ページです。"

        page = doc[page_number - 1]  # 0始まりに変換
        text = page.get_text("text")
        doc.close()

        return (
            f"## {pdf_path.name} — p.{page_number}/{total_pages}\n\n"
            f"{text.strip()}\n\n"
            f"---\n前後ページ: "
            f"read_pdf_page('{pdf_path.name}', {page_number - 1}) / "
            f"read_pdf_page('{pdf_path.name}', {page_number + 1})"
        )
