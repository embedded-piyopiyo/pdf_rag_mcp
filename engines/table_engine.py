import json
import re
from pathlib import Path


class TableEngine:
    def __init__(self, cfg: dict):
        tbl_path = Path(cfg["tables_path"]) / "all_tables.json"
        if not tbl_path.exists():
            self.tables = []
            return
        self.tables = json.loads(tbl_path.read_text(encoding="utf-8"))

    def search(
        self, query: str, pdf_filter: str = "", value_filter: str = ""
    ) -> str:
        if not self.tables:
            return "表データが見つかりません。pipeline.pyを実行してください。"

        q_lower = query.lower()
        hits = []

        for tbl in self.tables:
            # PDFフィルタ
            if pdf_filter and pdf_filter.lower() not in tbl["pdf_name"].lower():
                continue

            # 列名にクエリが含まれるか確認
            col_match = any(q_lower in c.lower() for c in tbl["columns"])

            # データ行にクエリが含まれるか確認
            matching_rows = []
            for row in tbl["data"]:
                row_text = " ".join(str(v) for v in row.values()).lower()
                if q_lower in row_text:
                    if value_filter:
                        if not self._value_match(row_text, value_filter):
                            continue
                    matching_rows.append(row)

            if col_match or matching_rows:
                hits.append({"table": tbl, "rows": matching_rows or tbl["data"][:5]})

        if not hits:
            return f"表検索: 「{query}」に関連する表が見つかりませんでした。"

        lines = [f"## 表検索結果: 「{query}」({len(hits)}件)\n"]
        for h in hits[:3]:  # 上位3表まで表示
            t = h["table"]
            lines.append(f"### {t['pdf_name']} — 表{t['table_idx']}")
            lines.append(f"列: {', '.join(t['columns'])}")
            if "markdown" in t:
                lines.append(t["markdown"])
            else:
                for row in h["rows"][:10]:
                    lines.append(" | ".join(str(v) for v in row.values()))
            lines.append("")
        return "\n".join(lines)

    def _value_match(self, row_text: str, value_filter: str) -> bool:
        """'> 100', '< 5.0', '3.3' などの数値フィルタを簡易評価"""
        nums = re.findall(r"[\d.]+", row_text)
        if not nums:
            return False
        vf = value_filter.strip()
        try:
            if vf.startswith(">"):
                threshold = float(vf[1:])
                return any(float(n) > threshold for n in nums)
            elif vf.startswith("<"):
                threshold = float(vf[1:])
                return any(float(n) < threshold for n in nums)
            else:
                return vf in row_text
        except Exception:
            return False
