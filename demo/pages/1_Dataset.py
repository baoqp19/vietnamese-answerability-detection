"""Browse the complete local dataset without loading or training a model."""

import json
from collections.abc import Mapping
from math import ceil
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from src.config import DATA_DIR, DATASET_PATHS, PROCESSED_PATHS, SELECTED_MODEL_PATH


@st.cache_data
def read_dataset(path, modified_ns):
    return pd.read_parquet(path).reset_index(drop=True)


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported annotation type: {type(value).__name__}")


def display_value(value):
    if isinstance(value, (Mapping, list, tuple, np.ndarray)):
        return json.dumps(value, ensure_ascii=False, default=json_default)
    return value


@st.cache_data
def csv_bytes(path, modified_ns):
    frame = read_dataset(path, modified_ns).copy()
    frame.insert(0, "dataset_row", frame.index)
    for column in frame.columns:
        frame[column] = frame[column].map(display_value)
    return frame.to_csv(index=False).encode("utf-8-sig")


def sources():
    available = {"Dữ liệu gốc": DATASET_PATHS, "Sau làm sạch": PROCESSED_PATHS}
    selection = SELECTED_MODEL_PATH.parent / "selection.json"
    if selection.is_file():
        try:
            metadata = json.loads(selection.read_text(encoding="utf-8"))
            directory = (PROJECT_ROOT / metadata["augmentation"]["directory"]).resolve()
            if directory.is_relative_to(DATA_DIR.resolve()):
                files = {p.stem: p for p in sorted(directory.glob("*.parquet"))}
                if files:
                    available["Bổ sung cho mô hình hiện tại"] = files
        except (OSError, ValueError, KeyError):
            pass
    return available


def reset_page():
    st.session_state["dataset_page_number"] = 1


def main():
    st.set_page_config(page_title="Xem dataset", page_icon="📚", layout="wide")
    st.title("Xem toàn bộ dataset")
    st.write("Duyệt câu hỏi, ngữ cảnh nguyên văn và chú thích trong các file của dự án.")
    available = sources()
    with st.sidebar:
        source = st.selectbox("Nguồn dữ liệu", list(available), key="dataset_source", on_change=reset_page)
        files = available[source]
        split = st.selectbox("Tập dữ liệu", list(files), key=f"dataset_split_{source}", on_change=reset_page)
    path = files[split]
    if not path.is_file():
        st.error(f"Không tìm thấy file: {path.relative_to(PROJECT_ROOT)}")
        st.stop()
    modified = path.stat().st_mtime_ns
    frame = read_dataset(str(path), modified)
    st.caption(f"File: {path.relative_to(PROJECT_ROOT).as_posix()} · Vị trí mẫu đếm từ 0.")
    if split == "test":
        st.warning("Nhãn test trong file chưa được xác minh. Giá trị 0/1 và chú thích hiển thị ở đây chưa được dùng làm nhãn chuẩn để đánh giá mô hình.")
    else:
        st.caption("Nhãn trong file: 0 = có thể trả lời; 1 = thiếu bằng chứng. Trang này hiển thị dữ liệu, không chạy dự đoán.")
    if source == "Bổ sung cho mô hình hiện tại":
        st.info("Gồm đoạn cắt từ train và mẫu sự kiện giả định. Các chú thích kiểm tra, nguồn gốc và bằng chứng được giữ trong từng hàng.")

    left, right = st.columns([3, 1])
    search = left.text_input("Tìm trong câu hỏi, ngữ cảnh, chủ đề hoặc ID", key="dataset_search", on_change=reset_page)
    label = right.selectbox("Lọc nhãn trong file", ["Tất cả", "0", "1"], key="dataset_label", on_change=reset_page)
    titles = sorted(frame.title.dropna().astype(str).unique()) if "title" in frame else []
    title = st.selectbox("Chủ đề", ["Tất cả"] + titles, key=f"dataset_title_{source}_{split}", on_change=reset_page)
    filtered = frame
    if title != "Tất cả":
        filtered = filtered[filtered.title == title]
    if label != "Tất cả" and "is_impossible" in filtered:
        filtered = filtered[filtered.is_impossible == int(label)]
    if search.strip():
        matches = pd.Series(False, index=filtered.index)
        for column in ("question", "context", "title", "id"):
            if column in filtered:
                matches |= filtered[column].astype(str).str.contains(search.strip(), case=False, regex=False, na=False)
        filtered = filtered[matches]
    a, b, c = st.columns(3)
    a.metric("Tổng mẫu của tập", f"{len(frame):,}")
    b.metric("Mẫu khớp bộ lọc", f"{len(filtered):,}")
    c.metric("Số chủ đề của tập", str(len(titles)) if titles else "—")
    with st.expander("Tải toàn bộ tập đang chọn"):
        st.download_button("Tải file Parquet gốc đang xem", data=path.read_bytes(),
                           file_name=f"{split}.parquet", mime="application/octet-stream")
        if st.checkbox("Chuẩn bị bản CSV để mở bằng Excel", key="dataset_prepare_csv"):
            st.download_button("Tải CSV toàn bộ tập", data=csv_bytes(str(path), modified),
                               file_name=f"{split}.csv", mime="text/csv")
        st.caption("File tải chứa toàn bộ tập đã chọn, bao gồm các mẫu ngoài bộ lọc.")
    if filtered.empty:
        st.info("Không có mẫu khớp. Hãy đổi từ khóa, nhãn hoặc chủ đề.")
        return

    left, right = st.columns(2)
    page_size = left.selectbox("Số mẫu mỗi trang", [25, 50, 100], index=1, key="dataset_page_size", on_change=reset_page)
    pages = ceil(len(filtered) / page_size)
    if "dataset_page_number" not in st.session_state or st.session_state["dataset_page_number"] > pages:
        reset_page()
    page = right.number_input("Trang", min_value=1, max_value=pages, value=None, step=1, key="dataset_page_number")
    start = (int(page) - 1) * page_size
    chunk = filtered.iloc[start:start + page_size]
    table = chunk.copy()
    table.insert(0, "dataset_row", table.index)
    for column in table.columns:
        table[column] = table[column].map(display_value)
    st.caption(f"Đang xem {start + 1}–{start + len(chunk)} / {len(filtered):,} mẫu khớp · Trang {page}/{pages}.")
    st.dataframe(table, width="stretch", hide_index=True)

    st.subheader("Đọc đầy đủ một mẫu trên trang")
    selected = st.selectbox("Chọn vị trí mẫu", list(chunk.index), key=f"dataset_row_{source}_{split}_{page}",
                            format_func=lambda i: f"#{i} — {str(frame.at[i, 'question'])[:110]}")
    row = frame.loc[selected]
    st.text_area("Câu hỏi nguyên văn", value=row.question, height=85, disabled=True)
    st.text_area("Ngữ cảnh đầy đủ", value=row.context, height=300, disabled=True)
    if "is_impossible" in row:
        st.write(f"Nhãn is_impossible trong file: **{int(row.is_impossible)}**")
    for column, heading in (("answers", "Đáp án và vị trí trong ngữ cảnh"),
                            ("plausible_answers", "Đáp án gây nhiễu trong file")):
        if column in row:
            st.write(heading)
            st.json(json.dumps(row[column], ensure_ascii=False, default=json_default))
    with st.expander("Các trường dữ liệu còn lại"):
        others = {k: v for k, v in row.items() if k not in ("question", "context", "answers", "plausible_answers")}
        st.json(json.dumps(others, ensure_ascii=False, default=json_default))


if __name__ == "__main__":
    main()
