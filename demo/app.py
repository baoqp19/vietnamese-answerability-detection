"""Chạy: python -X utf8 -m streamlit run demo/app.py"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.config import BASELINE_MODEL_PATH, MODELS_DIR, RESULTS_DIR, SELECTED_MODEL_PATH
from src.predict import load_pipeline, predict_answerability


@st.cache_resource
def cached_model(path, modified_ns):
    return load_pipeline(path)


def main():
    st.set_page_config(page_title="Khả năng trả lời · Tiếng Việt", page_icon="📖", layout="centered")
    st.title("Câu hỏi này có thể trả lời?")
    st.write("Nhập câu hỏi và đoạn văn để mô hình phân loại khả năng trả lời từ ngữ cảnh.")
    st.caption("Ứng dụng phân loại bằng chứng, không sinh câu trả lời. Dự đoán có thể sai.")
    options = {"Mô hình được chọn trên validation": SELECTED_MODEL_PATH,
               "Baseline · Logistic Regression": BASELINE_MODEL_PATH,
               "Baseline · Naive Bayes": MODELS_DIR / "experiments" / "baseline_nb" / "pipeline.joblib",
               "Baseline · Linear SVM": MODELS_DIR / "experiments" / "baseline_svm" / "pipeline.joblib"}
    with st.sidebar:
        st.header("Mô hình")
        available = {name: path for name, path in options.items() if path.is_file()}
        if not available:
            st.error("Chưa có mô hình đã huấn luyện.")
            st.code("python -X utf8 -m scripts.run_experiments")
            st.stop()
        choice = st.selectbox("Chọn mô hình", list(available), key="model_choice")
        model_path = available[choice]
        if choice == "Mô hình được chọn trên validation":
            selection_path = RESULTS_DIR / "metrics" / "experiments" / "selection.json"
            if selection_path.is_file():
                try:
                    selection = json.loads(selection_path.read_text(encoding="utf-8"))
                    st.write(f"Cấu hình: {selection['name']}")
                    st.metric("Macro-F1 validation", f"{selection['validation_metrics']['macro_f1']:.2%}")
                except (OSError, ValueError, KeyError):
                    st.info("Không đọc được báo cáo validation.")
        st.caption("Validation dùng để chọn mô hình và ngưỡng; điểm này chưa phải kết quả test độc lập.")
    try:
        pipeline = cached_model(str(model_path), model_path.stat().st_mtime_ns)
    except Exception as error:
        st.error(f"Không tải được mô hình: {error}")
        st.info("Kiểm tra dependencies và huấn luyện lại bằng scripts.run_experiments.")
        st.stop()
    with st.form("prediction_form"):
        question = st.text_area("Câu hỏi", placeholder="Thủ đô của Việt Nam là gì?", height=90, key="question")
        context = st.text_area("Ngữ cảnh", placeholder="Hà Nội là thủ đô của Việt Nam.", height=200, key="context")
        submitted = st.form_submit_button("Phân loại", type="primary")
    if submitted:
        if not question.strip() or not context.strip():
            st.warning("Hãy nhập đầy đủ câu hỏi và ngữ cảnh.")
        else:
            try:
                with st.spinner("Đang phân loại…"):
                    result = predict_answerability(question, context, pipeline)
                st.subheader("Kết quả phân loại")
                if result["label"]:
                    st.warning(result["label_vi"])
                else:
                    st.success(result["label_vi"])
                if "probability_unanswerable" in result:
                    st.metric("Xác suất mô hình gán cho lớp thiếu bằng chứng",
                              f"{result['probability_unanswerable']:.1%}")
                    st.caption("Xác suất chưa được kiểm định calibration; nhãn dùng ngưỡng đã lưu trong mô hình.")
                elif "decision_score" in result:
                    st.metric("Điểm quyết định cho lớp thiếu bằng chứng", f"{result['decision_score']:.3f}")
                    st.caption("Đây là điểm SVM, không phải xác suất.")
                if "decision_threshold" in result:
                    st.caption(f"Ngưỡng quyết định: {result['decision_threshold']:.3f}")
            except (ValueError, TypeError, RuntimeError) as error:
                st.error(f"Không thể dự đoán: {error}")


if __name__ == "__main__":
    main()
