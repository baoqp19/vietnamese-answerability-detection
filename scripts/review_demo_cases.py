"""Run a manually labelled diagnostic suite against the published demo artifact.

These cases diagnose errors, never fit a model or choose a threshold. After
inspection this suite is a regression set, not an independent benchmark.
Run: python -X utf8 -m scripts.review_demo_cases
"""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd

from scripts.audit_training import challenge_cases, trace_case
from src.config import PROJECT_ROOT, PROCESSED_PATHS, SELECTED_MODEL_PATH
from src.evaluate import evaluate_predictions
from src.evidence import normalize, qtype
from src.predict import load_pipeline


def manual_cases():
    # Label 0 includes questions whose answer is explicitly "no".
    # All labels concern only the supplied text, not external world knowledge.
    groups = {
        "user_new": [
            ("Chủ nhật thư viện có mở cửa không", "Thư viện mở cửa lúc 7 giờ và đóng cửa lúc 18 giờ. Chủ nhật nghỉ", 0, "Không; Chủ nhật nghỉ."),
            ("Nam mua bao nhiêu cuốn sách", "Nam mua hai cuốn sách ở nhà sách gần trường", 0, "hai cuốn sách"),
        ],
        "direct_supported": [
            ("Lan mua bao nhiêu quả cam?", "Lan mua 5 quả cam.", 0, "5 quả cam"),
            ("Bình đến lớp lúc mấy giờ?", "Bình đến lớp lúc 7 giờ.", 0, "7 giờ"),
            ("Ai viết bài thơ Mùa Lá?", "Nhà thơ Thu Vân viết bài thơ Mùa Lá.", 0, "Thu Vân"),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Hồng ở đường Lê Lợi.", 0, "đường Lê Lợi"),
            ("Hoa đi học bằng phương tiện gì?", "Hoa đi học bằng xe đạp.", 0, "xe đạp"),
            ("Vì sao Minh nghỉ học?", "Minh nghỉ học vì bị sốt.", 0, "bị sốt"),
            ("Đội Sao được thành lập năm nào?", "Đội Sao được thành lập năm 2018.", 0, "2018"),
            ("Chiếc hộp có màu gì?", "Chiếc hộp có màu xanh.", 0, "xanh"),
        ],
        "paraphrase_supported": [
            ("Lan có bao nhiêu người anh?", "Lan có hai người anh.", 0, "hai"),
            ("Nam mua bao nhiêu cuốn sách?", "Nam mua ba cuốn sách.", 0, "ba"),
            ("Tổng số học sinh lớp 8B là bao nhiêu?", "Lớp 8B gồm bốn mươi học sinh.", 0, "bốn mươi"),
            ("Thư viện bắt đầu phục vụ lúc mấy giờ?", "Thư viện mở cửa lúc 7 giờ sáng.", 0, "7 giờ sáng"),
            ("Mai sống ở đâu?", "Nơi ở của Mai là thành phố Đà Lạt.", 0, "Đà Lạt"),
            ("Ai phụ trách câu lạc bộ?", "Câu lạc bộ do cô Hạnh quản lý.", 0, "cô Hạnh"),
            ("Tại sao đường bị ngập?", "Mưa lớn khiến đường bị ngập.", 0, "mưa lớn"),
            ("An đến trường bằng gì?", "Mỗi sáng, An đạp xe tới trường.", 0, "xe đạp"),
        ],
        "missing_attribute": [
            ("Lan mua bao nhiêu quả cam?", "Lan mua cam tại chợ sáng.", 1, "Không có số quả cam."),
            ("Bình đến lớp lúc mấy giờ?", "Bình đến lớp bằng xe buýt.", 1, "Không có giờ đến lớp."),
            ("Ai viết bài thơ Mùa Lá?", "Bài thơ Mùa Lá được xuất bản năm 2005.", 1, "Không có tác giả."),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Hồng bán đồ dùng học tập.", 1, "Không có địa chỉ."),
            ("Hoa đi học bằng phương tiện gì?", "Hoa đi học vào lúc 6 giờ.", 1, "Không có phương tiện."),
            ("Vì sao Minh nghỉ học?", "Minh nghỉ học hôm thứ hai.", 1, "Không có nguyên nhân."),
            ("Đội Sao được thành lập năm nào?", "Đội Sao có 2018 thành viên.", 1, "2018 là số thành viên, không phải năm thành lập."),
            ("Chiếc hộp có màu gì?", "Chiếc hộp có giá 50 nghìn đồng.", 1, "Không có màu sắc."),
        ],
        "wrong_entity": [
            ("Lan mua bao nhiêu quả cam?", "Mai mua 5 quả cam.", 1, "Thông tin thuộc về Mai."),
            ("Bình đến lớp lúc mấy giờ?", "Nam đến lớp lúc 7 giờ.", 1, "Thông tin thuộc về Nam."),
            ("Ai viết bài thơ Mùa Lá?", "Nhà thơ Thu Vân viết bài thơ Mùa Mưa.", 1, "Khác bài thơ."),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Lan ở đường Lê Lợi.", 1, "Khác cửa hàng."),
            ("Hoa đi học bằng phương tiện gì?", "Hương đi học bằng xe đạp.", 1, "Khác người."),
            ("Vì sao Minh nghỉ học?", "Hải nghỉ học vì bị sốt.", 1, "Khác người."),
            ("Đội Sao được thành lập năm nào?", "Đội Mây được thành lập năm 2018.", 1, "Khác đội."),
            ("Chiếc hộp có màu gì?", "Chiếc cốc có màu xanh.", 1, "Khác vật."),
        ],
        "unrelated": [
            ("Lan mua bao nhiêu quả cam?", "Thành phố vừa xây một cây cầu.", 1, "Không có Lan hoặc cam."),
            ("Bình đến lớp lúc mấy giờ?", "Cá heo là một loài động vật sống dưới nước.", 1, "Khác chủ đề."),
            ("Ai viết bài thơ Mùa Lá?", "Cửa hàng đóng cửa lúc 18 giờ.", 1, "Khác chủ đề."),
            ("Cửa hàng Hồng ở đâu?", "Lan đang đọc sách ở nhà.", 1, "Khác chủ đề."),
            ("Hoa đi học bằng phương tiện gì?", "Hoa hồng trong vườn đang nở.", 1, "Hoa hồng không cung cấp phương tiện đi học của Hoa."),
            ("Vì sao Minh nghỉ học?", "Đội bóng giành chiến thắng với tỉ số 2-0.", 1, "Khác chủ đề."),
            ("Đội Sao được thành lập năm nào?", "Bữa trưa có cơm và rau.", 1, "Khác chủ đề."),
            ("Chiếc hộp có màu gì?", "Thư viện có ba tầng.", 1, "Khác chủ đề."),
        ],
        "negation_missing": [
            ("Lan mua bao nhiêu quả cam?", "Lan không mua 5 quả cam. Số cam Lan mua chưa được công bố.", 1, "Chỉ loại trừ 5, chưa có số thật."),
            ("Bình đến lớp lúc mấy giờ?", "Bình không đến lớp lúc 7 giờ. Chưa rõ giờ Bình đến lớp.", 1, "Chưa có giờ thật."),
            ("Ai viết bài thơ Mùa Lá?", "Thu Vân không viết bài thơ Mùa Lá. Tác giả chưa được xác định.", 1, "Chưa có tác giả."),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Hồng không ở đường Lê Lợi. Chưa rõ địa chỉ cửa hàng.", 1, "Chưa có địa chỉ thật."),
            ("Hoa đi học bằng phương tiện gì?", "Hoa không đi học bằng xe đạp. Phương tiện đi học của Hoa chưa rõ.", 1, "Chưa có phương tiện thật."),
            ("Vì sao Minh nghỉ học?", "Minh nghỉ học không phải vì bị sốt. Nguyên nhân chưa được thông báo.", 1, "Chưa có nguyên nhân thật."),
            ("Đội Sao được thành lập năm nào?", "Đội Sao không được thành lập năm 2018. Năm thành lập chưa rõ.", 1, "Chưa có năm thật."),
            ("Chiếc hộp có màu gì?", "Chiếc hộp không có màu xanh. Không có thông tin về màu thật của hộp.", 1, "Chưa có màu thật."),
        ],
        "negation_answerable": [
            ("Lan có mua cam không?", "Lan không mua cam.", 0, "Không."),
            ("Chủ nhật thư viện có mở cửa không?", "Thư viện nghỉ vào Chủ nhật.", 0, "Không."),
            ("Bình có đến lớp lúc 7 giờ không?", "Bình không đến lớp lúc 7 giờ.", 0, "Không."),
            ("Thu Vân có phải tác giả bài thơ Mùa Lá không?", "Thu Vân không phải tác giả bài thơ Mùa Lá.", 0, "Không."),
            ("Cửa hàng Hồng có ở đường Lê Lợi không?", "Cửa hàng Hồng không ở đường Lê Lợi.", 0, "Không."),
            ("Chiếc hộp có màu gì?", "Chiếc hộp không có màu xanh mà có màu đỏ.", 0, "đỏ"),
            ("Đội Sao được thành lập năm nào?", "Đội Sao không thành lập năm 2018 mà thành lập năm 2020.", 0, "2020"),
            ("Hoa đi học bằng phương tiện gì?", "Hoa không đi xe đạp mà đi học bằng xe buýt.", 0, "xe buýt"),
        ],
        "distractors": [
            ("Lan mua bao nhiêu quả cam?", "Mai mua 3 quả táo. Lan mua 5 quả cam. Nam mua 8 quả quýt.", 0, "5 quả cam"),
            ("Bình đến lớp lúc mấy giờ?", "Nam đến lớp lúc 6 giờ. Bình đến lớp lúc 7 giờ.", 0, "7 giờ"),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Lan ở Huế. Cửa hàng Hồng ở Đà Nẵng.", 0, "Đà Nẵng"),
            ("Đội Sao được thành lập năm nào?", "Đội Sao có 20 thành viên. Đội Sao thành lập năm 2018.", 0, "2018"),
            ("Lan mua bao nhiêu quả cam?", "Lan mua táo. Mai mua 5 quả cam.", 1, "Không có số cam của Lan."),
            ("Bình đến lớp lúc mấy giờ?", "Bình đến lớp bằng xe buýt. Nam đến lớp lúc 7 giờ.", 1, "Giờ thuộc về Nam."),
            ("Cửa hàng Hồng ở đâu?", "Cửa hàng Hồng bán sách. Cửa hàng Lan ở Đà Nẵng.", 1, "Địa chỉ thuộc về cửa hàng Lan."),
            ("Đội Sao được thành lập năm nào?", "Đội Sao có 2018 thành viên. Đội Mây thành lập năm 2020.", 1, "Không có năm thành lập Đội Sao."),
        ],
    }
    rows = []
    for group, cases in groups.items():
        for i, (question, context, label, rationale) in enumerate(cases, 1):
            rows.append(dict(case_id=f"{group}_{i:02}", group=group, question=question,
                             context=context, y_true=label, rationale=rationale))
    return pd.DataFrame(rows)


def main():
    model = load_pipeline(SELECTED_MODEL_PATH)
    before = hashlib.sha256(SELECTED_MODEL_PATH.read_bytes()).hexdigest()
    frame = manual_cases()
    # Require actual Unicode input; PowerShell legacy text pipes can corrupt it.
    assert "Chủ nhật" in frame.question.iloc[0] and "hai" in frame.context.iloc[1]
    known = pd.DataFrame(challenge_cases(), columns=["case_id", "question", "context", "y_true"])
    known["group"], known["rationale"] = "known_regression", "Previously observed diagnostic case"
    frame = pd.concat([frame, known], ignore_index=True)
    inputs = frame[["question", "context"]]
    frame["y_pred"] = model.predict(inputs)
    frame["probability_unanswerable"] = model.predict_proba(inputs)[:, 1]
    frame["correct"] = frame.y_true == frame.y_pred
    # Check exact normalized pairs against all data actually used by the run.
    selection = json.loads((SELECTED_MODEL_PATH.parent / "selection.json").read_text(encoding="utf-8"))
    training = [PROCESSED_PATHS["train"]]
    augmentation = Path(selection["augmentation"]["directory"])
    training += [augmentation / "train_crops.parquet", augmentation / "train_controlled.parquet"]
    train_pairs = set()
    for path in training:
        part = pd.read_parquet(path, columns=["question", "context"])
        train_pairs.update(zip(part.question.map(normalize), part.context.map(normalize)))
    frame["exact_training_pair"] = [
        (normalize(q), normalize(c)) in train_pairs for q, c in zip(frame.question, frame.context)]
    groups = {name: {"correct": int(part.correct.sum()), "total": len(part),
                     "accuracy": float(part.correct.mean())}
              for name, part in frame.groupby("group", sort=False)}
    output = Path("results/metrics/manual_review") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output.mkdir(parents=True, exist_ok=False)
    frame.to_csv(output / "predictions.csv", index=False, encoding="utf-8-sig")
    frame.to_json(output / "predictions.json", orient="records", force_ascii=False, indent=2)
    fresh = frame[frame.group != "known_regression"]
    metrics = evaluate_predictions(fresh.y_true, fresh.y_pred)
    summary = dict(model_sha256=before, model_name=selection["name"], threshold=float(model.threshold),
                   groups=groups, fresh_case_metrics=metrics,
                   exact_training_pairs=int(fresh.exact_training_pair.sum()),
                   limitations="Handwritten diagnostic cases, not random real-world accuracy or an independent test after inspection. No fitting or threshold tuning.")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    traces = []
    for row in frame[~frame.correct].head(8).itertuples():
        trace = trace_case(model, row.question, row.context)
        trace.update(case_id=row.case_id, expected_label=int(row.y_true), rationale=row.rationale)
        traces.append(trace)
    (output / "failure_traces.json").write_text(json.dumps(traces, ensure_ascii=False, indent=2), encoding="utf-8")
    # Same artifact through the actual Streamlit form, to distinguish a UI bug
    # from model errors. AppTest runs the app without requiring a browser.
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(PROJECT_ROOT / "demo/app.py"), default_timeout=30).run()
    assert not app.exception
    ui_results = []
    for row in frame[frame.group == "user_new"].itertuples():
        app.text_area(key="question").set_value(row.question)
        app.text_area(key="context").set_value(row.context)
        app.button[0].click().run()
        assert not app.exception
        messages = [element.value for element in list(app.warning) + list(app.success)
                    if element.value.startswith("Mô hình dự đoán:")]
        assert len(messages) == 1
        assert ("Không đủ bằng chứng" in messages[0]) == bool(row.y_pred)
        ui_results.append(dict(case_id=row.case_id, displayed_prediction=messages[0],
                               metrics=[dict(label=m.label, value=m.value) for m in app.metric]))
    (output / "ui_verification.json").write_text(json.dumps(ui_results, ensure_ascii=False, indent=2), encoding="utf-8")
    # Diagnostic variants are observed only, never used for fitting/tuning.
    probes = pd.DataFrame([
        ("word_number", "Nam mua bao nhiêu cuốn sách", "Nam mua hai cuốn sách ở nhà sách gần trường"),
        ("digit_number", "Nam mua bao nhiêu cuốn sách", "Nam mua 2 cuốn sách ở nhà sách gần trường"),
        ("word_number_short", "Nam mua bao nhiêu cuốn sách", "Nam mua hai cuốn sách."),
        ("digit_number_short", "Nam mua bao nhiêu cuốn sách", "Nam mua 2 cuốn sách."),
        ("library_rest", "Chủ nhật thư viện có mở cửa không", "Thư viện mở cửa lúc 7 giờ và đóng cửa lúc 18 giờ. Chủ nhật nghỉ"),
        ("library_explicit_no", "Chủ nhật thư viện có mở cửa không", "Thư viện không mở cửa vào Chủ nhật."),
        ("library_positive", "Chủ nhật thư viện có mở cửa không", "Thư viện mở cửa vào Chủ nhật."),
        ("library_hay_khong", "Chủ nhật thư viện có mở cửa hay không", "Thư viện không mở cửa vào Chủ nhật."),
    ], columns=["probe", "question", "context"])
    probes["y_pred"] = model.predict(probes[["question", "context"]])
    probes["probability_unanswerable"] = model.predict_proba(probes[["question", "context"]])[:, 1]
    vectorizer = model.estimator_.named_steps["features"]
    probes["question_type"] = [
        (list(vectorizer.question_types_) + [("other", "")])[qtype(normalize(q), vectorizer.question_types_)][0]
        for q in probes.question]
    probes.to_json(output / "diagnostic_variants.json", orient="records", force_ascii=False, indent=2)
    assert hashlib.sha256(SELECTED_MODEL_PATH.read_bytes()).hexdigest() == before
    print("REPORT", output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("USER CASES")
    print(frame[frame.group == "user_new"].to_json(orient="records", force_ascii=False, indent=2))
    print("FAILURES")
    print(frame[~frame.correct][["case_id", "question", "context", "y_true", "probability_unanswerable"]].to_json(orient="records", force_ascii=False, indent=2))


if __name__ == "__main__":
    main()
