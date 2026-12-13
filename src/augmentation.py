"""Auditable short-context data from training annotations and controlled facts.

Gold-span crops inherit source labels: their checks are mechanical, not a new
human semantic annotation. Controlled facts have explicit evidence/rationales.
No validation/test input or user regression example is used for augmentation.
"""

import hashlib
import re

import numpy as np
import pandas as pd

from src.data import extract_labels
from src.evidence import content_tokens, normalize


def pair_key(question, context):
    return hashlib.sha256((normalize(question) + "\0" + normalize(context)).encode("utf-8")).hexdigest()


def annotated_crops(frame, limit=6000, seed=42):
    """Shorten train rows while retaining exact positive evidence or a negative source label.

    Positive crops include the answer sentence and one neighbor on each side;
    reject crops losing any content anchor from the question that the full
    context contained. Resolve known off-by-one offsets by locating answer text.
    """
    labels = extract_labels(frame)
    rng = np.random.default_rng(seed)
    records = []
    for position in rng.permutation(len(frame)):
        row = frame.iloc[position]
        sentences = list(re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", row.context))
        if not sentences:
            continue
        label = int(labels[position])
        evidence, selected = "", None
        if label == 0:
            annotation = row.get("answers")
            answers = annotation.get("text", []) if isinstance(annotation, dict) else []
            answers = [a for a in answers if isinstance(a, str) and a.strip() and a in row.context]
            if not answers:
                continue
            evidence = answers[0]
            offset = row.context.find(evidence)
            for j, sentence in enumerate(sentences):
                if sentence.start() <= offset and offset + len(evidence) <= sentence.end():
                    lo, hi = max(0, j - 1), min(len(sentences) - 1, j + 1)
                    selected = row.context[sentences[lo].start():sentences[hi].end()].strip()
                    break
            if selected is None or evidence not in selected:
                continue
            anchors = content_tokens(normalize(row.question)) & content_tokens(normalize(row.context))
            if not anchors.issubset(content_tokens(normalize(selected))):
                continue
        else:
            qtokens = content_tokens(normalize(row.question))
            best = max(sentences, key=lambda s: len(qtokens & content_tokens(normalize(s.group()))))
            selected = best.group().strip()
        if not selected or len(selected) >= len(row.context) or len(selected) > 450:
            continue
        records.append({
            "question": row.question, "context": selected, "is_impossible": label,
            "source_kind": "annotation_crop", "source_row": int(position),
            "source_context_sha256": hashlib.sha256(row.context.encode("utf-8")).hexdigest(),
            "evidence": evidence,
            "rationale": "Exact gold answer and available question anchors retained with neighbor sentences"
            if label == 0 else "Source annotated unanswerable; retain its closest sentence",
            "verification": "mechanical_evidence_check_with_inherited_source_label",
            "group": "source:" + hashlib.sha256(row.context.encode("utf-8")).hexdigest(),
        })
        if len(records) >= limit:
            break
    return pd.DataFrame(records)


def controlled_facts(split="train", seed=42):
    """Generate self-contained facts and checked counterfactual pairs.

    Train/dev/evaluation use disjoint fictional entities and question phrasing.
    These are a controlled coverage suite, not an independent real-world gold set.
    """
    if split not in ("train", "dev", "evaluation"):
        raise ValueError("Unknown controlled data split.")
    rng = np.random.default_rng(seed + {"train": 0, "dev": 1, "evaluation": 2}[split])
    names = {
        "train": ["Tre Xanh", "Ánh Sao", "Bình Minh", "Hải Âu", "Sao Bắc", "Mây Trắng", "Trúc Mai", "Thanh Sơn", "Vạn Phúc", "Đông Phong", "Ngọc Lan", "Thiên Thanh", "An Lạc", "Sơn Hà", "Hướng Dương", "Lam Giang"],
        "dev": ["Sông Trăng", "Đồi Thông", "Ngọc Biển", "Nắng Hạ"],
        "evaluation": ["Bạch Dương", "Kim Ngân", "Hồng Phúc", "Trường Hải", "Đại Ngàn", "Hoa Nắng"],
    }[split]
    places = ["Huế", "Đà Lạt", "Hải Phòng", "Cần Thơ", "Quy Nhơn", "Nam Định"]
    people = ["bà Thảo", "ông Khang", "bà Hạnh", "ông Đức", "bà Linh", "ông Phúc"]
    nouns = ["nhân viên", "thành viên", "học sinh", "chi nhánh", "dân tộc"]
    records = []
    for i, name in enumerate(names):
        for j, noun in enumerate(nouns):
            subject = ("Quốc gia giả định " if noun == "dân tộc" else "Tổ chức ") + name
            other = ("Quốc gia giả định " if noun == "dân tộc" else "Tổ chức ") + names[(i + 1) % len(names)]
            number, year = int(rng.integers(12, 97)), int(rng.integers(1965, 2025))
            place, person = places[(i + j) % len(places)], people[(i + 2 * j) % len(people)]
            count = f"{subject} có {number} {noun}."
            time = f"{subject} được thành lập năm {year}."
            location = f"{subject} đặt trụ sở tại {place}."
            leader = f"{person.capitalize()} là người phụ trách {subject}."
            qcount = {
                "train": f"{subject} có bao nhiêu {noun}?",
                "dev": f"Số lượng {noun} của {subject} là bao nhiêu?",
                "evaluation": f"{subject} có tổng cộng bao nhiêu {noun}?",
            }[split]
            qyear = f"{subject} được thành lập năm nào?" if split != "evaluation" else f"Năm nào {subject} được thành lập?"
            qwhere = f"{subject} đặt trụ sở ở đâu?" if split != "evaluation" else f"Trụ sở của {subject} ở đâu?"
            qwho = f"Ai là người phụ trách {subject}?" if split != "evaluation" else f"Người nào phụ trách {subject}?"
            if split == "train":
                qcount = [qcount, f"Có bao nhiêu {noun} thuộc {subject}?",
                          f"{subject} hiện có mấy {noun}?"][(i + j) % 3]
                qyear = [qyear, f"Vào năm nào {subject} ra đời?",
                         f"Thời điểm thành lập {subject} là năm nào?"][(i + j) % 3]
                qwhere = [qwhere, f"{subject} có trụ sở tại địa điểm nào?",
                          f"{subject} nằm tại nơi nào?"][(i + j) % 3]
                qwho = [qwho, f"Ai phụ trách {subject}?", f"{subject} do ai phụ trách?"][(i + j) % 3]
            examples = [
                ("supported", qcount, count, 0, str(number)),
                ("missing_attribute", qcount, time, 1, ""),
                ("unrelated", qcount, f"Một chiếc xe màu xanh vừa đi qua con đường.", 1, ""),
                ("wrong_entity", qcount, f"{other} có {number} {noun}.", 1, ""),
                ("negation", qcount, f"Chưa có thông tin về số {noun} của {subject}.", 1, ""),
                ("supported", qyear, time, 0, str(year)),
                ("missing_attribute", qyear, count, 1, ""),
                ("wrong_entity", qyear, f"{other} được thành lập năm {year}.", 1, ""),
                ("negation", qyear, f"Năm thành lập của {subject} chưa được xác định.", 1, ""),
                ("supported", qwhere, location, 0, place),
                ("missing_attribute", qwhere, leader, 1, ""),
                ("wrong_entity", qwhere, f"{other} đặt trụ sở tại {place}.", 1, ""),
                ("negation", qwhere, f"{subject} không đặt trụ sở tại {place}. Chưa rõ trụ sở ở đâu.", 1, ""),
                ("supported", qwho, leader, 0, person.capitalize()),
                ("missing_attribute", qwho, location, 1, ""),
                ("wrong_entity", qwho, f"{person.capitalize()} là người phụ trách {other}.", 1, ""),
                ("negation", qwho, f"Chưa rõ ai là người phụ trách {subject}.", 1, ""),
                # Negative information can answer a yes/no question: do not learn a blanket negation rule.
                ("supported_negation", f"{subject} có đặt trụ sở tại {place} hay không?",
                 f"{subject} không đặt trụ sở tại {place}.", 0, f"không đặt trụ sở tại {place}"),
                ("supported", f"Tên người phụ trách {subject} là gì?", leader, 0, person.capitalize()),
                ("missing_attribute", f"Tên người phụ trách {subject} là gì?", time, 1, ""),
            ]
            if noun == "dân tộc":
                capital_question = f"Thủ đô của {subject} là thành phố nào?"
                examples.extend([
                    ("supported", capital_question, f"{place} là thủ đô của {subject}.", 0, place),
                    ("missing_attribute", capital_question, count, 1, ""),
                    ("wrong_entity", capital_question, f"{place} là thủ đô của {other}.", 1, ""),
                ])
            for category, question, context, label, evidence in examples:
                if label == 0 and evidence not in context:
                    raise ValueError("Positive controlled example lost its evidence.")
                records.append({
                    "question": question, "context": context, "is_impossible": label,
                    "source_kind": "controlled_fact", "source_row": -1,
                    "evidence": evidence, "category": category,
                    "rationale": f"Controlled single-subject fact; {category}; label concerns only supplied evidence",
                    "verification": "reviewed_template_and_exact_evidence_assertion",
                    "group": f"controlled:{split}:{name}", "split": split,
                })
    result = pd.DataFrame(records).drop_duplicates(["question", "context"]).reset_index(drop=True)
    # Some variants intentionally use lower case, like ordinary demo inputs.
    if split == "train":
        lowered = result.iloc[::3].copy()
        for column in ("question", "context", "evidence"):
            lowered[column] = lowered[column].str.lower()
        result = pd.concat([result, lowered], ignore_index=True).drop_duplicates(["question", "context"])
    return result.reset_index(drop=True)


def exclude_pairs(frame, excluded):
    """Exclude exact normalized evaluation pairs from training, including user regressions."""
    return frame.loc[[pair_key(q, c) not in excluded for q, c in zip(frame.question, frame.context)]].reset_index(drop=True)
