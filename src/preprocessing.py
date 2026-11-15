"""Tiền xử lý tiếng Việt dùng chung cho dữ liệu và sklearn Pipeline."""

from dataclasses import dataclass
from functools import lru_cache
import unicodedata

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.config import TEXT_COLUMNS


@dataclass(frozen=True)
class PreprocessingConfig:
    """Mặc định chỉ chuẩn hóa NFC/khoảng trắng, giữ nguyên chữ hoa."""

    unicode_nfc: bool = True
    normalize_whitespace: bool = True
    lowercase: bool = False
    word_segmentation: bool = False

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} phải là boolean.")
        if self.word_segmentation and not self.unicode_nfc:
            raise ValueError("Tách từ underthesea yêu cầu unicode_nfc=True để bảo toàn dấu.")


PREPROCESSING_PRESETS = {
    "raw": PreprocessingConfig(unicode_nfc=False, normalize_whitespace=False),
    "normalized": PreprocessingConfig(),
    "lowercase": PreprocessingConfig(lowercase=True),
    "segmented": PreprocessingConfig(word_segmentation=True),
    "segmented_lowercase": PreprocessingConfig(word_segmentation=True, lowercase=True),
}
PREPROCESSED_COLUMNS = tuple(f"{column}_preprocessed" for column in TEXT_COLUMNS)


@lru_cache(maxsize=1)
def _get_word_tokenize():
    # Không cần import/tải bộ tách từ khi chạy baseline không tách từ.
    try:
        from underthesea import word_tokenize
    except ImportError as error:
        raise RuntimeError(
            "Không thể tải underthesea. Cài dependencies bằng "
            "python -m pip install -r requirements.txt trước khi bật tách từ."
        ) from error
    return word_tokenize


def _restore_segmented_characters(source: str, segmented: str) -> str:
    """Giữ ranh giới từ nhưng khôi phục Ð/ð bị tokenizer tự đổi thành Đ/đ.

    Đối chiếu tuần tự mọi ký tự, chỉ cho phép thêm khoảng trắng và '_'.
    Nếu tokenizer làm mất/đổi ký tự khác, dừng thay vì âm thầm mất nội dung.
    Dấu '_' vốn có trong nguồn cũng phải được tiêu thụ và bảo toàn.
    """
    characters = iter(character for character in source if not character.isspace())
    expected = next(characters, None)
    output = []
    for character in segmented:
        if character.isspace() or (character == "_" and expected != "_"):
            output.append(character)
            continue
        if not (
            character == expected
            or (expected == "Ð" and character == "Đ")
            or (expected == "ð" and character == "đ")
        ):
            raise ValueError("Bộ tách từ thay đổi nội dung ký tự; không chấp nhận kết quả mất dữ liệu.")
        output.append(expected)
        expected = next(characters, None)
    if expected is not None:
        raise ValueError("Bộ tách từ làm mất ký tự; không chấp nhận kết quả mất dữ liệu.")
    return "".join(output)


def preprocess_text(text: str, config: PreprocessingConfig | None = None) -> str:

    """NFC → khoảng trắng → tách từ → lowercase; không bỏ dấu/stopword/số.

    Tách từ dùng underthesea format='text', use_token_normalize=False để không
    sửa cách đặt dấu/chính tả. Từ nhiều âm tiết nối bằng '_'.
    Lowercase thực hiện sau tách từ để bộ tách từ nhận văn bản còn chữ hoa.
    """

    if not isinstance(text, str):
        raise TypeError("Văn bản phải là chuỗi; không tự chuyển giá trị thiếu thành chữ.")
    if config is None:
        config = PreprocessingConfig()
    if not isinstance(config, PreprocessingConfig):
        raise TypeError("config phải là PreprocessingConfig.")
    if config.unicode_nfc:
        text = unicodedata.normalize("NFC", text)
    if config.normalize_whitespace:
        text = " ".join(text.split())
    if config.word_segmentation and text.strip():
        segmented = _get_word_tokenize()(text, format="text", use_token_normalize=False)
        text = _restore_segmented_characters(text, segmented)
    if config.lowercase:
        text = text.lower()
    return text


def _validate_text_frame(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Đầu vào phải là pandas DataFrame có question và context.")
    if not frame.columns.is_unique:
        raise ValueError("Tên cột đầu vào phải duy nhất.")
    missing = [column for column in TEXT_COLUMNS if column not in frame]
    if missing:
        raise ValueError(f"Thiếu cột văn bản: {', '.join(missing)}.")
    for column in TEXT_COLUMNS:
        values = frame[column].dropna()
        if not values.map(lambda value: isinstance(value, str)).all():
            raise ValueError(f"Cột {column} chứa giá trị không phải chuỗi.")


class VietnameseTextPreprocessor(TransformerMixin, BaseEstimator):
    """Transformer không học từ vựng/nhãn; chỉ trả hai cột đầu vào mô hình.

    Giữ vị trí và index, kể cả giá trị thiếu. Validation đầu vào mô hình có
    thể từ chối thiếu/rỗng ở bước dự đoán; transformer không tự loại hàng.
    """

    def __init__(self, config: PreprocessingConfig | None = None):
        self.config = config

    def fit(self, X: pd.DataFrame, y=None):
        _validate_text_frame(X)
        if self.config is not None and not isinstance(self.config, PreprocessingConfig):
            raise TypeError("config phải là PreprocessingConfig.")
        self.is_fitted_ = True
        return self


    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "is_fitted_")
        _validate_text_frame(X)
        result = X.loc[:, list(TEXT_COLUMNS)].copy()
        # Cache cục bộ giúp ngữ cảnh dùng chung không bị tách từ nhiều lần.
        # Cache không được lưu trong artifact và không tồn tại qua các split.
        process = lru_cache(maxsize=8192)(lambda text: preprocess_text(text, self.config))
        for column in TEXT_COLUMNS:
            result[column] = result[column].map(process, na_action="ignore")
        return result


def preprocess_frame(
    frame: pd.DataFrame, config: PreprocessingConfig | None = None,
) -> pd.DataFrame:
    """Giữ toàn bộ cột gốc, thêm question_preprocessed/context_preprocessed.

    Không yêu cầu nhãn, không lọc/đổi thứ tự hàng, không ghi đè cột đã có.
    Các answer_start vẫn tham chiếu context gốc, không phải cột đã xử lý.
    """
    _validate_text_frame(frame)
    collisions = [column for column in PREPROCESSED_COLUMNS if column in frame]
    if collisions:
        raise ValueError(f"Cột đầu ra đã tồn tại: {', '.join(collisions)}.")
    transformed = VietnameseTextPreprocessor(config).fit_transform(frame)
    result = frame.copy()
    for source, destination in zip(TEXT_COLUMNS, PREPROCESSED_COLUMNS):
        result[destination] = transformed[source]
    return result
