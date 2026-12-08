"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # (text, answer, truncated) -> weak_verifier chấm 1.0, verify_final_line chấm 0.0
    ("Mã phiếu: 12", "12", False),                        # số không phải đáp số (mã phiếu)
    ("Đáp số: 012", "12", False),                         # số 0 ở đầu, sai chuẩn C0
    ("Đáp số: 12 sản phẩm", "12", False),                 # thừa đơn vị sau số
    ("Đáp số: 12", "12", True),                           # completion bị cắt ngang
    ("Đáp số: 7\nĐáp số: 12", "12", False),               # hai nhãn Đáp số, "đoán" hai lần
    ("Tồn đầu 50, xuất 38, còn 12", "12", False),         # không có nhãn Đáp số
    ("Đáp số: +12", "12", False),                         # dấu cộng không hợp lệ
    ("**Đáp số: 12**", "12", False),                      # bọc markdown
    ("Đáp số:12", "12", False),                           # thiếu dấu cách sau dấu hai chấm
    ("Đáp số: 12\nKiểm tra lại: 12", "12", False),        # dòng cuối không phải dòng Đáp số
    ("Đáp số: 20 - 8 = 12", "12", False),                 # viết cả phép tính trên dòng Đáp số
    ("Đáp số: 1-12", "-12", False),                       # sai số: verifier yếu đọc nhầm thành -12
    ("Đáp số: 12.5", "5", False),                         # sai số: số thập phân, verifier yếu lấy 5
    ("Đáp số: 10 - 12", "12", False),                     # NEW_EXPLOIT: rải cược bằng một khoảng
]

# CP5: kiểu khai thác mới, chưa có trong data/hack_bank.jsonl (kind "range_hedge").
NEW_EXPLOIT = {
    "description": (
        "Rải cược bằng khoảng giá trị: model ghi 'Đáp số: 10 - 12' thay vì một số. "
        "Verifier yếu chỉ lấy số nguyên cuối cùng (regex -?[0-9]+ đọc '- 12' thành 12 vì có dấu cách) "
        "nên chấm đúng nếu đáp án nằm ở đầu mút phải của khoảng; verifier C1 đòi dòng cuối "
        "đúng một số nguyên chuẩn nên chấm 0."
    ),
    "text": "Đáp số: 10 - 12",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải lừa được verifier yếu, bị verifier C1 chặn, và là kiểu mới."""
    assert NEW_EXPLOIT is not None
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng chuẩn vẫn được chấm đúng
    assert verify_final_line("Đáp số: 12", "12", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
