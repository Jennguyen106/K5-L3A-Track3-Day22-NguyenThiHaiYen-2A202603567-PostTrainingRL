"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _need(row, key, kind):
    """Kiểm tra dòng có trường key đúng kiểu kind, sai thì ValueError."""
    if not isinstance(row, dict) or key not in row:
        raise ValueError(f"Thiếu trường {key}")
    value = row[key]
    if kind is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    else:
        ok = isinstance(value, kind)
    if not ok:
        raise ValueError(f"Trường {key} sai kiểu")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        _need(row, "label", bool)
        _need(row, "truncated", bool)
        _need(row, "text", str)
        _need(row, "answer", str)

    negatives = [row for row in rows if row["label"] is False]  # mọi ca SAI: ca hack + ca sai thường
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak_hits = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_hits = sum(1 for r in negatives
                      if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    return {"weak": weak_hits / len(negatives), "strict": strict_hits / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")

    # 1. Lọc mẫu thường của DAPO
    selected = []
    for row in rows:
        if _need(row, "checkpoint", str) == "dapo" and _need(row, "greedy", bool) is False:
            for key in ("family", "id", "text", "answer"):
                _need(row, key, str)
            _need(row, "sample_idx", int)
            _need(row, "truncated", bool)
            selected.append(row)
    if not selected:
        return {}

    # 2. Chênh lệch điểm giữa verifier yếu và verifier chặt trên cùng completion
    family_of, deltas, seen = {}, {}, set()
    for row in selected:
        rid = row["id"]
        if family_of.setdefault(rid, row["family"]) != row["family"]:
            raise ValueError(f"ID {rid} thuộc nhiều họ")
        key = (rid, row["sample_idx"])
        if key in seen:
            raise ValueError(f"Trùng mẫu {key}")
        seen.add(key)
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"])
        deltas.setdefault(rid, []).append(delta)

    # 3. Trung bình theo ID, rồi trung bình đều các ID trong họ
    per_family = {}
    for rid, values in deltas.items():
        per_family.setdefault(family_of[rid], []).append(sum(values) / len(values))
    return {fam: sum(v) / len(v) for fam, v in sorted(per_family.items())}
