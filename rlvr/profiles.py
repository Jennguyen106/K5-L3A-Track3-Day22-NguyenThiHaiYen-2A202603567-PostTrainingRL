"""Build default GRPO and DAPO trainer configuration."""

import copy

# Khóa hạ tầng chung cho cả GRPO và DAPO (khớp tests/fixtures/cp3/profile_fields.json)
_SHARED = {
    "beta": 0.0,                                     # không dùng KL penalty (giống DAPO)
    "chat_template_kwargs": {"enable_thinking": False},
    "gradient_accumulation_steps": 4,
    "gradient_checkpointing": True,
    "importance_sampling_level": "token",
    "learning_rate": 2e-05,
    "logging_steps": 1,
    "max_completion_length": 128,                    # giới hạn 128 token
    "max_steps": 60,                                 # train 60 bước
    "num_generations": 8,                            # G = 8 câu trả lời mỗi câu hỏi
    "num_iterations": 2,                             # mỗi rollout dùng cho 2 lần cập nhật
    "optim": "adamw_torch",
    "per_device_train_batch_size": 8,                # 8 x 4 = 32 mẫu/bước = 4 nhóm x 8
    "remove_unused_columns": False,
    "report_to": "none",
    "scale_rewards": "group",                        # advantage chia std của nhóm
    "temperature": 0.8,
    "top_k": 0,
    "top_p": 1.0,
    "use_vllm": False,
}

# Bốn khóa riêng: đây là chỗ GRPO và DAPO khác nhau
_SPECIFIC = {
    "grpo": {
        "loss_type": "grpo",                 # gộp loss theo từng completion
        "epsilon": 0.2,                      # clip đối xứng [0.8; 1.2]
        "epsilon_high": 0.2,
        "mask_truncated_completions": False,
    },
    "dapo": {
        "loss_type": "dapo",                 # gộp loss theo từng token (DAPO ③)
        "epsilon": 0.2,                      # Clip-Higher [0.8; 1.28] (DAPO ①)
        "epsilon_high": 0.28,
        "mask_truncated_completions": True,  # bỏ completion bị cắt khỏi loss (DAPO ④)
    },
}

_REWARDS = {
    "grpo": ["correctness_reward", "format_reward"],
    "dapo": ["correctness_reward", "format_reward", "overlong_penalty"],  # thêm phạt mềm độ dài
}


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name, out_dir, seed -> ValueError.
    # 2. config = bản sao các khóa chung trong tests/fixtures/cp3/profile_fields.json
    # 3. Thêm output_dir, seed, fp16=False, bf16=False.
    # 4. Thêm bốn khóa riêng theo name (loss_type, epsilon, epsilon_high,
    #    mask_truncated_completions) theo những gì bạn hiểu về GRPO và DAPO.
    if name not in _SPECIFIC:
        raise ValueError("name phải là grpo hoặc dapo")
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là str khác rỗng")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed phải là int không âm")

    config = copy.deepcopy(_SHARED)  # bản sao mới mỗi lần gọi
    config.update({"output_dir": out_dir, "seed": seed, "fp16": False, "bf16": False})
    config.update(_SPECIFIC[name])
    assert config["per_device_train_batch_size"] * config["gradient_accumulation_steps"] % config["num_generations"] == 0
    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra name -> ValueError.
    # 2. names = các callback reward của profile, theo thứ tự trong rlvr/rewards.py
    # 3. return names, [1.0] * len(names)
    if name not in _REWARDS:
        raise ValueError("name phải là grpo hoặc dapo")
    names = list(_REWARDS[name])
    return names, [1.0] * len(names)
