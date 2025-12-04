import json
from pathlib import Path

# -------------------------------
# 1) label_id → task 映射表
# -------------------------------
label_to_task = {
    # move_object
    93: "move_object", 94: "move_object", 86: "move_object", 87: "move_object",
    35: "move_object", 34: "move_object", 40: "move_object", 42: "move_object",
    39: "move_object", 36: "move_object", 37: "move_object", 38: "move_object",
    100: "move_object", 55: "move_object", 122: "move_object",
    41: "move_object", 44: "move_object",

    # drop_object
    12: "drop_object", 10: "drop_object", 8: "drop_object", 9: "drop_object",
    11: "drop_object", 28: "drop_object", 31: "drop_object",
    99: "drop_object", 110: "drop_object", 113: "drop_object",
    115: "drop_object", 134: "drop_object", 135: "drop_object",

    # cover_object
    6: "cover_object", 112: "cover_object", 109: "cover_object",
    108: "cover_object", 127: "cover_object", 171: "cover_object",
    48: "cover_object", 144: "cover_object",

    # open_object
    46: "open_object", 67: "open_object",

    # close_object
    5: "close_object", 66: "close_object",

    # pick & place
    47: "pick_place_object", 103: "pick_place_object",
    104: "pick_place_object", 105: "pick_place_object",
    107: "pick_place_object", 118: "pick_place_object",
    119: "pick_place_object",

    # push / pull
    95: "push_pull_object", 96: "push_pull_object",

    # rotate / twist
    164: "rotate_object", 139: "rotate_object", 140: "rotate_object",
    58: "rotate_object", 170: "rotate_object", 84: "rotate_object",

    # deform
    2: "deform_object", 3: "deform_object",
    143: "deform_object", 149: "deform_object",
    150: "deform_object", 169: "deform_object",

    # insert
    106: "insert_object", 49: "insert_object", 145: "insert_object",

    # remove
    148: "remove_object", 89: "remove_object", 121: "remove_object",

    # collision
    131: "collide_object", 132: "collide_object",
    133: "collide_object", 15: "collide_object",

    # pour
    59: "pour_object", 60: "pour_object", 61: "pour_object",
    62: "pour_object", 138: "pour_object",

    # camera
    32: "camera_motion", 165: "camera_motion", 166: "camera_motion",
    167: "camera_motion", 168: "camera_motion",
}

default_task = "other_object"


# -------------------------------------------------------
# 2) 主函数：读 jsonl → 分类 → 保存多 jsonl 文件
# -------------------------------------------------------
def classify_jsonl(input_path, output_dir):
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # task: list[items]
    grouped = {}

    print(f"Reading: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            lid = item["label_id"]

            task = label_to_task.get(lid, default_task)

            # 添加任务字段
            item["task"] = task

            if task not in grouped:
                grouped[task] = []

            grouped[task].append(item)

    # 写入不同 jsonl 文件
    for task, items in grouped.items():
        out_file = output_dir / f"{task}.jsonl"
        with open(out_file, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

        print(f"Saved {len(items)} items to {out_file}")

    print("Done!")


# ----------------------------------------------------
# 3) 运行示例（修改成你的 jsonl 路径即可）
# ----------------------------------------------------
if __name__ == "__main__":
    classify_jsonl(
        input_path="/lixiang/project/huxing/dl/final/data/validation.jsonl",     # ← 修改这里
        output_dir="/lixiang/project/huxing/dl/final/data/classified_data/validation"      # 输出目录
    )
