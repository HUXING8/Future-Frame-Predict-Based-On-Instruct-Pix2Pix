import json
import os

def process_ssv2_dataset(labels_path, data_path, output_path, filter_labels=None):
    """
    处理 Something-Something V2 数据集，并以紧凑的 JSON Lines 格式输出。
    
    1. 去除 template 中的括号
    2. 匹配 label ID 并添加 'label_id' 字段
    3. (可选) 根据 filter_labels 筛选特定类别
    """
    
    # --- 1. 加载数据 ---
    print(f"正在加载 Labels: {labels_path}")
    try:
        with open(labels_path, 'r', encoding='utf-8') as f:
            labels_map = json.load(f)
    except FileNotFoundError:
        print(f"错误：找不到文件 {labels_path}，请检查路径。")
        return
    
    print(f"正在加载 Data: {data_path}")
    try:
        with open(data_path, 'r', encoding='utf-8') as f:
            data_items = json.load(f)
    except FileNotFoundError:
        print(f"错误：找不到文件 {data_path}，请检查路径。")
        return

    processed_data_list = []
    success_count = 0
    skipped_count = 0

    print(f"开始处理 {len(data_items)} 条数据...")
    
    # --- 2. 核心处理循环：匹配 ID 和筛选 ---
    for item in data_items:
        template = item.get('template', '')
        
        # [关键步骤] 去掉方括号，变成标准的类别名
        clean_name = template.replace('[', '').replace(']', '')
        
        # 查找对应的 ID
        if clean_name in labels_map:
            # 筛选逻辑
            if filter_labels and clean_name not in filter_labels:
                skipped_count += 1
                continue
            
            # 获取 ID 并转为整数
            label_id = int(labels_map[clean_name])
            
            # 将 label_id 写入数据项
            item['label_id'] = label_id
            
            processed_data_list.append(item)
            success_count += 1
        else:
            # 极少数未匹配项
            skipped_count += 1
            # print(f"[Warning] 找不到对应的 Label: {clean_name}") 

    # --- 3. 保存结果：使用 JSON Lines (JSONL) 紧凑格式 ---
    print(f"正在保存结果到 {output_path} (JSON Lines 格式)...")
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in processed_data_list:
            # 使用 json.dumps() 并且不设置 indent 参数，实现紧凑的单行 JSON
            json_line = json.dumps(item, ensure_ascii=False)
            f.write(json_line + '\n')
    
    print("-" * 30)
    print(f"处理完成！")
    print(f"输入文件: {data_path}")
    print(f"输出文件格式: JSON Lines (每行一条记录)")
    print(f"保留数据: {success_count} 条")
    print(f"跳过/过滤: {skipped_count} 条")


# ================= 配置区域 =================

# 1. 设置文件路径
labels_file = 'dataset/something-something-v2-labels.json'
input_file = 'dataset/something-something-v2-train.json'
output_file = 'dataset/train.jsonl'

# 2. 定义想要的类别
# 如果想要所有类别，请把下面这行设为 None: 
target_list = None 

# 如果你只想要这三类，就取消注释下面这行
# target_list = [
#     "Dropping something into something",
#     "Holding something next to something",
#     "Tearing something into two pieces"
# ]

# ================= 开始运行 =================
if __name__ == "__main__":
    process_ssv2_dataset(labels_file, input_file, output_file, filter_labels=target_list)