import json
import os

def convert_csv_to_jsonl(csv_path, jsonl_path, labels_path):
    # Load labels
    with open(labels_path, 'r', encoding='utf-8') as f:
        labels_map = json.load(f)
    
    # Read CSV and write JSONL
    with open(csv_path, 'r', encoding='utf-8') as f_in, \
         open(jsonl_path, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(';')
            if len(parts) < 2:
                continue
                
            video_id = parts[0]
            description = parts[1]
            
            label_id = labels_map.get(description)
            
            if label_id is not None:
                record = {
                    "id": video_id,
                    "label_id": label_id
                }
                f_out.write(json.dumps(record) + '\n')
            else:
                print(f"Warning: Label not found for description: {description}")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(base_dir, 'dataset', 'something-something-v2-test-answers.csv')
    jsonl_path = os.path.join(base_dir, 'data', 'test-answers.jsonl')
    labels_path = os.path.join(base_dir, 'data', 'labels.json')
    
    print(f"Converting {csv_path} to {jsonl_path} using labels from {labels_path}")
    convert_csv_to_jsonl(csv_path, jsonl_path, labels_path)
    print("Conversion complete.")
