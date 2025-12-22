import json
import numpy as np
import pandas as pd

def analyze_intent_distribution(file_path):
    print(f"正在分析: {file_path}")
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"读取文件失败: {e}")
        return

    # data 结构: list of [words, slot_labels, intent_labels, ...]
    # intent_labels 是第 3 个元素 (index 2)
    
    intent_counts = {}
    total_samples = len(data)
    
    for item in data:
        intents = item[2]
        for intent in intents:
            intent_counts[intent] = intent_counts.get(intent, 0) + 1
            
    # 加载 intent_labels.json 以确保覆盖所有定义的 intent (包括出现次数为 0 的)
    try:
        with open("./dataset/intent_labels.json", "r", encoding="utf-8") as f:
            all_intents = json.load(f)
    except:
        print("警告: 无法读取 intent_labels.json，仅分析训练集中出现的 intent")
        all_intents = list(intent_counts.keys())

    # 补全计数为 0 的 intent
    for intent in all_intents:
        if intent not in intent_counts:
            intent_counts[intent] = 0

    # 转换为 DataFrame 方便分析
    df = pd.DataFrame(list(intent_counts.items()), columns=['intent', 'count'])
    df = df.sort_values('count', ascending=False).reset_index(drop=True)
    
    # 计算 neg/pos ratio
    # 注意：如果 count 为 0，pos_weight 理论上无意义（或无穷大），但在代码里我们通常给个默认值或忽略
    # 这里为了计算 ratio，我们将 count=0 的设置为 count=1 做平滑模拟，或者分开处理
    # 实际代码中：nonzero = pos_counts > 0，我们只看 nonzero 的分布
    
    valid_df = df[df['count'] > 0].copy()
    valid_df['neg'] = total_samples - valid_df['count']
    valid_df['ratio'] = valid_df['neg'] / valid_df['count']
    
    print(f"\n样本总数: {total_samples}")
    print(f"Intent 总类别数: {len(df)}")
    print(f"训练集中未出现的 Intent 数: {len(df) - len(valid_df)}")
    
    if len(valid_df) == 0:
        print("没有有效的 intent 数据。")
        return

    print("\n【Ratio (neg/pos) 统计信息】")
    print(valid_df['ratio'].describe())
    
    print("\n【极值示例】")
    print("Top 5 最常见 Intent (Ratio 最小):")
    print(valid_df.head(5)[['intent', 'count', 'ratio']])
    
    print("\nTop 5 最稀缺 Intent (Ratio 最大):")
    print(valid_df.tail(5)[['intent', 'count', 'ratio']])
    
    # 模拟不同 p 值下的权重
    print("\n【不同 p 值下的权重模拟 (Top 5 vs Bottom 5)】")
    print(f"{'Intent':<30} | {'Count':<6} | {'Ratio':<8} | {'p=0.3':<8} | {'p=0.5':<8} | {'p=0.7':<8} | {'p=1.0':<8}")
    print("-" * 100)
    
    sample_indices = list(valid_df.head(5).index) + list(valid_df.tail(5).index)
    
    for idx in sample_indices:
        row = valid_df.loc[idx]
        r = row['ratio']
        print(f"{row['intent']:<30} | {row['count']:<6} | {r:<8.1f} | {r**0.3:<8.2f} | {r**0.5:<8.2f} | {r**0.7:<8.2f} | {r**1.0:<8.1f}")

    # 建议
    max_ratio = valid_df['ratio'].max()
    
    print("\n【策略分析】")
    print(f"最大 Ratio: {max_ratio:.2f}")
    if max_ratio > 1000:
        print("数据极度不平衡 (>1000倍)。建议 p 选小一点 (0.3~0.5) 或者 clip 设大一点。")
    elif max_ratio > 100:
        print("数据显著不平衡 (100~1000倍)。p=0.5 是个不错的起点。")
    else:
        print("数据相对平衡 (<100倍)。p=0.5 ~ 0.7 甚至 1.0 都可以。")

if __name__ == "__main__":
    analyze_intent_distribution("./dataset/train.json")

