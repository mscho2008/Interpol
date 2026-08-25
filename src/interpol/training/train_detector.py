                      
                       

\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
   

import argparse
import os
import glob
import random
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
import deepspeed
from tqdm import tqdm
import json
from sklearn.metrics import roc_auc_score
import math
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import seaborn as sns

os.environ["TOKENIZERS_PARALLELISM"] = "false"

                                                  

def set_global_seed(seed: int) -> None:
                                                         
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model_input(question: str, response: str, response_only: bool = False) -> str:
                                                  
    if response_only:
        return f"Answer: {response}"
    return f"Question: {question}\nAnswer: {response}"

def save_curriculum_change(epoch, train_df, task_map, prev_task_map, margins, output_dir):
\
\
       
    data = []
    for i in range(len(train_df)):
        failure = margins[i] > 0
        change = False
        prev_type = None
        if prev_task_map is not None:
            prev_type = prev_task_map.get(i, "triplet")
            change = (prev_type != task_map[i])
        
        sample = {
            "index": i,
            "question": str(train_df.iloc[i].get("instruction", train_df.iloc[i].get("question"))),
            "high_response": str(train_df.iloc[i]["high_response"]),
            "middle_response": str(train_df.iloc[i]["middle_response"]),
            "low_response": str(train_df.iloc[i]["low_response"]),
            "margin": float(margins[i]),
            "failure": bool(failure),
            "prev_task_type": prev_type,
            "current_task_type": task_map[i],
            "changed": bool(change)
        }
        data.append(sample)
    
    save_dir = os.path.join(output_dir, "curriculum_analysis")
    os.makedirs(save_dir, exist_ok=True)
    out_path = os.path.join(save_dir, f"curriculum_change_epoch_{epoch}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

def save_doublet_indices(epoch, task_map, output_dir):
\
\
\
\
\
\
       
                             
    doublet_indices = [idx for idx, task_type in task_map.items() if task_type == "doublet"]
    
                               
    doublet_data = {
        "epoch": epoch,
        "doublet_indices": doublet_indices,
        "doublet_count": len(doublet_indices),
        "triplet_count": sum(1 for task in task_map.values() if task == "triplet")
    }
    
             
    save_dir = os.path.join(output_dir, "doublet_indices")
    os.makedirs(save_dir, exist_ok=True)
    
                    
    epoch_file = os.path.join(save_dir, f"doublet_indices_epoch_{epoch}.json")
    with open(epoch_file, "w", encoding="utf-8") as f:
        json.dump(doublet_data, f, indent=2, ensure_ascii=False)
    
                         
    all_epochs_file = os.path.join(save_dir, "doublet_indices_all_epochs.json")
    if os.path.exists(all_epochs_file):
        with open(all_epochs_file, "r", encoding="utf-8") as f:
            all_epochs_data = json.load(f)
    else:
        all_epochs_data = {"epochs": []}
    
                                    
    all_epochs_data["epochs"] = [e for e in all_epochs_data["epochs"] if e["epoch"] != epoch]
    
              
    all_epochs_data["epochs"].append(doublet_data)
    
                  
    all_epochs_data["epochs"].sort(key=lambda x: x["epoch"])
    
    with open(all_epochs_file, "w", encoding="utf-8") as f:
        json.dump(all_epochs_data, f, indent=2, ensure_ascii=False)
    
    print(f"📋 Doublet indices 저장: Epoch {epoch}에서 {len(doublet_indices)}개 샘플이 doublet으로 할당됨")
    if doublet_indices:
        print(f"   Doublet indices: {doublet_indices[:10]}{'...' if len(doublet_indices) > 10 else ''}")

def get_output_dir(user_output_dir=None, train_samples=None, train_fraction=None):
                                                                    
    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if local_rank != 0 and local_rank != -1:
        if user_output_dir:
            return user_output_dir
        basedir = "model_trained"
        if train_fraction is not None:
            basedir = f"{basedir}_{train_fraction:.2f}".rstrip('0').rstrip('.') if train_fraction % 1 != 0 else f"{basedir}_{int(train_fraction)}"
        elif train_samples is not None:
            basedir = f"{basedir}_{train_samples}"
        return basedir
    
    if user_output_dir:
        os.makedirs(user_output_dir, exist_ok=True)
        return user_output_dir
    
    basedir = "model_trained"
    if train_fraction is not None:
        basedir = f"{basedir}_{train_fraction:.2f}".rstrip('0').rstrip('.') if train_fraction % 1 != 0 else f"{basedir}_{int(train_fraction)}"
    elif train_samples is not None:
        basedir = f"{basedir}_{train_samples}"
    
    new_dir = basedir
    i = 1
    while os.path.exists(new_dir):
        new_dir = f"{basedir}_v{i}"
        i += 1
    
    os.makedirs(new_dir, exist_ok=True)
    return new_dir

def sample_train_data(train_file, train_samples=None, train_fraction=None, seed=42):
                                                      
    df = pd.read_csv(train_file)
    total_samples = len(df)
    
    if train_samples is not None:
        n_samples = min(train_samples, total_samples)
    elif train_fraction is not None:
        n_samples = int(total_samples * train_fraction)
    else:
        return df
    
    if n_samples < total_samples:
        sampled_df = df.sample(n=n_samples, random_state=seed).reset_index(drop=True)
        print(f"Using {n_samples} samples out of {total_samples} total training samples ({n_samples/total_samples:.1%})")
        return sampled_df
    else:
        print(f"Using all {total_samples} training samples")
        return df

def get_adaptive_max_length(train_csv_path, default_max_length=512):
                                                                              
    try:
        csv_dir = os.path.dirname(train_csv_path)
        length_config_path = os.path.join(csv_dir, "length_config.json")
        if os.path.exists(length_config_path):
            with open(length_config_path, 'r', encoding='utf-8') as f:
                length_config = json.load(f)
            adaptive_length = length_config.get('adaptive_max_length', default_max_length)
            print(f"✓ length_config.json을 발견하여 max_length를 {adaptive_length}로 자동 설정합니다.")
            return adaptive_length
        else:
            print(f"length_config.json을 찾을 수 없어 기본값 {default_max_length}를 사용합니다.")
            return default_max_length
    except Exception as e:
        print(f"length_config.json 읽기 중 오류 발생: {e}. 기본값 {default_max_length}를 사용합니다.")
        return default_max_length

                                                                                 

class AdaptiveDoubletTripletRewardDataset(Dataset):
                                                                 
    
    def __init__(self, data_df, tokenizer, max_length=512, task_map=None, response_only=False):
        self.data = data_df
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.task_map = task_map or {}                                     
        self.response_only = response_only
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        if 'instruction' in item:
            question = str(item["instruction"])
        else:
            question = str(item["question"])
        
        high_response = str(item["high_response"])
        middle_response = str(item["middle_response"])
        low_response = str(item["low_response"])
        
        task_type = self.task_map.get(idx, "triplet")
        
        input_high = build_model_input(question, high_response, self.response_only)
        input_middle = build_model_input(question, middle_response, self.response_only)
        input_low = build_model_input(question, low_response, self.response_only)
        
        tokenized_high = self.tokenizer(input_high, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        tokenized_middle = self.tokenizer(input_middle, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        tokenized_low = self.tokenizer(input_low, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        
        return {
            "input_ids_high": tokenized_high["input_ids"].squeeze(0),
            "attention_mask_high": tokenized_high["attention_mask"].squeeze(0),
            "input_ids_middle": tokenized_middle["input_ids"].squeeze(0),
            "attention_mask_middle": tokenized_middle["attention_mask"].squeeze(0),
            "input_ids_low": tokenized_low["input_ids"].squeeze(0),
            "attention_mask_low": tokenized_low["attention_mask"].squeeze(0),
            "task_type": task_type
        }

class DoubletTripletRewardDatasetEval(Dataset):
                                  
    
    def __init__(self, csv_file, tokenizer, max_length=512, response_only=False):
        self.data = pd.read_csv(csv_file)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.response_only = response_only
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data.iloc[idx]
        
        if 'instruction' in item:
            question = str(item["instruction"])
        else:
            question = str(item["question"])
        
        high_response = str(item["high_response"])
        middle_response = str(item["middle_response"])
        low_response = str(item["low_response"])
        low_source_model = str(item.get("low_source_model", "unknown"))
        
        input_high = build_model_input(question, high_response, self.response_only)
        input_middle = build_model_input(question, middle_response, self.response_only)
        input_low = build_model_input(question, low_response, self.response_only)
        
        tokenized_high = self.tokenizer(input_high, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        tokenized_middle = self.tokenizer(input_middle, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        tokenized_low = self.tokenizer(input_low, truncation=True, padding='max_length', max_length=self.max_length, return_tensors="pt")
        
        return {
            "question": question,
            "high_response": high_response,
            "middle_response": middle_response,
            "low_response": low_response,
            "low_source_model": low_source_model,
            "input_ids_high": tokenized_high["input_ids"].squeeze(0),
            "attention_mask_high": tokenized_high["attention_mask"].squeeze(0),
            "input_ids_middle": tokenized_middle["input_ids"].squeeze(0),
            "attention_mask_middle": tokenized_middle["attention_mask"].squeeze(0),
            "input_ids_low": tokenized_low["input_ids"].squeeze(0),
            "attention_mask_low": tokenized_low["attention_mask"].squeeze(0)
        }

                                                                        

def adaptive_doublet_triplet_ranking_loss(score_high, score_middle, score_low, task_types, lambdas):
\
\
\
\
       
    batch_size = len(task_types)
    total_loss = 0.0
    doublet_count = 0
    triplet_count = 0
    
    for i in range(batch_size):
        task_type = task_types[i]
        if task_type == "doublet":
            doublet_loss = -torch.log(torch.sigmoid(score_high[i] - score_low[i]) + 1e-8)
            total_loss += doublet_loss
            doublet_count += 1
        else:           
            loss_high_middle = -torch.log(torch.sigmoid(score_high[i] - score_middle[i]) + 1e-8)
            loss_middle_low = -torch.log(torch.sigmoid(score_middle[i] - score_low[i]) + 1e-8)
            loss_high_low = -torch.log(torch.sigmoid(score_high[i] - score_low[i]) + 1e-8)
            triplet_loss = (lambdas[0] * loss_high_middle + 
                          lambdas[1] * loss_middle_low + 
                          lambdas[2] * loss_high_low)
            total_loss += triplet_loss
            triplet_count += 1
    
    if batch_size > 0:
        total_loss = total_loss / batch_size
    
    return total_loss, doublet_count, triplet_count

def triplet_ranking_loss(score_high, score_middle, score_low, lambdas):
                                                  
    loss_high_middle = -torch.log(torch.sigmoid(score_high - score_middle) + 1e-8).mean()
    loss_middle_low = -torch.log(torch.sigmoid(score_middle - score_low) + 1e-8).mean()
    loss_high_low = -torch.log(torch.sigmoid(score_high - score_low) + 1e-8).mean()
    
    total_loss = (lambdas[0] * loss_high_middle + 
                 lambdas[1] * loss_middle_low + 
                 lambdas[2] * loss_high_low)
    
    return total_loss

                                                                                          

def evaluate_for_curriculum(model, data_df, tokenizer, max_length, device, batch_size=8, response_only=False):
                                                      
    model.eval()
    temp_dataset = AdaptiveDoubletTripletRewardDataset(
        data_df, tokenizer, max_length, {}, response_only=response_only
    )
    temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False)
    
    all_scores_high = []
    all_scores_low = []
    
    with torch.no_grad():
        for batch in temp_loader:
            input_ids_high = batch["input_ids_high"].to(device)
            attn_high = batch["attention_mask_high"].to(device)
            input_ids_low = batch["input_ids_low"].to(device)
            attn_low = batch["attention_mask_low"].to(device)
            
            outputs_high = model(input_ids=input_ids_high, attention_mask=attn_high)
            score_high = outputs_high.logits.squeeze(-1)
            
            outputs_low = model(input_ids=input_ids_low, attention_mask=attn_low)
            score_low = outputs_low.logits.squeeze(-1)
            
            all_scores_high.extend(score_high.cpu().tolist())
            all_scores_low.extend(score_low.cpu().tolist())
    
    return np.array(all_scores_high), np.array(all_scores_low)

def create_adaptive_curriculum(data_df, high_scores, low_scores, hard_fail_ratio, policy):
\
\
\
\
\
\
\
\
\
\
\
       
    margins = low_scores - high_scores
    fail_mask = margins > 0
    fail_indices = np.where(fail_mask)[0]
    fail_margins = margins[fail_mask]
    
    if len(fail_margins) > 0 and hard_fail_ratio > 0:
        threshold = np.percentile(fail_margins, 100 - hard_fail_ratio * 100)
        hard_fail_mask = margins >= threshold
        hard_fail_indices = np.where(hard_fail_mask)[0]
    else:
        hard_fail_indices = np.array([])
    
    task_map = {}
    if policy == "default":
                                            
        for i in range(len(data_df)):
            if i in hard_fail_indices:
                task_map[i] = "doublet"
            else:
                task_map[i] = "triplet"
    elif policy == "reverse":
                                            
        for i in range(len(data_df)):
            if i in hard_fail_indices:
                task_map[i] = "triplet"
            else:
                task_map[i] = "doublet"
    else:               
                    
        for i in range(len(data_df)):
            task_map[i] = "triplet"
    
           
                                                                          
                                                                               
                                                                                
                                                                 
                                                                                
                                                                 
    target_margins = high_scores - low_scores
    margin_stats = {
        "margin_definition": "low_minus_high; positive means failure/hard case for curriculum",
        "mean_margin": float(np.mean(margins)),
        "std_margin": float(np.std(margins)),
        "mean_margin_low_minus_high": float(np.mean(margins)),
        "std_margin_low_minus_high": float(np.std(margins)),
        "mean_target_margin_high_minus_low": float(np.mean(target_margins)),
        "std_target_margin_high_minus_low": float(np.std(target_margins)),
        "total_samples": len(margins),
        "fail_samples": int(np.sum(fail_mask)),
        "hard_fail_samples": len(hard_fail_indices),
        "doublet_samples": sum(1 for task in task_map.values() if task == "doublet"),
        "triplet_samples": sum(1 for task in task_map.values() if task == "triplet")
    }
    
    return task_map, margin_stats, margins

def save_margin_histogram(margins, epoch, output_dir):
                            
    histogram_dir = os.path.join(output_dir, "margin_histograms")
    os.makedirs(histogram_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.hist(margins, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Margin (Low Score - High Score)')
    plt.ylabel('Frequency')
    plt.title(f'Margin Distribution - Epoch {epoch}')
    plt.axvline(x=0, color='red', linestyle='--', label='Success/Fail Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    stats_text = f"Mean: {np.mean(margins):.3f}\nStd: {np.std(margins):.3f}\nFail Rate: {(margins > 0).mean():.1%}"
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    filename = f"margin_epoch_{epoch}.png"
    filepath = os.path.join(histogram_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Margin 히스토그램 저장: {filepath}")

                                                                                

def plot_score_histograms(scores_by_model, epoch, dataset_type, output_dir, high_model_name):
                                
    histogram_dir = os.path.join(output_dir, "histograms")
    os.makedirs(histogram_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 8))
    colors = plt.cm.Set3(np.linspace(0, 1, len(scores_by_model)))
    
    if 'high' in scores_by_model:
        plt.hist(scores_by_model['high'], bins=30, alpha=0.7,
                label=f'High ({high_model_name})', color='red', density=True)
    
    color_idx = 1
    for model_name, scores in scores_by_model.items():
        if model_name != 'high' and scores:
            plt.hist(scores, bins=30, alpha=0.6,
                    label=f'Low ({model_name})', color=colors[color_idx], density=True)
            color_idx += 1
    
    plt.xlabel('Reward Score', fontsize=12)
    plt.ylabel('Density', fontsize=12)
    plt.title(f'Score Distribution - Epoch {epoch} ({dataset_type.title()})\nHigh: {high_model_name}', fontsize=14)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    
    stats_text = ""
    if 'high' in scores_by_model:
        high_mean = np.mean(scores_by_model['high'])
        stats_text += f"High Mean: {high_mean:.3f}\n"
    
    for model_name, scores in scores_by_model.items():
        if model_name != 'high' and scores:
            low_mean = np.mean(scores)
            stats_text += f"{model_name} Mean: {low_mean:.3f}\n"
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    filename = f"epoch_{epoch}_{dataset_type}_scores.png"
    filepath = os.path.join(histogram_dir, filename)
    plt.tight_layout()
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 점수 분포 히스토그램 저장: {filepath}")

                                                                  

def calculate_model_wise_metrics(paired_scores_by_model, high_model_name="unknown"):
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
\
       
    breakdown_results = []
    all_aucs = []
    all_accuracies = []
    
    for model_name, grouped_scores in paired_scores_by_model.items():
        high_scores = grouped_scores.get('high', [])
        middle_scores = grouped_scores.get('middle', [])
        low_scores = grouped_scores.get('low', [])
        n = min(len(high_scores), len(low_scores))
        if n == 0:
            continue
        high_scores = list(high_scores[:n])
        low_scores = list(low_scores[:n])
        middle_scores = list(middle_scores[:n]) if middle_scores else []
            
                                                   
        try:
                      
            labels = [1] * len(high_scores) + [0] * len(low_scores)
            combined_scores = high_scores + low_scores
            auc = roc_auc_score(labels, combined_scores)
            
                                              
            correct_pairs = sum(1 for h, l in zip(high_scores, low_scores) if h > l)
            accuracy = correct_pairs / n if n > 0 else 0.0

            middle_accuracy = None
            triplet_order_accuracy = None
            if middle_scores and len(middle_scores) == n:
                middle_accuracy = sum(1 for h, m in zip(high_scores, middle_scores) if h > m) / n
                triplet_order_accuracy = sum(
                    1 for h, m, l in zip(high_scores, middle_scores, low_scores)
                    if h > m > l
                ) / n
            
            result = {
                'opponent_model': model_name,
                'n': n,
                'auroc': auc,
                'accuracy': accuracy,
                'accuracy_definition': 'matched_rows: high_score > low_score'
            }
            if middle_accuracy is not None:
                result['high_gt_middle_accuracy'] = middle_accuracy
            if triplet_order_accuracy is not None:
                result['triplet_order_accuracy'] = triplet_order_accuracy

            breakdown_results.append(result)
            
            all_aucs.append(auc)
            all_accuracies.append(accuracy)
            
        except Exception as e:
            print(f"Warning: 모델 {model_name}에 대한 메트릭 계산 실패: {e}")
            continue
    
              
    overall_metrics = {
        'auroc': np.mean(all_aucs) if all_aucs else float('nan'),
        'accuracy': np.mean(all_accuracies) if all_accuracies else float('nan'),
        'accuracy_definition': 'macro average of matched_rows high_score > low_score'
    }
    
    return breakdown_results, overall_metrics

def print_detailed_performance_table(breakdown_results, overall_metrics, dataset_name, high_model_name):
\
\
\
\
\
\
\
       
    print(f"\n📊 Epoch Detailed Analysis - {dataset_name} Set (High: {high_model_name})")
    print("   Accuracy definition: matched-row pair accuracy, high_score > low_score")
    print("=" * 92)
    print(f"| {'Opponent Model (Low)':<25} | {'N':<5} | {'AUROC':<8} | {'Pair Acc':<8} | {'Triplet Acc':<11} |")
    print(f"| {'-'*25} | {'-'*5} | {'-'*8} | {'-'*8} | {'-'*11} |")
    
    for result in breakdown_results:
        model_name = result['opponent_model']
        n = result.get('n', '')
        auroc = result['auroc']
        accuracy = result['accuracy']
        triplet_acc = result.get('triplet_order_accuracy', float('nan'))
        triplet_str = f"{triplet_acc:<11.4f}" if not math.isnan(triplet_acc) else f"{'—':<11}"
        print(f"| {model_name:<25} | {n!s:<5} | {auroc:<8.4f} | {accuracy:<8.4f} | {triplet_str} |")
    
              
    overall_auc = overall_metrics.get('auroc', float('nan'))
    overall_acc = overall_metrics.get('accuracy', float('nan'))
    print(f"| {'-'*25} | {'-'*5} | {'-'*8} | {'-'*8} | {'-'*11} |")
    print(f"| {'**Macro Average**':<25} | {'—':<5} | **{overall_auc:<6.4f}** | **{overall_acc:<6.4f}** | {'—':<11} |")
    print("=" * 92)

def evaluate_doublet_triplet_model_with_histograms(
    model, tokenizer, csv_file, batch_size, max_length, device, response_only=False
):
                                                        
    model.eval()
    dataset = DoubletTripletRewardDatasetEval(csv_file, tokenizer, max_length, response_only=response_only)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_scores_high = []
    all_scores_middle = []
    all_scores_low = []
    sum_high = 0.0
    sum_middle = 0.0
    sum_low = 0.0
    count = 0
    failure_cases = []
                                                                                
                  
    scores_by_model = defaultdict(list)
                                                                            
                                                       
    paired_scores_by_model = defaultdict(lambda: {"high": [], "middle": [], "low": []})
    
    with torch.no_grad():
        for batch in loader:
            input_ids_high = batch["input_ids_high"].to(device)
            attn_high = batch["attention_mask_high"].to(device)
            input_ids_middle = batch["input_ids_middle"].to(device)
            attn_middle = batch["attention_mask_middle"].to(device)
            input_ids_low = batch["input_ids_low"].to(device)
            attn_low = batch["attention_mask_low"].to(device)
            low_source_models = batch["low_source_model"]
            
            outputs_high = model(input_ids=input_ids_high, attention_mask=attn_high)
            score_high = outputs_high.logits.squeeze(-1)
            
            outputs_middle = model(input_ids=input_ids_middle, attention_mask=attn_middle)
            score_middle = outputs_middle.logits.squeeze(-1)
            
            outputs_low = model(input_ids=input_ids_low, attention_mask=attn_low)
            score_low = outputs_low.logits.squeeze(-1)
            
            if hasattr(model, 'gather_if_needed'):
                score_high = model.gather_if_needed(score_high)
                score_middle = model.gather_if_needed(score_middle)
                score_low = model.gather_if_needed(score_low)
            
            all_scores_high.extend(score_high.cpu().tolist())
            all_scores_middle.extend(score_middle.cpu().tolist())
            all_scores_low.extend(score_low.cpu().tolist())
            
            sum_high += score_high.sum().item()
            sum_middle += score_middle.sum().item()
            sum_low += score_low.sum().item()
            count += score_high.size(0)
            
                                  
            for i in range(len(score_high)):
                scores_by_model['high'].append(score_high[i].item())
                low_model = low_source_models[i]
                scores_by_model[low_model].append(score_low[i].item())
                paired_scores_by_model[low_model]["high"].append(score_high[i].item())
                paired_scores_by_model[low_model]["middle"].append(score_middle[i].item())
                paired_scores_by_model[low_model]["low"].append(score_low[i].item())
            
                      
            for i in range(len(score_high)):
                if score_low[i].item() > score_high[i].item():
                    failure = {
                        "question": batch["question"][i],
                        "high_response": batch["high_response"][i],
                        "middle_response": batch["middle_response"][i],
                        "low_response": batch["low_response"][i],
                        "low_source_model": batch["low_source_model"][i],
                        "score_high": score_high[i].item(),
                        "score_middle": score_middle[i].item(),
                        "score_low": score_low[i].item()
                    }
                    failure_cases.append(failure)
    
               
    mean_high = sum_high / count if count > 0 else 0.0
    mean_middle = sum_middle / count if count > 0 else 0.0
    mean_low = sum_low / count if count > 0 else 0.0
    
    all_scores = all_scores_high + all_scores_low
    labels = [1] * len(all_scores_high) + [0] * len(all_scores_low)
    
    correct = sum(1 for i in range(len(all_scores_high)) if all_scores_high[i] > all_scores_low[i])
    accuracy = correct / len(all_scores_high) if len(all_scores_high) > 0 else 0.0
    high_middle_correct = sum(1 for i in range(len(all_scores_high)) if all_scores_high[i] > all_scores_middle[i])
    middle_low_correct = sum(1 for i in range(len(all_scores_high)) if all_scores_middle[i] > all_scores_low[i])
    triplet_order_correct = sum(
        1 for i in range(len(all_scores_high))
        if all_scores_high[i] > all_scores_middle[i] > all_scores_low[i]
    )
    high_middle_accuracy = high_middle_correct / len(all_scores_high) if len(all_scores_high) > 0 else 0.0
    middle_low_accuracy = middle_low_correct / len(all_scores_high) if len(all_scores_high) > 0 else 0.0
    triplet_order_accuracy = triplet_order_correct / len(all_scores_high) if len(all_scores_high) > 0 else 0.0
    
    try:
        auc = roc_auc_score(labels, all_scores)
    except ValueError:
        auc = float('nan')
    
    metrics = {
        "AUROC": auc,
        "Accuracy": accuracy,
        "Accuracy Definition": "matched-row pair accuracy: high_score > low_score",
        "High>Middle Accuracy": high_middle_accuracy,
        "Middle>Low Accuracy": middle_low_accuracy,
        "Triplet Order Accuracy": triplet_order_accuracy,
        "Mean High": mean_high,
        "Mean Middle": mean_middle,
        "Mean Low": mean_low
    }
    
    return metrics, failure_cases, scores_by_model, paired_scores_by_model

                                                                                     

def train_model_with_adaptive_doublet_triplet_curriculum(
    train_csv, val_csv, test_csv, reward_model_name, reward_prefix, output_dir,
    total_epochs, batch_size, lr, max_length, lambdas,
    hard_fail_ratio, policy,
    gradient_accumulation_steps=4,
    train_samples=None, train_fraction=None, fp16=True, bf16=False, local_rank=-1,
    train_seed=42, global_seed=42,
    start_epoch=1,                             
    response_only=False
):
    base = os.path.basename(train_csv)
    model_identifier = base.split(".csv")[0]
    final_model_name = f"{reward_prefix}_{model_identifier}"
    
    local_rank = int(os.environ.get("LOCAL_RANK", local_rank))
    is_main_process = (local_rank == 0 or local_rank == -1)
    
    if is_main_process:
        print(f"🎯 Adaptive Curriculum Training: {final_model_name}")
        print(f"Using lambdas: {lambdas}")
        print(f"Using max_length: {max_length}")
        print(f"Hard fail ratio: {hard_fail_ratio}")
        print(f"Curriculum policy: {policy}")
        print(f"Gradient accumulation steps: {gradient_accumulation_steps}")
        if bf16:
            print("Training precision: BF16")
        else:
            print(f"Training precision: {'FP16' if fp16 else 'FP32'}")
        print(f"Input mode: {'response_only' if response_only else 'question+response'}")
        print(f"Global seed (this rank): {global_seed}")
        print(f"Train sampling seed: {train_seed}")
    
    tokenizer = AutoTokenizer.from_pretrained(reward_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(reward_model_name, num_labels=1)
    
    train_df = sample_train_data(train_csv, train_samples, train_fraction, seed=train_seed)
    
    num_gpus = torch.cuda.device_count()
                                                                             
                                                                        
    ds_offload_device = os.environ.get("INTERPOL_DS_OFFLOAD", "cpu").strip().lower()
    zero_optimization = {
        "stage": 2,
        "contiguous_gradients": True,
        "overlap_comm": True
    }
    if ds_offload_device and ds_offload_device != "none":
        zero_optimization["offload_optimizer"] = {"device": ds_offload_device}

    fp16_config = {"enabled": fp16}
                                                                                        
                                                                         
    fp16_initial_scale_power = os.environ.get("INTERPOL_FP16_INITIAL_SCALE_POWER")
    fp16_loss_scale_window = os.environ.get("INTERPOL_FP16_LOSS_SCALE_WINDOW")
    fp16_hysteresis = os.environ.get("INTERPOL_FP16_HYSTERESIS")
    fp16_min_loss_scale = os.environ.get("INTERPOL_FP16_MIN_LOSS_SCALE")
    if fp16:
        if fp16_initial_scale_power:
            fp16_config["initial_scale_power"] = int(fp16_initial_scale_power)
        if fp16_loss_scale_window:
            fp16_config["loss_scale_window"] = int(fp16_loss_scale_window)
        if fp16_hysteresis:
            fp16_config["hysteresis"] = int(fp16_hysteresis)
        if fp16_min_loss_scale:
            fp16_config["min_loss_scale"] = float(fp16_min_loss_scale)

    ds_config = {
        "train_batch_size": batch_size * num_gpus * gradient_accumulation_steps,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "fp16": fp16_config,
        "bf16": {"enabled": bf16},
        "zero_optimization": zero_optimization,
        "zero_allow_untested_optimizer": True,
        "scheduler": {
            "type": "WarmupDecayLR",
            "params": {"warmup_min_lr": 0, "warmup_max_lr": lr, "warmup_num_steps": 100, "total_num_steps": 1000}
        }
    }
    gradient_clipping = os.environ.get("INTERPOL_GRADIENT_CLIPPING")
    if gradient_clipping:
        ds_config["gradient_clipping"] = float(gradient_clipping)

    if is_main_process and fp16:
        active_fp16_cfg = {k: v for k, v in ds_config["fp16"].items() if k != "enabled"}
        if active_fp16_cfg:
            print(f"FP16 stability config: {active_fp16_cfg}")
        if gradient_clipping:
            print(f"Gradient clipping: {ds_config['gradient_clipping']}")

                                                                                     
    torch_optimizer = AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01
    )

    model_engine, optimizer, _, _ = deepspeed.initialize(
        model=model,
        optimizer=torch_optimizer,
        config=ds_config,
        model_parameters=model.parameters()
    )
    device = model_engine.device
    
    best_val_auc = -1.0
    train_history = []
    best_epoch = 0
    best_epoch_val_failures = []
    
                     
    try:
        config_path = os.path.join(os.path.dirname(train_csv), "processing_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            high_model_name = config.get('high_model', 'unknown')
        else:
            high_model_name = 'unknown'
    except:
        high_model_name = 'unknown'
    
                                                                  
    prev_task_map = None
    for epoch in range(start_epoch - 1, total_epochs):
        current_epoch_num = epoch + 1
        
                            
        if is_main_process:
            print(f"\nEpoch {current_epoch_num}/{total_epochs}")
        
        if current_epoch_num == 1:
                                          
            if is_main_process:
                print("🎯 Epoch 1: Training all samples with triplet loss (no curriculum)")
            task_map = {i: "triplet" for i in range(len(train_df))}
            margin_stats = {
                "mean_margin": 0.0, "std_margin": 0.0, "total_samples": len(train_df),
                "fail_samples": 0, "hard_fail_samples": 0,
                "doublet_samples": 0, "triplet_samples": len(train_df)
            }
            margins = np.zeros(len(train_df))
        else:
                                                                 
            if is_main_process:
                print("🔄 Self-evaluation으로 adaptive curriculum 생성 중...")
            high_scores, low_scores = evaluate_for_curriculum(
                model_engine, train_df, tokenizer, max_length, device, response_only=response_only
            )
            task_map, margin_stats, margins = create_adaptive_curriculum(train_df, high_scores, low_scores, hard_fail_ratio, policy)
            
            if is_main_process:
                print(f"📊 Curriculum 통계: Doublet={margin_stats['doublet_samples']}, Triplet={margin_stats['triplet_samples']}")
                if current_epoch_num > 1:
                    print(f"📊 Margin: Mean={margin_stats['mean_margin']:.3f}, Fail Rate={(margins > 0).mean():.1%}")
                save_margin_histogram(margins, current_epoch_num, output_dir)
        
                                   
        if is_main_process:
            save_doublet_indices(current_epoch_num, task_map, output_dir)
        
                              
        if is_main_process:
            save_curriculum_change(current_epoch_num, train_df, task_map, prev_task_map, margins, output_dir)
        prev_task_map = dict(task_map)
        
                      
        dataset = AdaptiveDoubletTripletRewardDataset(
            train_df, tokenizer, max_length, task_map, response_only=response_only
        )
        train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        model_engine.train()
        total_loss = 0.0
        total_doublet_samples = 0
        total_triplet_samples = 0
        
        if is_main_process:
            progress = tqdm(train_loader, desc=f"Epoch {current_epoch_num}")
        else:
            progress = train_loader
        
               
        for batch in progress:
            input_ids_high = batch["input_ids_high"].to(device)
            attn_high = batch["attention_mask_high"].to(device)
            input_ids_middle = batch["input_ids_middle"].to(device)
            attn_middle = batch["attention_mask_middle"].to(device)
            input_ids_low = batch["input_ids_low"].to(device)
            attn_low = batch["attention_mask_low"].to(device)
            task_types = batch["task_type"]
            
            outputs_high = model_engine(input_ids=input_ids_high, attention_mask=attn_high)
            score_high = outputs_high.logits
            
            outputs_middle = model_engine(input_ids=input_ids_middle, attention_mask=attn_middle)
            score_middle = outputs_middle.logits
            
            outputs_low = model_engine(input_ids=input_ids_low, attention_mask=attn_low)
            score_low = outputs_low.logits
            
            loss, doublet_count, triplet_count = adaptive_doublet_triplet_ranking_loss(
                score_high.squeeze(-1), score_middle.squeeze(-1), score_low.squeeze(-1), task_types, lambdas
            )
            
            total_doublet_samples += doublet_count
            total_triplet_samples += triplet_count
            
            model_engine.backward(loss)
            model_engine.step()
            
            total_loss += loss.item()
            
            if is_main_process and hasattr(progress, 'set_postfix'):
                progress.set_postfix(loss=loss.item(), doublet=doublet_count, triplet=triplet_count)
        
        avg_loss = total_loss / len(train_loader)
        
        if is_main_process:
            print(f"Epoch {current_epoch_num} average training loss: {avg_loss:.4f}")
            print(f"Training samples: Doublet={total_doublet_samples}, Triplet={total_triplet_samples}")
        
            
        val_metrics, val_failures, val_scores_by_model, val_paired_scores_by_model = evaluate_doublet_triplet_model_with_histograms(
            model_engine, tokenizer, val_csv, batch_size, max_length, device, response_only=response_only)
        test_metrics, _, test_scores_by_model, test_paired_scores_by_model = evaluate_doublet_triplet_model_with_histograms(
            model_engine, tokenizer, test_csv, batch_size, max_length, device, response_only=response_only)
        
        if is_main_process:
                   
            print(f"Epoch {current_epoch_num} Validation: AUROC={val_metrics['AUROC']:.4f}, Accuracy={val_metrics['Accuracy']:.4f}")
            print(f"  Mean High={val_metrics['Mean High']:.3f}, Mean Middle={val_metrics['Mean Middle']:.3f}, Mean Low={val_metrics['Mean Low']:.3f}")
            print(f"Epoch {current_epoch_num} Test: AUROC={test_metrics['AUROC']:.4f}, Accuracy={test_metrics['Accuracy']:.4f}")
            print(f"  Mean High={test_metrics['Mean High']:.3f}, Mean Middle={test_metrics['Mean Middle']:.3f}, Mean Low={test_metrics['Mean Low']:.3f}")
            
                                 
            val_breakdown, val_overall = calculate_model_wise_metrics(val_paired_scores_by_model, high_model_name)
            test_breakdown, test_overall = calculate_model_wise_metrics(test_paired_scores_by_model, high_model_name)
            
            print_detailed_performance_table(val_breakdown, val_overall, "Validation", high_model_name)
            print_detailed_performance_table(test_breakdown, test_overall, "Test", high_model_name)
        
                  
        if is_main_process:
            plot_score_histograms(val_scores_by_model, current_epoch_num, 'validation', output_dir, high_model_name)
            plot_score_histograms(test_scores_by_model, current_epoch_num, 'test', output_dir, high_model_name)
        
                                         
        epoch_result = {
            "epoch": current_epoch_num,
            "training_loss": avg_loss,
            "validation": val_metrics,
            "test": test_metrics,
            "curriculum_stats": margin_stats,
            "doublet_samples": total_doublet_samples,
            "triplet_samples": total_triplet_samples
        }
        
                     
        if is_main_process:
            epoch_result["validation_breakdown"] = val_breakdown
            epoch_result["test_breakdown"] = test_breakdown
        
        train_history.append(epoch_result)
        
                      
        if not math.isnan(val_metrics["AUROC"]) and val_metrics["AUROC"] > best_val_auc:
            best_val_auc = val_metrics["AUROC"]
            best_epoch = current_epoch_num
            best_epoch_val_failures = val_failures
            
            if is_main_process:
                token_path = output_dir
                os.makedirs(token_path, exist_ok=True)
                model_to_save = model_engine.module
                model_to_save.save_pretrained(token_path)
                tokenizer.save_pretrained(token_path)
                print(f"Best model updated at epoch {best_epoch}. Found {len(best_epoch_val_failures)} validation failure cases.")
    
              
    if is_main_process:
        training_config = {
            "train_csv": train_csv, "val_csv": val_csv, "test_csv": test_csv,
            "reward_model": reward_model_name, "reward_prefix": reward_prefix,
            "epochs": total_epochs, "batch_size": batch_size, "lr": lr, "max_length": max_length,
            "lambdas": lambdas, "hard_fail_ratio": hard_fail_ratio, "curriculum_policy": policy,
            "gradient_accumulation_steps": gradient_accumulation_steps, "fp16": fp16, "bf16": bf16, "num_gpus": num_gpus,
            "train_samples": train_samples, "train_fraction": train_fraction, "total_train_samples": len(train_df),
            "high_model": high_model_name, "histogram_visualization": True, "adaptive_curriculum": True,
            "response_only": response_only, "seed": global_seed, "train_seed": train_seed
        }
        
        result = {
            "model": final_model_name,
            "best_epoch": best_epoch,
            "best_val_auc": best_val_auc,
            "history": train_history,
            "config": training_config
        }
        
        os.makedirs(output_dir, exist_ok=True)
        result_json_path = os.path.join(output_dir, "train_result.json")
        with open(result_json_path, "w") as f:
            json.dump(result, f, indent=2)
        
                                     
        if best_epoch_val_failures:
            failures_json_path = os.path.join(output_dir, "best_epoch_val_failures.json")
            with open(failures_json_path, "w", encoding='utf-8') as f:
                json.dump(best_epoch_val_failures, f, indent=2, ensure_ascii=False)
            print(f"Saved {len(best_epoch_val_failures)} validation failure cases from best epoch to {failures_json_path}")
        else:
            print("No failure cases found in the validation set of the best epoch.")
        
        print(f"Training results saved to {result_json_path}")
        print(f"📊 Histogram visualizations saved in: {os.path.join(output_dir, 'histograms')}")
        print(f"📊 Margin histograms saved in: {os.path.join(output_dir, 'margin_histograms')}")
        print(f"📋 Doublet indices saved in: {os.path.join(output_dir, 'doublet_indices')}")

                                                   

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, required=True, help="Path to training CSV file")
    parser.add_argument("--val_csv", type=str, required=True, help="Path to validation CSV file")
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test CSV file")
    parser.add_argument("--reward_model", type=str, default="OpenAssistant/reward-model-deberta-v3-large-v2", help="Pretrained reward model to use")
    parser.add_argument("--reward_prefix", type=str, default="triplet", help="Prefix to use for naming the trained model")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")           
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size per GPU")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--lambdas", type=str, default="0.3_0.3_1.0", help="Lambda weights for triplet loss")
    parser.add_argument("--no_fp16", action="store_true", help="Disable FP16 training")
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 mixed precision training")
    parser.add_argument("--local_rank", type=int, default=-1, help="Local rank for distributed training")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save trained models")
    parser.add_argument("--train_samples", type=int, default=None, help="Number of training samples to use")
    parser.add_argument("--train_fraction", type=float, default=None, help="Fraction of training samples to use")
    parser.add_argument("--train_seed", type=int, default=42, help="Random seed for training data sampling")
    parser.add_argument("--hard_fail_ratio", type=float, default=0.5, help="Ratio of hard fail samples for doublet task")
    parser.add_argument("--policy", type=str, default="default", choices=["default", "reverse", "all_triplet"], help="Curriculum policy")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Number of gradient accumulation steps")
                                            
    parser.add_argument("--start_epoch", type=int, default=1, help="Starting epoch number for resume (1-based)")
    parser.add_argument("--response_only", action="store_true", help="Use response text only (drop question) for train/eval")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    
    args = parser.parse_args()
    
    args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    is_main_process = (args.local_rank == 0 or args.local_rank == -1)
    rank_offset = args.local_rank if args.local_rank >= 0 else 0
    seed_for_rank = args.seed + rank_offset
    set_global_seed(seed_for_rank)
    
    lambdas = [float(x) for x in args.lambdas.split('_')]
    if len(lambdas) != 3:
        raise ValueError("lambdas must contain exactly 3 values separated by '_'")
    
    fp16 = not args.no_fp16
    bf16 = args.bf16
    if bf16:
        fp16 = False
    adaptive_max_length = get_adaptive_max_length(args.train_csv, args.max_length)
    
    if is_main_process:
        print(f"🎯 triplet_train.py - Adaptive Doublet/Triplet Curriculum Learning (Enhanced)")
        print(f"Using DeepSpeed for distributed training with {torch.cuda.device_count()} GPUs")
        print(f"Current process rank: {args.local_rank}")
        print(f"Lambda weights: {lambdas}")
        print(f"Max length: {adaptive_max_length}")
        print(f"Hard fail ratio: {args.hard_fail_ratio}")
        print(f"Curriculum policy: {args.policy}")
        print(f"Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"Start epoch: {args.start_epoch}")
        print(f"Total epochs: {args.epochs}")
        print(f"Input mode: {'response_only' if args.response_only else 'question+response'}")
        print(f"Global seed base: {args.seed} (rank seed={seed_for_rank})")
        print(f"Train sampling seed: {args.train_seed}")
        if bf16:
            print("🧪 Using BF16 mixed precision training (stable, no loss scaling)")
        else:
            print("🔥 Using FP16 mixed precision training (fast but may be unstable)" if fp16 else "🛡️ Using FP32 full precision training (stable but slower)")
    
    base_output_dir = get_output_dir(args.output_dir, args.train_samples, args.train_fraction)
    base = os.path.basename(args.train_csv)
    model_name = base.split(".csv")[0]
    output_dir = os.path.join(base_output_dir, f"{args.reward_prefix}_{model_name}")
    
    train_model_with_adaptive_doublet_triplet_curriculum(
        args.train_csv, args.val_csv, args.test_csv,
        args.reward_model, args.reward_prefix, output_dir,
        total_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, max_length=adaptive_max_length, lambdas=lambdas,
        hard_fail_ratio=args.hard_fail_ratio, policy=args.policy,
        gradient_accumulation_steps=args.gradient_accumulation_steps, train_samples=args.train_samples, train_fraction=args.train_fraction,
        fp16=fp16, bf16=bf16, local_rank=args.local_rank, train_seed=args.train_seed, global_seed=seed_for_rank,
        start_epoch=args.start_epoch, response_only=args.response_only                
    )
    
    if is_main_process:
        print("\n========== Adaptive Doublet/Triplet Curriculum Training Summary ==========")
        print(f"Output directory: {base_output_dir}")
        print(f"Trained model: {model_name}")
        print(f"📊 Score distribution histograms: {os.path.join(output_dir, 'histograms')}")
        print(f"📊 Margin distribution histograms: {os.path.join(output_dir, 'margin_histograms')}")
        print(f"📋 Doublet indices saved in: {os.path.join(output_dir, 'doublet_indices')}")
        print(f"🎯 Hard fail ratio: {args.hard_fail_ratio}")
        print(f"🎯 Curriculum policy: {args.policy}")
        print(f"🎯 Gradient accumulation steps: {args.gradient_accumulation_steps}")
        print(f"🎯 Start epoch: {args.start_epoch}")
        print(f"🎯 Total epochs: {args.epochs}")
        print(f"✅ 매 Epoch마다 모델별 상세 성능 분석표가 출력됩니다!")

if __name__ == "__main__":
    main()
