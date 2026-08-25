                      
                       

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
   

import os
import sys
import json
import random
import re
import argparse
from typing import Dict, List, Tuple, Set
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
from datetime import datetime
import logging

       
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

class DataIntegrityTracker:
                             
    
    def __init__(self):
        self.initial_indices = set()
        self.losses = {
            'high_template_missing': set(),
            'middle_json_missing': set(),
            'middle_model_missing': set(),
            'low_model_missing': set(),
            'embedding_error': set(),
            'empty_response': set()
        }
        self.valid_indices = set()
    
    def set_initial_indices(self, indices: Set[int]):
        self.initial_indices = indices.copy()
        self.valid_indices = indices.copy()
    
    def record_loss(self, category: str, indices: Set[int], reason: str = ""):
                       
        if category not in self.losses:
            self.losses[category] = set()
        self.losses[category].update(indices)
        self.valid_indices -= indices
        if indices:
            logger.info(f"데이터 손실 기록 - {category}: {len(indices)}개 ({reason})")
    
    def generate_report(self) -> Dict:
                          
        total_initial = len(self.initial_indices)
        total_valid = len(self.valid_indices)
        total_lost = total_initial - total_valid
        
        report = {
            'summary': {
                'initial_count': total_initial,
                'final_valid_count': total_valid,
                'total_lost_count': total_lost,
                'retention_rate': total_valid / total_initial if total_initial > 0 else 0
            },
            'losses_by_category': {},
            'valid_indices': sorted(list(self.valid_indices)),
            'detailed_losses': {}
        }
        
        for category, lost_indices in self.losses.items():
            if lost_indices:
                report['losses_by_category'][category] = len(lost_indices)
                report['detailed_losses'][category] = {
                    'count': len(lost_indices),
                    'indices': sorted(list(lost_indices))
                }
        
        return report

def clean_text(text: str) -> str:
                                 
    if not isinstance(text, str):
        return str(text)
    
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"
        "\U0001F300-\U0001F5FF"
        "\U0001F680-\U0001F6FF"
        "\U0001F1E0-\U0001F1FF"
        "\U00002702-\U000027B0"
        "]+", flags=re.UNICODE)
    
    text = emoji_pattern.sub('', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_data_split(split_path: str) -> Dict[str, List[int]]:
                             
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"데이터 분할 파일을 찾을 수 없습니다: {split_path}")
    
    with open(split_path, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    logger.info(f"데이터 분할 정보 로드:")
    logger.info(f"  - Train: {len(split_data['train_ids'])}개")
    logger.info(f"  - Validation: {len(split_data['validation_ids'])}개")
    logger.info(f"  - Test: {len(split_data['test_ids'])}개")
    
    return split_data

class TemplateValidator:
                                       
    
    def __init__(self, api_responses_dir: str, integrity_tracker: DataIntegrityTracker):
        self.api_responses_dir = api_responses_dir
        self.models = {}
        self.tracker = integrity_tracker
    
    def find_template_folders(self) -> List[str]:
        if not os.path.exists(self.api_responses_dir):
            raise FileNotFoundError(f"API responses 디렉토리를 찾을 수 없습니다: {self.api_responses_dir}")
        
        template_folders = [item[:-10] for item in os.listdir(self.api_responses_dir)
                           if os.path.isdir(os.path.join(self.api_responses_dir, item)) and item.endswith('_templates')]
        
        if not template_folders:
            raise ValueError(f"_templates로 끝나는 폴더를 찾을 수 없습니다: {self.api_responses_dir}")
        
        logger.info(f"발견된 모델: {', '.join(template_folders)}")
        return template_folders
    
    def validate_model_files(self, model_name: str) -> Set[int]:
        model_folder = os.path.join(self.api_responses_dir, f"{model_name}_templates")
        valid_indices = set()
        
        for i in tqdm(range(1, 1401), desc=f"Validating {model_name}"):          
            file_path = os.path.join(model_folder, f"{model_name}_template_{i}.txt")
            if not os.path.exists(file_path):
                continue
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                response_match = re.search(r'###Response:\s*(.+)', content, re.DOTALL)
                if response_match and response_match.group(1).strip():
                    valid_indices.add(i)
            except Exception as e:
                logger.warning(f"파일 읽기 오류 {file_path}: {e}")
        
        logger.info(f"{model_name}: {len(valid_indices)}개 정상 파일")
        return valid_indices
    
    def validate_all_models(self) -> Tuple[Dict[str, Set[int]], Set[int]]:
        model_names = self.find_template_folders()
        for model in model_names:
            self.models[model] = self.validate_model_files(model)
        
        common_indices = set.intersection(*self.models.values()) if self.models else set()
        logger.info(f"모든 모델에서 공통으로 정상인 파일: {len(common_indices)}개")
        
                   
        self.tracker.set_initial_indices(common_indices)
        return self.models, common_indices

class DataProcessor:
                                  
    
    def __init__(self, api_responses_dir: str, models: Dict[str, Set[int]], common_indices: Set[int],
                 integrity_tracker: DataIntegrityTracker):
        self.api_responses_dir = api_responses_dir
        self.models = models
        self.common_indices = common_indices
        self.tracker = integrity_tracker
    
    def read_template_file(self, model_name: str, index: int) -> Tuple[str, str]:
        file_path = os.path.join(self.api_responses_dir, f"{model_name}_templates", f"{model_name}_template_{index}.txt")
        
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if "###Response:" not in content:
            raise ValueError(f"###Response: 태그가 없습니다: {file_path}")
        
        parts = content.split("###Response:")
        instruction_part = parts[0].strip()
        response = parts[1].strip()
        
        if "###Input:" in instruction_part:
            inst_input_parts = instruction_part.split("###Input:")
            instruction = inst_input_parts[0].replace("###Instruction:", "").strip()
            input_text = inst_input_parts[1].strip()
            question = f"{instruction}\n{input_text}".strip()
        else:
            question = instruction_part.replace("###Instruction:", "").strip()
        
        return clean_text(question), clean_text(response)
    
    def create_grouped_data(self, high_model: str, other_models: List[str]) -> pd.DataFrame:
        logger.info(f"High model로 {high_model} 선택됨. Others: {', '.join(other_models)}")
        
        data_rows = []
        high_missing = set()
        other_missing = {}
        
        for other_model in other_models:
            other_missing[other_model] = set()
        
        for index in tqdm(sorted(self.common_indices), desc="Creating grouped data"):
            try:
                                
                if index not in self.models.get(high_model, set()):
                    high_missing.add(index)
                    continue
                
                question, high_response = self.read_template_file(high_model, index)
                
                         
                if not high_response.strip():
                    self.tracker.record_loss('empty_response', {index}, f"High 모델 {high_model} 응답 비어있음")
                    continue
                
                row_data = {'original_index': index, 'question': question, 'high_response': high_response}
                
                                  
                valid_row = True
                for other_model in other_models:
                    if index not in self.models.get(other_model, set()):
                        other_missing[other_model].add(index)
                        valid_row = False
                        break
                    
                    try:
                        _, other_response = self.read_template_file(other_model, index)
                        if not other_response.strip():
                            self.tracker.record_loss('empty_response', {index}, f"Other 모델 {other_model} 응답 비어있음")
                            valid_row = False
                            break
                        row_data[f'other_{other_model}'] = other_response
                    except Exception as e:
                        logger.warning(f"Other 모델 {other_model} index {index} 읽기 실패: {e}")
                        other_missing[other_model].add(index)
                        valid_row = False
                        break
                
                if valid_row:
                    data_rows.append(row_data)
            
            except Exception as e:
                logger.warning(f"데이터 생성 실패 index {index}: {e}")
                self.tracker.record_loss('high_template_missing', {index}, f"High 모델 파일 읽기 실패")
        
               
        if high_missing:
            self.tracker.record_loss('high_template_missing', high_missing, f"High 모델 {high_model} 파일 누락")
        
        for other_model, missing_indices in other_missing.items():
            if missing_indices:
                self.tracker.record_loss('middle_model_missing', missing_indices, f"Other 모델 {other_model} 파일 누락")
        
        df = pd.DataFrame(data_rows)
        logger.info(f"Grouped 데이터 생성 완료: {len(df)}개 행 (완전한 데이터만)")
        return df
    
    def add_response_from_json_strict(self, df: pd.DataFrame, json_path: str, column_name: str) -> pd.DataFrame:
                                   
        logger.info(f"JSON 파일({json_path})에서 '{column_name}' 응답 추가 (완전성 보장)")
        
        with open(json_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        json_by_id = {int(res.get('id', -1)): res for res in json_data['results']}
        
                      
        valid_rows = []
        json_missing = set()
        empty_responses = set()
        
        for _, row in df.iterrows():
            original_index = row['original_index']
            if original_index not in json_by_id:
                json_missing.add(original_index)
                continue
            
            json_response = clean_text(str(json_by_id[original_index].get('answer', '')))
            if not json_response.strip():
                empty_responses.add(original_index)
                continue
            
                         
            row_dict = row.to_dict()
            row_dict[column_name] = json_response
            valid_rows.append(row_dict)
        
               
        if json_missing:
            self.tracker.record_loss('middle_json_missing', json_missing, f"JSON에서 ID 누락")
        if empty_responses:
            self.tracker.record_loss('empty_response', empty_responses, f"JSON 응답 비어있음")
        
        result_df = pd.DataFrame(valid_rows)
        logger.info(f"JSON 응답 추가 완료: {len(result_df)}개 행 (완전한 데이터만)")
        return result_df

class TripletProcessor:
                                            
    
    def __init__(self, integrity_tracker: DataIntegrityTracker, embed_model: str = "sentence-transformers/all-mpnet-base-v2"):
        self.embed_model = embed_model
        self.embedder = None
        self.grouped_df = None
        self.tracker = integrity_tracker
    
    def load_embedder(self):
        if self.embedder is None:
            logger.info(f"Sentence Transformer 로드: {self.embed_model}")
            self.embedder = SentenceTransformer(self.embed_model)
    
    def split_data_by_predefined(self, df: pd.DataFrame, split_data: Dict[str, List[int]]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                                              
        logger.info(f"사전 정의된 분할 정보를 사용하여 데이터 분할 시작: 총 {len(df)}개의 완전한 데이터")
        
                  
        train_ids = set(split_data['train_ids'])
        val_ids = set(split_data['validation_ids'])
        test_ids = set(split_data['test_ids'])
        
                    
        train_df = df[df['original_index'].isin(train_ids)].reset_index(drop=True)
        val_df = df[df['original_index'].isin(val_ids)].reset_index(drop=True)
        test_df = df[df['original_index'].isin(test_ids)].reset_index(drop=True)
        
        logger.info(f"사전 분할 완료: Train {len(train_df)}개, Val {len(val_df)}개, Test {len(test_df)}개")
        
        return train_df, val_df, test_df
    
    def select_response_from_others(self, scores: np.ndarray, others_models: List[str], mode: str, excluded_model: str = None) -> Tuple[str, str]:
                                                       
        available_indices = list(range(len(others_models)))
        
                               
        if excluded_model and excluded_model in others_models:
            excluded_idx = others_models.index(excluded_model)
            available_indices.remove(excluded_idx)
        
        if not available_indices:
            return "", ""
        
        if mode == 'hard':
            valid_scores = [(i, scores[i]) for i in available_indices]
            idx = max(valid_scores, key=lambda x: x[1])[0]
        elif mode == 'easy':
            valid_scores = [(i, scores[i]) for i in available_indices]
            idx = min(valid_scores, key=lambda x: x[1])[0]
        elif mode == 'random':
            idx = random.choice(available_indices)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        return others_models[idx], idx
    
    def process_triplets_with_complete_validation(self, df: pd.DataFrame, other_models: List[str],
                                                middle_mode: str, low_mode: str) -> pd.DataFrame:
                                 
        logger.info(f"Triplet 처리 시작 (완전성 보장): Middle='{middle_mode}', Low='{low_mode}'")
        
                   
        self.grouped_df = df.copy()
        
        needs_embedding = (middle_mode in ['hard', 'easy', 'random'] or
                          low_mode in ['hard', 'easy', 'random'])
        
        if needs_embedding:
            self.load_embedder()
        
        triplet_data = []
        embedding_errors = set()
        incomplete_triplets = set()
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing Triplets (Complete Only)"):
            original_index = row['original_index']
            high_response = row['high_response']
            
                               
            scores = None
            
            try:
                                       
                middle_response, middle_source_model = "", ""
                if middle_mode == 'json':
                    middle_response = row.get('middle_response_json', '')
                    middle_source_model = "json"
                elif middle_mode in other_models:
                    middle_response = row[f'other_{middle_mode}']
                    middle_source_model = middle_mode
                else:                     
                    others_responses = [str(row[f'other_{model}']) for model in other_models]
                    if needs_embedding:
                        try:
                            embeddings = self.embedder.encode([high_response] + others_responses)
                            scores = cosine_similarity([embeddings[0]], embeddings[1:])[0]
                            selected_model, _ = self.select_response_from_others(scores, other_models, middle_mode)
                            middle_response = row[f'other_{selected_model}']
                            middle_source_model = selected_model
                        except Exception as e:
                            logger.error(f"Middle 임베딩 오류 (index: {original_index}): {e}")
                            embedding_errors.add(original_index)
                            continue
                
                                    
                low_response = ""
                if low_mode == 'json':
                    low_response = row.get('low_response_json', '')
                elif low_mode in other_models:
                    if low_mode != middle_source_model:
                        low_response = row[f'other_{low_mode}']
                    else:
                        incomplete_triplets.add(original_index)
                        continue
                else:                     
                                       
                    if scores is None:
                        if needs_embedding:
                            try:
                                others_responses = [str(row[f'other_{model}']) for model in other_models]
                                embeddings = self.embedder.encode([high_response] + others_responses)
                                scores = cosine_similarity([embeddings[0]], embeddings[1:])[0]
                            except Exception as e:
                                logger.error(f"Low 임베딩 오류 (index: {original_index}): {e}")
                                embedding_errors.add(original_index)
                                continue
                    
                    try:
                        excluded_model = middle_source_model if middle_source_model in other_models else None
                        selected_model, _ = self.select_response_from_others(scores, other_models, low_mode, excluded_model)
                        if selected_model:
                            low_response = row[f'other_{selected_model}']
                        else:
                            incomplete_triplets.add(original_index)
                            continue
                    except Exception as e:
                        logger.error(f"Low 응답 선택 오류 (index: {original_index}): {e}")
                        embedding_errors.add(original_index)
                        continue
                
                           
                if (not high_response.strip() or
                    not middle_response.strip() or
                    not low_response.strip()):
                    incomplete_triplets.add(original_index)
                    continue
                
                                 
                triplet_data.append({
                    'original_index': original_index,
                    'question': row['question'],
                    'high_response': high_response,
                    'middle_response': middle_response,
                    'middle_source_model': middle_source_model,
                    'low_response': low_response
                })
                
            except Exception as e:
                logger.error(f"Triplet 처리 오류 (index: {original_index}): {e}")
                embedding_errors.add(original_index)
        
               
        if embedding_errors:
            self.tracker.record_loss('embedding_error', embedding_errors, "임베딩 처리 오류")
        if incomplete_triplets:
            self.tracker.record_loss('empty_response', incomplete_triplets, "불완전한 triplet (빈 응답)")
        
        final_df = pd.DataFrame(triplet_data)
        logger.info(f"완전한 Triplet 데이터 생성: {len(final_df)}개 행")
        return final_df
    
    def expand_eval_data_with_source_tracking(self, eval_df: pd.DataFrame, expand_models: List[str]) -> pd.DataFrame:
                                                
        logger.info(f"평가 데이터 확장 (low_source_model 추적): {', '.join(expand_models)}")
        
        if self.grouped_df is None:
            logger.error("원본 grouped_df가 없습니다.")
            return pd.DataFrame()
        
        grouped_by_index = self.grouped_df.set_index('original_index')
        expanded_data = []
        total_excluded = 0
        
        for _, row in eval_df.iterrows():
            original_index = row['original_index']
            middle_source = row['middle_source_model']
            
            if original_index not in grouped_by_index.index:
                continue
            
            original_row = grouped_by_index.loc[original_index]
            
            for expand_model in expand_models:
                               
                if expand_model == middle_source:
                    total_excluded += 1
                    continue
                
                        
                low_response = original_row.get(f'other_{expand_model}', '')
                if not low_response.strip():
                    continue
                
                                        
                expanded_data.append({
                    'question': row['question'],
                    'high_response': row['high_response'],
                    'middle_response': row['middle_response'],
                    'low_response': low_response,
                    'low_source_model': expand_model
                })
        
        logger.info(f"확장 완료 (low_source_model 추적): {len(expanded_data)}개 행, {total_excluded}개 중복 제외")
        return pd.DataFrame(expanded_data)

def get_user_choice(prompt: str, choices: List[str], allow_multiple: bool = False) -> str:
                       
    print(f"\n{prompt}")
    for i, choice in enumerate(choices, 1):
        print(f"  {i}. {choice}")
    if allow_multiple:
        print(f"  {len(choices)+1}. all")
    
    while True:
        try:
            user_input = input(f"\n선택 (1-{len(choices)}{' 또는 all' if allow_multiple else ''}): ").strip().lower()
            if allow_multiple and user_input == 'all':
                return 'all'
            if allow_multiple and ',' in user_input:
                indices = [int(x.strip()) for x in user_input.split(',')]
                if all(1 <= i <= len(choices) for i in indices):
                    return ','.join([choices[i-1] for i in indices])
            
            choice_idx = int(user_input)
            if 1 <= choice_idx <= len(choices):
                return choices[choice_idx - 1]
            print("올바른 번호를 입력하세요.")
        except (ValueError, IndexError):
            print("잘못된 입력입니다. 다시 시도하세요.")
        except KeyboardInterrupt:
            print("\n프로그램을 종료합니다.")
            sys.exit(0)

def print_integrity_report(tracker: DataIntegrityTracker):
                        
    report = tracker.generate_report()
    
    print("\n" + "="*80)
    print("📊 데이터 무결성 리포트")
    print("="*80)
    print(f"초기 공통 인덱스: {report['summary']['initial_count']}개")
    print(f"최종 유효 데이터: {report['summary']['final_valid_count']}개")
    print(f"총 손실: {report['summary']['total_lost_count']}개")
    print(f"보존율: {report['summary']['retention_rate']:.1%}")
    print()
    
    if report['losses_by_category']:
        print("📋 손실 세부사항:")
        category_names = {
            'high_template_missing': 'High 템플릿 파일 누락',
            'middle_json_missing': 'Middle JSON ID 누락',
            'middle_model_missing': 'Middle 모델 파일 누락',
            'low_model_missing': 'Low 모델 파일 누락',
            'embedding_error': '임베딩 처리 오류',
            'empty_response': '빈 응답'
        }
        
        for category, count in report['losses_by_category'].items():
            print(f"  - {category_names.get(category, category)}: {count}개")
            
                                    
            if category in report['detailed_losses']:
                indices = report['detailed_losses'][category]['indices']
                if len(indices) <= 10:
                    indices_str = ', '.join(map(str, indices))
                else:
                    indices_str = ', '.join(map(str, indices[:10])) + f" ... (외 {len(indices)-10}개)"
                print(f"    [{indices_str}]")
    
    print("="*80)

def parse_arguments():
                   
    parser = argparse.ArgumentParser(description="사전 분할 정보 기반 Triplet 전처리 파이프라인")
    
    parser.add_argument("--api_responses_dir", type=str, required=True,
                       help="API responses 디렉토리 경로")
    
    parser.add_argument("--data_split_path", type=str, required=True,
                       help="데이터 분할 파일 경로")
    
    return parser.parse_args()

def main():
    print("="*80 + "\n🎯 사전 분할 정보 기반 Triplet 전처리 파이프라인\n" + "="*80)
    
                     
    integrity_tracker = DataIntegrityTracker()
    
    try:
                   
        args = parse_arguments()
        
                            
        logger.info("데이터 분할 정보 로드 중...")
        split_data = load_data_split(args.data_split_path)
        
                           
        validator = TemplateValidator(args.api_responses_dir, integrity_tracker)
        models, common_indices = validator.validate_all_models()
        
        if not models or not common_indices:
            print("❌ 유효한 모델 또는 공통 파일이 없습니다.")
            return
        
                                
        high_model = get_user_choice("🎯 High response로 사용할 모델을 선택하세요:", list(models.keys()))
        other_models = [model for model in models.keys() if model != high_model]
        
                            
        processor = DataProcessor(args.api_responses_dir, models, common_indices, integrity_tracker)
        grouped_df = processor.create_grouped_data(high_model, other_models)
        
        if len(grouped_df) == 0:
            print("❌ 완전한 데이터가 없습니다.")
            return
        
                                  
        base_choices = ["hard", "easy", "random", "json"]
        middle_mode = get_user_choice("🎲 Middle response 선택 방식:", base_choices + other_models)
        low_mode = get_user_choice("🎲 Low response 선택 방식:", base_choices + other_models)
        
                                
        middle_json_path, low_json_path = None, None
        if middle_mode == 'json':
            middle_json_path = input("Middle response용 JSON 파일 경로> ").strip()
            grouped_df = processor.add_response_from_json_strict(grouped_df, middle_json_path, 'middle_response_json')
        
        if low_mode == 'json':
            low_json_path = input("Low response용 JSON 파일 경로> ").strip()
            grouped_df = processor.add_response_from_json_strict(grouped_df, low_json_path, 'low_response_json')
        
        if len(grouped_df) == 0:
            print("❌ JSON 처리 후 완전한 데이터가 없습니다.")
            print_integrity_report(integrity_tracker)
            return
        
                                    
        triplet_processor = TripletProcessor(integrity_tracker)
        final_df = triplet_processor.process_triplets_with_complete_validation(
            grouped_df, other_models, middle_mode, low_mode)
        
        if len(final_df) == 0:
            print("❌ 완전한 Triplet 데이터가 없습니다.")
            print_integrity_report(integrity_tracker)
            return
        
                                         
        train_df, val_df, test_df = triplet_processor.split_data_by_predefined(final_df, split_data)
        
                                       
        full_train_size = len(train_df)
        print(f"✅ 전체 Train 데이터 {full_train_size}개가 준비되었습니다.")
        
        train_suffix = ""
        answer = input(f"❔ 이 중에서 몇 개를 사용하시겠습니까? (전체 사용은 Enter): ").strip()
        if answer.isdigit():
            requested_size = int(answer)
            if 0 < requested_size <= full_train_size:
                train_df = train_df.sample(n=requested_size, random_state=42).reset_index(drop=True)
                train_suffix = f"_train{requested_size}"
                print(f"✅ Train 데이터 {requested_size}개를 무작위로 선택했습니다.")
            else:
                print(f"⚠️ 잘못된 숫자입니다. 전체 {full_train_size}개를 사용합니다.")
        else:
            print(f"✅ 전체 {full_train_size}개를 사용합니다.")
        
                            
        expand_choice = get_user_choice("📈 확장에 사용할 모델을 선택하세요:", other_models, allow_multiple=True)
        expand_models = other_models if expand_choice == 'all' else expand_choice.split(',')
        
                                                
        val_expanded = triplet_processor.expand_eval_data_with_source_tracking(val_df, expand_models)
        test_expanded = triplet_processor.expand_eval_data_with_source_tracking(test_df, expand_models)
        
                      
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_base_dir = os.path.abspath(os.path.join(script_dir, "..", "vllm_processed_data"))
        expand_part = 'all' if expand_choice == 'all' else '_'.join(sorted(expand_models))
        
                                             
        base_folder_name = f"{high_model}_m-{middle_mode}_l-{low_mode}_{expand_part}_predefined{train_suffix}"
        final_output_dir = os.path.join(output_base_dir, base_folder_name)
        
        if os.path.exists(final_output_dir):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            final_output_dir = f"{final_output_dir}_{timestamp}"
        
        os.makedirs(final_output_dir, exist_ok=True)
        
                                                   
        train_columns = ['question', 'high_response', 'middle_response', 'low_response']
        eval_columns = ['question', 'high_response', 'middle_response', 'low_response', 'low_source_model']
        
        train_df[train_columns].to_csv(os.path.join(final_output_dir, "train.csv"), index=False, encoding='utf-8-sig')
        val_expanded[eval_columns].to_csv(os.path.join(final_output_dir, "val.csv"), index=False, encoding='utf-8-sig')
        test_expanded[eval_columns].to_csv(os.path.join(final_output_dir, "test.csv"), index=False, encoding='utf-8-sig')
        
                                
        integrity_report = integrity_tracker.generate_report()
        
        config = {
            "output_directory": final_output_dir,
            "api_responses_directory": args.api_responses_dir,
            "data_split_path": args.data_split_path,
            "high_model": high_model,
            "middle_response_mode": middle_mode,
            "middle_response_json": middle_json_path,
            "low_response_mode": low_mode,
            "low_response_json": low_json_path,
            "expand_models": expand_models,
            "data_counts": {
                "train": len(train_df),
                "val_expanded": len(val_expanded),
                "test_expanded": len(test_expanded)
            },
            "data_integrity": integrity_report,
            "features": {
                "low_source_model_tracking": True,
                "histogram_visualization_support": True,
                "completeness_guaranteed": True,
                "predefined_data_split": True,             
                "interactive_train_sampling": True
            },
            "train_sampling_info": {
                "original_train_size": full_train_size,
                "final_train_size": len(train_df),
                "train_suffix": train_suffix
            },
            "split_info": {
                "original_train_ids": len(split_data['train_ids']),
                "original_val_ids": len(split_data['validation_ids']),
                "original_test_ids": len(split_data['test_ids']),
                "used_predefined_split": True
            },
            "timestamp": datetime.now().isoformat()
        }
        
        with open(os.path.join(final_output_dir, "processing_config.json"), 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        
                            
        with open(os.path.join(final_output_dir, "data_integrity_report.json"), 'w', encoding='utf-8') as f:
            json.dump(integrity_report, f, indent=2, ensure_ascii=False)
        
                
        print_integrity_report(integrity_tracker)
        
        print("\n" + "="*80 + "\n✅ 사전 분할 정보 기반 Triplet 전처리 완료!\n" + "="*80)
        print(f"📁 출력 디렉토리: {final_output_dir}")
        print(f"📄 생성된 파일:")
        print(f"  - train.csv ({len(train_df)}개)")
        print(f"  - val.csv ({len(val_expanded)}개) - low_source_model 컬럼 포함")
        print(f"  - test.csv ({len(test_expanded)}개) - low_source_model 컬럼 포함")
        print(f"  - processing_config.json (설정)")
        print(f"  - data_integrity_report.json (무결성 리포트)")
        print(f"🎯 사전 분할 정보를 사용하여 데이터 유출 방지!")
        print(f"📊 fptrain7.py의 점수 분포 시각화 기능 완벽 지원!")
        
        if train_suffix:
            print(f"✨ Train 데이터 샘플링: {full_train_size} → {len(train_df)}개 (폴더명: {train_suffix})")
        
        print("="*80)
        
    except (KeyboardInterrupt, EOFError):
        print("\n\n⚠️ 사용자에 의해 중단되었습니다.")
    except Exception as e:
        print(f"\n❌ 오류 발생: {e}")
        logger.error("처리 중 오류", exc_info=True)

if __name__ == "__main__":
    main()
