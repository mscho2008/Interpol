                      
                       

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
   

from __future__ import annotations
import argparse, json, logging, os, re
from datetime import datetime
from typing import List, Dict
import numpy as np, torch
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                         DataCollatorForLanguageModeling,
                         Trainer, TrainingArguments)
from tqdm import tqdm

                                                     

logging.basicConfig(level=logging.INFO,
                   format="%(asctime)s - %(levelname)s - %(message)s",
                   datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger(__name__)

_EMOJI_RE = re.compile(
    "["  "\U0001F600-\U0001F64F"  "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"  "\U0001F1E0-\U0001F1FF"  "]+", flags=re.UNICODE)

def clean_text(t: str) -> str:
    if not isinstance(t, str):
        t = str(t)
    return re.sub(r"\s+", " ", _EMOJI_RE.sub("", t)).strip()

                                                      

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

def load_template_data_with_split(style: str, dir_: str, split_data: Dict[str, List[int]]) -> Dict[str, List[Dict]]:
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
       
    folder = os.path.join(dir_, f"{style}_templates")
    if not os.path.exists(folder):
        raise FileNotFoundError(f"템플릿 폴더를 찾을 수 없습니다: {folder}")
    
                        
    all_data = {}
    
    for i in range(1, 1401):            
        fpath = os.path.join(folder, f"{style}_template_{i}.txt")
        if not os.path.exists(fpath):
            continue
        
        try:
            txt = open(fpath, encoding="utf-8").read()
            if "###Response:" not in txt:
                continue
            
            inst_part, resp = txt.split("###Response:", 1)
            if "###Input:" in inst_part:
                inst, inp = inst_part.split("###Input:", 1)
                instr, inp = clean_text(inst.replace("###Instruction:", "")), clean_text(inp)
            else:
                instr, inp = clean_text(inst_part.replace("###Instruction:", "")), ""
            
            resp = clean_text(resp)
            if not instr or not resp:
                continue
            
            fmt = f"###Instruction:\n{instr}\n"
            if inp:
                fmt += f"###Input:\n{inp}\n"
            fmt += f"###Response:\n{resp}"
            
            all_data[i] = dict(index=i, instruction=instr, input=inp,
                              response=resp, formatted_text=fmt)
        
        except Exception as e:
            logger.warning(f"파일 로드 오류 {fpath}: {e}")
            continue
    
                      
    result = {
        'train': [],
        'validation': [],
        'test': []
    }
    
    for split_name, ids in [('train', split_data['train_ids']),
                           ('validation', split_data['validation_ids']),
                           ('test', split_data['test_ids'])]:
        for id_ in ids:
            if id_ in all_data:
                result[split_name].append(all_data[id_])
    
    logger.info(f"사전 분할 데이터 로드 완료:")
    logger.info(f"  - Train: {len(result['train'])}개 (실제 로드)")
    logger.info(f"  - Validation: {len(result['validation'])}개 (실제 로드)")
    logger.info(f"  - Test: {len(result['test'])}개 (실제 로드)")
    
    if not result['train']:
        raise ValueError(f"Train 데이터가 없습니다: {folder}")
    
    return result

class FullDS(Dataset):
                                
    def __init__(self, data, tok, max_len=512):
        self.d, self.tk, self.L = data, tok, max_len

    def __len__(self):
        return len(self.d)

    def __getitem__(self, i):
        return self.tk(self.d[i]["formatted_text"],
                      truncation=True, max_length=self.L,
                      padding=False, return_tensors=None)

                                                     

class ModelTrainer:
                      
    def __init__(self, base, out, max_len):
        self.out, self.L = out, max_len
        self.tk = AutoTokenizer.from_pretrained(base)
        if self.tk.pad_token is None:
            self.tk.pad_token = self.tk.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            base, torch_dtype=torch.bfloat16, device_map="auto")

    def _args(self, ep, bs, lr) -> TrainingArguments:
                      
        kw = dict(output_dir=self.out, num_train_epochs=ep,
                  per_device_train_batch_size=bs,
                  per_device_eval_batch_size=bs,
                  learning_rate=lr, warmup_steps=100, weight_decay=0.01,
                  logging_dir=f"{self.out}/logs", logging_steps=10,
                  save_strategy="epoch", eval_strategy="epoch",
                  save_total_limit=2, load_best_model_at_end=True,
                  metric_for_best_model="eval_loss", greater_is_better=False,
                  bf16=True, fp16=False, report_to=None,
                  remove_unused_columns=False)
        return TrainingArguments(**kw)

    def train(self, tr, val, ep, bs, lr):
                      
        collator = DataCollatorForLanguageModeling(tokenizer=self.tk, mlm=False)
        trainer = Trainer(model=self.model,
                         args=self._args(ep, bs, lr),
                         train_dataset=FullDS(tr, self.tk, self.L),
                         eval_dataset=FullDS(val, self.tk, self.L),
                         data_collator=collator)
        
        logger.info("학습 시작 (사전 분할 데이터)")
        trainer.train()
        logger.info("학습 종료")
        
        trainer.save_model()
        self.tk.save_pretrained(self.out)
        return trainer.state.log_history                      

                                                      

class Evaluator:
                       
    def __init__(self, path):
        self.tk = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, device_map="auto").eval()
        self.embed = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    @torch.no_grad()
    def ppl(self, data, bs=4):
                           
        ds = FullDS(data, self.tk, 512)
        col = DataCollatorForLanguageModeling(tokenizer=self.tk, mlm=False)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=col)
        tot_loss, tot_tok = 0.0, 0
        
        for batch in tqdm(loader, desc="PPL"):
            batch = {k:v.to(self.model.device) for k,v in batch.items()}
            out = self.model(**batch)
            tot_loss += out.loss.item() * batch["input_ids"].size(0)
            tot_tok += batch["input_ids"].size(0)
        
        return float(np.exp(tot_loss / tot_tok))

    @torch.no_grad()
    def semsim(self, data, n=100):
                        
        samp = data[:n] if n < len(data) else data
        sims = []
        
        for it in tqdm(samp, desc="SemSim"):
            prompt = f"###Instruction:\n{it['instruction']}\n"
            if it['input']:
                prompt += f"###Input:\n{it['input']}\n"
            prompt += "###Response:\n"
            
            gen = self.model.generate(
                **self.tk(prompt, return_tensors="pt").to(self.model.device),
                max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tk.eos_token_id, eos_token_id=self.tk.eos_token_id)
            
            gen_txt = self.tk.decode(gen[0], skip_special_tokens=True)[len(prompt):].strip()
            emb = self.embed.encode([it['response'], gen_txt])
            sims.append(cosine_similarity([emb[0]], [emb[1]])[0][0])
        
        return float(np.mean(sims))

                                                     

def parse() -> argparse.Namespace:
                   
    p = argparse.ArgumentParser(description="사전 분할 데이터 기반 Full-parameter fine-tuning")
    
    p.add_argument("--base_model_name", required=True,
                   help="베이스 모델명 (예: Qwen/Qwen3-4B)")
    p.add_argument("--target_style", required=True,
                   help="타겟 스타일 (모델명, 예: gpt4o)")
    p.add_argument("--epochs", type=int, default=3,
                   help="학습 에포크 수 (기본값: 3)")
    p.add_argument("--batch_size", type=int, default=4,
                   help="배치 크기 (기본값: 4)")
    p.add_argument("--lr", type=float, default=1e-5,
                   help="학습률 (기본값: 1e-5)")
    p.add_argument("--max_length", type=int, default=512,
                   help="최대 시퀀스 길이 (기본값: 512)")
    p.add_argument("--output_dir", type=str,
                   help="출력 디렉토리 (기본값: 자동 생성)")
    p.add_argument("--eval_samples", type=int, default=100,
                   help="평가용 샘플 수 (기본값: 100)")
    
                      
    p.add_argument("--api_responses_dir", type=str, required=True,
                   help="정제된 API responses 디렉토리 경로")
    p.add_argument("--data_split_path", type=str, required=True,
                   help="데이터 분할 파일 경로")
    
    return p.parse_args()

def main():
                  
    print("="*80 + "\n🚀 사전 분할 데이터 기반 Full-parameter Fine-tuning\n" + "="*80)
    
    a = parse()
    
                
    if a.output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = a.base_model_name.split("/")[-1]
        a.output_dir = f"./results/{base}_clone_{a.target_style}_{ts}_presplit"
    
    os.makedirs(a.output_dir, exist_ok=True)

    try:
                            
        logger.info("데이터 분할 정보 로드 중...")
        split_data = load_data_split(a.data_split_path)
        
                             
        logger.info(f"타겟 스타일 '{a.target_style}' 데이터 로드 중...")
        data_splits = load_template_data_with_split(a.target_style, a.api_responses_dir, split_data)
        
        train_data = data_splits['train']
        val_data = data_splits['validation']
        test_data = data_splits['test']
        
        logger.info(f"최종 데이터 분할: Train {len(train_data)}, Val {len(val_data)}, Test {len(test_data)}")

                                
        trainer = ModelTrainer(a.base_model_name, a.output_dir, a.max_length)
        log_history = trainer.train(train_data, val_data, a.epochs, a.batch_size, a.lr)

                                   
        logger.info("학습된 모델 평가 중...")
                                     
                                
                                                   

                                                 
        summary = {
            "training_config": {
                "base_model": a.base_model_name,
                "target_style": a.target_style,
                "epochs": a.epochs,
                "batch_size": a.batch_size,
                "learning_rate": a.lr,
                "max_length": a.max_length,
                "api_responses_dir": a.api_responses_dir,
                "data_split_path": a.data_split_path,
                "pre_split_training": True         
            },
            "epoch_metrics": log_history,
            "final_metrics": {
                                                   
                                                
                "n_train": len(train_data),
                "n_val": len(val_data),
                "n_test": len(test_data)
            },
            "data_info": {
                "data_structure": "pre_split_1000_200_200",
                "train_data_only": "1000_samples",
                "no_data_leakage": True         
            },
            "timestamp": datetime.now().isoformat()
        }

        with open(os.path.join(a.output_dir, "run_summary.json"),
                  "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

                  
        print("\n" + "="*80)
        print("✅ 사전 분할 데이터 기반 Full Fine-tuning 완료!")
        print("="*80)
        print(f"📁 모델 저장 경로: {a.output_dir}")
        print(f"📊 최종 평가 결과:")
                                             
                                                      
        print(f"📄 상세 로그: run_summary.json")
        print(f"🎯 학습 데이터: {len(train_data)}개 (Train 세트만 사용)")
        print(f"🔒 데이터 유출 방지: 검증/테스트 데이터 완전 분리")
        print("="*80)

    except Exception as e:
        logger.error(f"학습 중 오류 발생: {e}", exc_info=True)
        print(f"\n❌ 오류 발생: {e}")

if __name__ == "__main__":
    main()
