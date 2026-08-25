                      
                       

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
import logging
import json
import shutil
from collections import OrderedDict
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def blend_models(base_model_path: str, tuned_model_path: str, output_path: str, alpha: float, device: str = "cpu"):
    logger.info("모델 블렌딩 시작 (v2 - 설계도 자동 복사)")

                     
    logger.info(f"'{base_model_path}' 에서 베이스 모델 로드 중...")
                                                            
    base_model_config = AutoConfig.from_pretrained(base_model_path, trust_remote_code=True)
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path, config=base_model_config, trust_remote_code=True).to(device)
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)

    logger.info(f"'{tuned_model_path}' 에서 fine-tuned 모델 로드 중...")
    tuned_model = AutoModelForCausalLM.from_pretrained(tuned_model_path).to(device)

    base_model.eval(); tuned_model.eval()

                  
    base_state_dict = base_model.state_dict()
    tuned_state_dict = tuned_model.state_dict()
    blended_state_dict = OrderedDict()
    logger.info(f"alpha={alpha} 값으로 모델 가중치 혼합 시작...")

    for key in tqdm(tuned_state_dict.keys(), desc="Blending parameters"):
        if key not in base_state_dict: continue
        base_param = base_state_dict[key].to(torch.float32)
        tuned_param = tuned_state_dict[key].to(torch.float32)
        blended_param = (1 - alpha) * base_param + alpha * tuned_param
        blended_state_dict[key] = blended_param.to(base_param.dtype)

                                
    logger.info("혼합된 가중치를 새 모델에 로드 중...")
    base_model.load_state_dict(blended_state_dict)

    logger.info(f"혼합된 모델을 '{output_path}' 경로에 저장합니다...")
    os.makedirs(output_path, exist_ok=True)
    base_model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

                                   
    try:
                                                 
        original_files_path = base_model.config._name_or_path
        logger.info(f"원본 설계도 파일 경로: {original_files_path}")
        
                   
        copied_py_files = 0
        for filename in os.listdir(original_files_path):
            if filename.endswith(".py"):
                shutil.copy2(os.path.join(original_files_path, filename), output_path)
                logger.info(f" - 설계도 복사: {filename}")
                copied_py_files += 1

        if copied_py_files == 0:
             logger.warning("경고: 복사할 .py 설계도 파일을 찾지 못했습니다. `trust_remote_code=True`가 필요할 수 있습니다.")

                                                     
        output_config_path = os.path.join(output_path, 'config.json')
        with open(output_config_path, 'r+', encoding='utf-8') as f:
            config_data = json.load(f)
            config_data['auto_map'] = base_model_config.auto_map
            config_data['trust_remote_code'] = True
            f.seek(0)
            json.dump(config_data, f, indent=2)
            f.truncate()
        logger.info("config.json에 'auto_map' 및 'trust_remote_code' 설정 완료.")

    except Exception as e:
        logger.error(f"설계도 파일 자동 복사 중 오류 발생: {e}")
        logger.warning("vLLM에서 모델을 사용하려면 수동으로 .py 파일들을 복사하고 config.json을 수정해야 할 수 있습니다.")


    logger.info("✅ 모델 혼합 및 설계도 복사가 모두 완료되었습니다.")

def main():
    parser = argparse.ArgumentParser(description="두 모델의 가중치를 혼합하는 스크립트 (v2)")
    parser.add_argument("--base_model_path", type=str, required=True, help="원본 베이스 모델 경로")
    parser.add_argument("--tuned_model_path", type=str, required=True, help="Fine-tuning된 모델의 로컬 경로")
    parser.add_argument("--output_path", type=str, required=True, help="결과물 모델을 저장할 경로")
    parser.add_argument("--alpha", type=float, required=True, help="혼합 비율 (0.0 ~ 1.0)")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="사용할 장치")
    args = parser.parse_args()
    blend_models(args.base_model_path, args.tuned_model_path, args.output_path, args.alpha, args.device)

if __name__ == "__main__":
    main()
    
    
