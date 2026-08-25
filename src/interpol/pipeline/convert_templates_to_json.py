                      
                       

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
import json
import logging
import re
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("tmpl2json")

EMOJI_RE = re.compile(
    "[" 
    "\U0001F600-\U0001F64F"             
    "\U0001F300-\U0001F5FF"               
    "\U0001F680-\U0001F6FF"             
    "\U0001F1E0-\U0001F1FF"         
    "\U00002702-\U000027B0"            
                                        
    "]+", flags=re.UNICODE
)
ID_RE = re.compile(r'_template_(\d+)\.txt$')

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    text = EMOJI_RE.sub('', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def find_files_recursively(search_root: Path, model_name: str, start_id: int, end_id: int) -> List[Path]:
\
\
       
    pattern = f"{model_name}_template_*.txt"
    files = [p for p in search_root.rglob(pattern) if p.is_file()]
    files = [p for p in files if ID_RE.search(p.name)]
    files = [p for p in files if start_id <= int(ID_RE.search(p.name).group(1)) <= end_id]
    files.sort(key=lambda p: int(ID_RE.search(p.name).group(1)))
    return files

def parse_one_file(file_path: Path) -> Tuple[str, str, str]:
\
\
       
    content = file_path.read_text(encoding='utf-8', errors='ignore')
    if "###Response:" not in content:
        raise ValueError("태그 '###Response:' 없음")

    head, response = content.split("###Response:", 1)
    response = response.strip()

                       
    if "###Instruction:" in head:
        head = head.split("###Instruction:", 1)[1]
    head = head.strip()

              
    if "###Input:" in head:
        inst, inp = head.split("###Input:", 1)
        instruction = inst.strip()
        input_text = inp.strip()
    else:
        instruction = head.strip()
        input_text = ""

    return clean_text(instruction), clean_text(input_text), clean_text(response)

def convert_to_json(model_name: str, search_root: str, output_file: str, start_id: int = 1, end_id: int = 1500):
    root = Path(search_root)
    if not root.exists():
        raise FileNotFoundError(f"search_root가 존재하지 않습니다: {root}")

    files = find_files_recursively(root, model_name, start_id, end_id)
    if not files:
        raise FileNotFoundError(
            f"파일을 찾지 못했습니다. 패턴: **/{model_name}_template_[{start_id}..{end_id}].txt @ {root}"
        )

    results = []
    processed, skipped_no_tag, parse_errors = 0, 0, 0
    seen_ids = set()

    for fp in tqdm(files, desc=f"Converting {model_name} .txt → .json"):
        try:
            m = ID_RE.search(fp.name)
            file_id = m.group(1) if m else None
            if not file_id:
                parse_errors += 1
                logger.warning(f"[ID 누락] {fp}")
                continue

            instr, inp, ans = parse_one_file(fp)
            if not ans:
                skipped_no_tag += 1
                logger.warning(f"[응답 없음] {fp}")
                continue

            results.append({
                "id": file_id,
                "instruction": instr,
                "input": inp,
                "answer": ans
            })
            processed += 1
            seen_ids.add(int(file_id))
        except ValueError as ve:
            skipped_no_tag += 1
            logger.warning(f"[태그 없음] {fp} - {ve}")
        except Exception as e:
            parse_errors += 1
            logger.warning(f"[파싱 오류] {fp} - {e}")

    if not results:
        raise RuntimeError("처리 결과가 비어 있습니다. 태그/형식 확인 필요.")

    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', encoding='utf-8') as f:
        json.dump({"results": results}, f, indent=2, ensure_ascii=False)

    expected = set(range(start_id, end_id + 1))
    missing = sorted(list(expected - seen_ids))
    logger.info(f"✅ 완료: {processed}개 저장 → {out}")

    print("\n📊 변환 결과 통계")
    print(f" - 처리된 파일 수: {processed}")
    print(f" - '###Response:' 없음/태그 문제: {skipped_no_tag}")
    print(f" - 기타 파싱 오류: {parse_errors}")
    if missing:
        head = ", ".join(map(str, missing[:10]))
        tail = ", ".join(map(str, missing[-10:])) if len(missing) > 20 else ""
        more = f"... (총 {len(missing)}개 누락)" if len(missing) > 20 else ""
        print(f" - 누락 ID(일부): {head}{(', ' + tail) if tail else ''} {more}")

def main():
    ap = argparse.ArgumentParser(description="Recursively convert template .txt files to JSON.")
    ap.add_argument("--model_name", required=True, help="예: qwen4b_gemini_pro, gpt4o, claude3.5 등")
    ap.add_argument("--search_root", required=True, help="재귀 검색을 시작할 루트 디렉토리")
    ap.add_argument("--output_file", required=True, help="저장할 JSON 파일 경로 (…/xxx.json)")
    ap.add_argument("--start_id", type=int, default=1, help="처리 시작 ID (기본 1)")
    ap.add_argument("--end_id", type=int, default=1500, help="처리 끝 ID (기본 1500)")
    args = ap.parse_args()

    convert_to_json(
        model_name=args.model_name,
        search_root=args.search_root,
        output_file=args.output_file,
        start_id=args.start_id,
        end_id=args.end_id
    )

if __name__ == "__main__":
    main()
