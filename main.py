import os
import time
import torch
import logging
import warnings
import uvicorn
from dotenv import load_dotenv  # .env 로드를 위한 추가
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from langsmith import traceable
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# ==========================================
# 1. 환경 변수 로드 (.env 파일 읽기)
# ==========================================
load_dotenv()  # 이 한 줄로 .env의 모든 설정이 os.environ에 들어갑니다.

logging.disable(logging.CRITICAL)
warnings.filterwarnings("ignore")

# ==========================================
# 2. FastAPI 서버 설정
# ==========================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str


# ==========================================
# 3. 모델 및 벡터 DB 초기화
# ==========================================
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
DB_PATH = "vector_db"
DATA_PATH = "data/products.txt"

print(f"📂 모델 로딩 중: {MODEL_ID} (RTX 5060 Ti 가동)")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto"
)

embeddings = HuggingFaceEmbeddings(model_name="jhgan/ko-sroberta-multitask")

# 벡터 DB 로드 또는 생성 로직
if os.path.exists(DB_PATH):
    print("✅ 기존 벡터 DB를 불러옵니다.")
    vector_db = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
else:
    print("🆕 새로운 벡터 DB를 생성합니다.")
    if not os.path.exists(DATA_PATH):
        os.makedirs("data", exist_ok=True)
        with open(DATA_PATH, "w", encoding="utf-8") as f:
            f.write("[예금] 기본 예금: 금리 3.0%. data/products.txt에 내용을 더 추가하세요.")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        bank_info = f.readlines()

    vector_db = FAISS.from_texts(bank_info, embeddings)
    vector_db.save_local(DB_PATH)
    print(f"✅ 벡터 DB 생성이 완료되어 '{DB_PATH}'에 저장되었습니다.")


# ==========================================
# 3-1. 추적을 위한 로직 함수화 (구조 보존)
# ==========================================

# 랭스미스 추적을 위해 검색과 생성 부분을 별도 함수로 분리했습니다.
# 이렇게 하면 기존에 의도하셨던 '단계별 추적'이 가능해집니다.

@traceable(name="Knowledge_Retrieval")
def get_context(user_input):
    docs = vector_db.similarity_search(user_input, k=3)
    return "\n".join([d.page_content for d in docs])


@traceable(name="LLM_Generation")
def get_llm_response(user_input, context):
    # 시간 측정
    t0 = time.time()
    # 사용님이 작성하신 프롬프트 구조를 100% 그대로 유지했습니다.
    system_prompt = f"""당신은 은행의 전문 상담원입니다. 아래의 [은행 상품 데이터]를 바탕으로 고객의 질문에 친절하게 답하세요.

    [지침]
    1. 반드시 **마크다운(Markdown)** 형식을 사용하여 답변을 구조화하세요.
       - 주요 키워드나 수치는 **굵게(**...**)** 표시하세요.
       - 항목이 여러 개일 경우 **글머리 기호(List)**를 사용하세요.
       - 필요하다면 ### 를 사용하여 소제목을 구분하세요.
    2. [은행 상품 데이터]에 질문과 관련된 내용이 있다면 이를 우선적으로 설명하세요.
    3. 데이터에 구체적인 수치가 없다면, 일반적인 금융 상식을 조언하되 "정확한 내용은 영업점 확인이 필요하다"는 안내를 덧붙이세요.
    4. 질문이 은행 업무와 무관하다면 정중하게 거절하세요.
    5. 답변 시작은 "반갑습니다, 고객님!"으로 시작하며 매우 친절한 말투를 유지하세요.

[은행 상품 데이터]:
{context}

질문: {user_input}
답변:"""

    messages = [{"role": "user", "content": system_prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    tokenize_time = time.time() - t0  # 토크나이징 소요 시간

    # 모델 생성 (Inference) 시간 측정
    t1 = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    generate_time = time.time() - t1  # 모델 생성 소요 시간

    # 3. 디코딩 시간 측정 시작
    t2 = time.time()

    return tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

    decode_time = time.time() - t2  # 디코딩 소요 시간

    print("\n" + "="*50)
    print("📊 [성능 리포트 - 실시간 측정]")
    print(f"1. 토크나이징(입력 처리): {tokenize_time:.4f}초")
    print(f"2. 모델 추론(답변 생성): {generate_time:.4f}초 🔥")
    print(f"3. 디코딩(텍스트 변환): {decode_time:.4f}초")
    print("-" * 50)
    print(f"🚀 총 응답 시간: {tokenize_time + generate_time + decode_time:.4f}초")
    print(f"📥 입력 토큰 수: {inputs.input_ids.shape[1]} tokens")
    print("="*50 + "\n")

# ==========================================
# 4. RAG 추론 API (구조 최적화)
# ==========================================
@app.post("/chat")
@traceable(name="Bank_RAG_Inquiry")
def chat(request: ChatRequest):  # async를 제거했습니다 (LLM 추론 시 권장)
    try:
        user_input = request.message

        # 1. 검색 단계
        context = get_context(user_input)
        print(f"context = {context}")

        # 2. 답변 생성 단계
        response = get_llm_response(user_input, context)
        print(f"response = {response}")

        return {"answer": response.strip()}

    except Exception as e:
        print(f"Error: {e}")
        return {"error": str(e)}


# ==========================================
# 5. 실행
# ==========================================
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)