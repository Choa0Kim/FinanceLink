import os
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

# 1. 환경 변수 및 모델 초기 설정
load_dotenv()

# 모델 및 벡터 DB 로드 (서버 시작 시 한 번만 실행됨)
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True),
    device_map="auto"
)

embeddings = HuggingFaceEmbeddings(model_name="jhgan/ko-sroberta-multitask")
# 기존에 저장된 vector_db를 불러옵니다.
vector_db = FAISS.load_local("vector_db", embeddings, allow_dangerous_deserialization=True)


# 2. 상태(State) 정의: 노드 간에 전달될 데이터 바구니
class AgentState(TypedDict):
    question: str
    context: str
    answer: str


# 3. 노드(Node) 정의: 실제 RAG 로직 수행
def retrieve_node(state: AgentState):
    """질문과 관련된 은행 상품 정보를 검색합니다."""
    print(f"--- [Step 1] 지식 검색 시작: {state['question']} ---")
    docs = vector_db.similarity_search(state['question'], k=3)
    context = "\n".join([d.page_content for d in docs])
    return {"context": context}


def generate_node(state: AgentState):
    """검색된 정보를 바탕으로 답변을 생성합니다."""
    print("--- [Step 2] 답변 생성 중 ---")

    prompt = f"""당신은 은행 상담원입니다. 아래 데이터를 바탕으로 답하세요.
[데이터]:
{state['context']}

질문: {state['question']}
답변:"""

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.3)

    response = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
    return {"answer": response.strip()}


# 4. 그래프(Graph) 설계: 흐름도 그리기
workflow = StateGraph(AgentState)

# 노드 등록
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

# 흐름 연결: 시작 -> 검색 -> 생성 -> 종료
workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

# 최종 컴파일
graph = workflow.compile()