# 📈 FinanceLink: RAG 기반 지능형 금융 정보 상담 플랫폼 프로토타입

**FinanceLink**는 흩어져 있는 금융 상품 정보를 **RAG(Retrieval-Augmented Generation)** 기술로 통합하여, 사용자의 질문에 정확한 근거를 바탕으로 답변하는 로컬 AI 상담 서비스 프로토타입입니다. 

단순한 생성형 AI의 한계를 넘어, 실제 내부 데이터(`products.txt`)를 기반으로 신뢰성 있는 금융 정보를 제공하는 데 초점을 맞추었습니다.

---

## 🛠️ 기술 스택 (Tech Stack)

### **AI & Backend**
* **Framework**: **FastAPI** (Python)
* **LLM**: **Qwen2.5-3B-Instruct** (4-bit Quantization / BitsAndBytes 적용)
* **Vector DB**: **FAISS** (Local Vector Store)
* **Embedding**: `jhgan/ko-sroberta-multitask` (HuggingFace)
* **Orchestration**: **LangSmith** (`@traceable`을 이용한 단계별 성능 모니터링)
* **Hardware**: GPU-accelerated Inference (**RTX 5060 Ti** 가동)

### **Frontend**
* **Core**: HTML5, CSS3, JavaScript (Vanilla JS)
* **UI Framework**: **Bootstrap 5.3.3** (Responsive Grid System)
* **Icons**: Bootstrap Icons

---

## ✨ 핵심 기능 (Key Features)

### 1. 근거 기반 금융 상담 (Knowledge-Based Consultation)
* **데이터 기반 답변**: LLM이 자체 지식으로만 답하지 않고, `products.txt`에 저장된 최신 금융 상품 정보를 실시간으로 검색하여 답변합니다.
* **할루시네이션(환각) 방지**: RAG 구조를 통해 검증된 데이터 범위 내에서만 답변하며, 정보가 부족할 경우 "정확한 내용은 영업점 확인이 필요하다"는 안내를 수행합니다.

### 2. 고성능 로컬 추론 및 실시간 모니터링
* **성능 리포트**: 답변 생성 시 **토크나이징 → 모델 추론 → 디코딩**에 걸리는 시간을 실시간으로 측정하여 성능을 관리합니다.
* **추적성(Observability)**: **LangSmith**를 연동하여 '검색(Retrieval)'과 '생성(Generation)' 단계를 분리 추적함으로써 답변의 품질을 개선합니다.

### 3. 사용자 중심의 반응형 UX 설계
* **인지 부하 최소화**: 산업심리학적 관점에서 유저 시나리오를 분석하여, 마이페이지와 홈 이동 버튼을 최상단에 배치하여 접근 단계를 최적화했습니다.
* **반응형 레이아웃**: 모바일 환경(768px 미만)에서 섹션 배치가 자동으로 최적화되는 유연한 그리드 시스템을 적용했습니다.

---

## 🏗️ 시스템 구조 (System Flow)

1.  **사용자 질문**: 채팅창을 통해 금융 상품 관련 문의 입력.
2.  **컨텍스트 검색**: `FAISS` 벡터 DB에서 질문과 가장 유사한 상품 정보(Context) 추출.
3.  **지능형 답변**: 검색된 정보와 페르소나(은행 상담원)를 결합하여 `Qwen2.5` 모델이 최종 답변 생성.
4.  **실시간 모니터링**: 전체 과정의 성능 및 흐름을 `LangSmith` 대시보드에 실시간 기록.

---

## 🔍 트러블슈팅 & 최적화 (Troubleshooting)

### 1. 보안 및 아키텍처 고도화
* **문제**: 초기 브라우저 기반 호출 방식은 API 키 노출 위험이 있고 로컬 PC의 연산 자원을 활용하기 어려웠습니다.
* **해결**: **FastAPI** 백엔드 서버를 구축하여 API 키를 서버측(`.env`)에 은닉하고, 무거운 AI 추론 로직을 서버(GPU)에서 처리하도록 구조를 개선했습니다.

### 2. 로컬 환경에서의 LLM 추론 성능 확보
* **문제**: 3B 파라미터 모델을 로컬에서 구동할 때 메모리 부족 및 응답 지연 현상 발생.
* **해결**: `BitsAndBytes` 라이브러리를 통해 **4-bit 양자화(NF4)** 기술을 적용, RTX 5060 Ti 환경에서 메모리 점유율을 낮추고 실시간 응답 속도를 확보했습니다.

### 3. 프론트엔드 레이아웃 간섭 해결
* **문제**: 외부 CSS와 부트스트랩 그리드 속성 충돌로 인한 모바일 뷰 깨짐.
* **해결**: 레이아웃을 강제하는 불필요한 스타일을 제거하고 부트스트랩 표준 그리드 구조(`col-md-*`)로 통일하여 해결했습니다.

---

## 🚀 시작하기 (Getting Started)

1.  **필수 라이브러리 설치**
    ```bash
    pip install fastapi uvicorn torch transformers bitsandbytes langsmith langchain-community langchain-huggingface python-dotenv faiss-cpu
    ```
2.  **환경 변수 설정**
    * `.env` 파일을 생성하고 `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` 등을 설정합니다.
3.  **백엔드 서버 실행**
    ```bash
    python main.py
    ```
4.  **프론트엔드 접속**
    * 브라우저에서 `main.html`을 실행하여 상담 서비스를 체험합니다.

---

## 📝 프로젝트 후기
* **데이터 신뢰성의 중요성**: 금융 서비스에서 AI는 "얼마나 말을 잘하느냐"보다 **"얼마나 정확한 데이터를 제공하느냐"**가 핵심임을 깨닫고 RAG 구조를 직접 구현해본 값진 경험이었습니다.
* **엔지니어링 역량 확장**: 단순 API 활용을 넘어, 로컬 모델의 양자화 서빙과 벡터 DB 구축 등 **MLOps 인프라**의 전 과정을 직접 구현하며 AI 엔지니어로서의 기초를 다졌습니다.