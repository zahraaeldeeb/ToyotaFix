import re
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from google import genai
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import PydanticOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

DATA_DIR = Path(__file__).parent / "data"
PDF_PATH = DATA_DIR / "OM12F00U.pdf"
CSV_PATH = Path(__file__).parent / "obd2-codes.csv"
PDF_URL = "https://www.toyota.ca/content/dam/toyota/documents/manuals/en/OM12F00U/OM12F00U.pdf"
MODEL_NAME = "gemini-3.5-flash-lite"
EMBEDDING_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
TOP_K = 5
WEB_URLS = [
    "https://lemon-manuals.la/Toyota/2014/Corolla%20LE%20Eco/Repair%20and%20Diagnosis/General%20Information/Towing/Introduction%20%28General%20Information%29%20%28Model%20Code%3A%20ZRE172%29/How%20To%20Troubleshoot%20Ecu%20Controlled%20Systems/How%20To%20Proceed%20With%20Troubleshooting%20%5B04%2F2014%20-%2008%2F2016%5D/How%20To%20Proceed%20With%20Troubleshooting%20%5B04%2F2014%20-%2008%2F2016%5D/",

    "https://lemon-manuals.la/Toyota/2019/Corolla%20SE%2C%204D%20Sedan%2C%20Standard%20Trans/Repair%20and%20Diagnosis%20%28Single%20Page%29/Brakes/Anti-Lock%20Brakes/Anti-Lock%20Brake%20System%20-%20Diagnostics%20-%20Introduction%20%28Model%20Code%3A%20ZRE172%29/Anti-Lock%20Brake%20System/Problem%20Symptoms%20Table%20%5B04%2F2014%20-%2008%2F2017%5D/Problem%20Symptoms%20Table%20%5B04%2F2014%20-%2008%2F2017%5D/"
]


class CarAnswer(BaseModel):
    steps: list[str] = Field(description="كل خطوات التعامل الموجودة في المصدر بالترتيب، من غير ما تختصر")
    warnings: list[str] = Field(description="حاجات ممنوع تعملها للأمان، مش أعراض العطل")
    pages: list[str] = Field(description="أرقام الصفحات المستخدمة")
    enough_info: bool = Field(description="هل المصدر كفاية للإجابة")


parser = PydanticOutputParser(pydantic_object=CarAnswer)


def download_manual():
    DATA_DIR.mkdir(exist_ok=True)
    response = requests.get(PDF_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError("الملف اللي نزل مش PDF")
    PDF_PATH.write_bytes(response.content)


@st.cache_resource(show_spinner="بجهز دليل العربية، أول مرة بتاخد وقت...")
def load_resources():
    if not PDF_PATH.exists():
        download_manual()

    pages = PyPDFLoader(str(PDF_PATH)).load()
    pages = [p for p in pages if len(p.page_content.strip()) > 100]
    web_pages = WebBaseLoader(web_paths=WEB_URLS).load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
    chunks = splitter.split_documents(pages + web_pages)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_NAME, encode_kwargs={"normalize_embeddings": True}
    )
    faiss = FAISS.from_documents(chunks, embeddings).as_retriever(search_kwargs={"k": TOP_K})
    bm25 = BM25Retriever.from_documents(
        chunks, k=TOP_K, preprocess_func=lambda t: re.findall(r"\w+", t.lower())
    )
    retriever = EnsembleRetriever(retrievers=[bm25, faiss], weights=[0.5, 0.5])
    return chunks, retriever


def ask_llm(prompt):
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    return client.models.generate_content(model=MODEL_NAME, contents=prompt).text


def search_manual(question):
    chunks, retriever = load_resources()
    keywords = ask_llm(
        "Convert this car question into English keywords that may appear in a "
        f"Toyota Corolla owner's manual. Return keywords only.\n\n{question}"
    )
    docs = retriever.invoke(f"{question} {keywords}")[:TOP_K]

    # الخطوات ساعات بتكمل في الصفحة اللي بعدها
    next_pages = {d.metadata["page"] + 1 for d in docs if "page" in d.metadata}
    seen = {d.page_content for d in docs}
    docs += [c for c in chunks
             if c.metadata.get("page") in next_pages and c.page_content not in seen]

    return "\n-------------------------\n".join(
        f"صفحة {d.metadata.get('page_label', 'غير محددة')}:\n{d.page_content}"
        for d in docs
    )


def explain_code(code):
    codes = pd.read_csv(CSV_PATH)
    rows = codes[codes["code"].str.upper() == code]
    if rows.empty:
        return f"الكود {code} مش موجود في قاعدة البيانات."
    return ask_llm(
        "اشرح معنى كود العطل ده بالمصري من البيانات دي بس. دي قاعدة OBD-II عامة، "
        f"ومتفترضش إن السبب مؤكد.\n{rows.to_dict('records')}"
    )


def chat(question):
    match = re.search(r"\b[PCBU][0-9A-F]{4}\b", question.upper())
    if match:
        return explain_code(match.group(0))

    context = search_manual(question)
    reply = ask_llm(f"""أنت مساعد صيانة Toyota Corolla. أجب بالمصري من المصدر فقط.
ترجم "Toyota dealer" دايمًا "توكيل تويوتا".
لو المصدر فيه طريقة فحص قبل الإضافة أو التغيير، اكتب الفحص الأول.

السؤال: {question}
المصدر: {context}

{parser.get_format_instructions()}""")
    result = parser.parse(reply)

    if not result.enough_info:
        return "المعلومات في الدليل مش كفاية، الأفضل تروح لميكانيكي."
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(result.steps, 1))
    warnings = "\n".join(f"- {w}" for w in result.warnings)
    answer = f"### 🔧 الخطوات\n{steps}"
    if re.search("سخن|حرار", question):
        warnings = "- ⛔ متفتحش غطاء الرادياتير أو قربة التبريد والموتور سخن (صفحة 443)\n" + warnings
    if warnings:
        answer += f"\n\n### ⚠️ تحذيرات\n{warnings}"
    return answer


STYLE = """
<style>
.stApp {background: linear-gradient(180deg, #0b1026 0%, #1b2450 65%, #2b2b2b 65%, #151515 100%);}
[data-testid="stHeader"], [data-testid="stBottom"], [data-testid="stBottom"] > div {background: transparent;}
h1, h3, .stApp p, .stApp li {color: #f5f5f5;}
[data-testid="stChatInput"] textarea {direction: rtl;}
[data-testid="stChatInput"] p, [data-testid="stChatInput"] textarea {color: inherit;}
[data-testid="stChatMessage"] {direction: rtl; background: rgba(10,14,30,.88);
  border: 1px solid #e10a17; border-radius: 16px; animation: up .5s ease;}
h1 {text-align: center; animation: up .8s ease;}
.road {position: fixed; left: 0; right: 0; bottom: 110px; height: 60px; pointer-events: none;
  border-bottom: 4px dashed #ffd43b; overflow: hidden; opacity: .8;}
.car {position: absolute; bottom: 4px; font-size: 40px; animation: drive 9s linear infinite;}
.car.two {animation-duration: 14s; animation-delay: -6s; font-size: 32px;}
.car.three {animation-duration: 11s; animation-delay: -3s;}
@keyframes drive {from {left: 105%;} to {left: -10%;}}
@keyframes up {from {opacity: 0; transform: translateY(20px);} to {opacity: 1; transform: none;}}
</style>
<div class="road"><span class="car">🚗</span><span class="car two">🚙</span><span class="car three">🏎️</span></div>
"""

st.set_page_config(page_title="ToyotaFix AI", page_icon="🚗")
st.markdown(STYLE, unsafe_allow_html=True)
st.title("🚗 ToyotaFix AI")

history = st.session_state.setdefault("history", [])
for role, text in history:
    st.chat_message(role).markdown(text)

question = st.chat_input("اسأل عن عربيتك")
if question:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("🔧 بدور في الدليل..."):
                answer = chat(question)
            st.markdown(answer)
            history.extend([("user", question), ("assistant", answer)])
        except Exception as error:
            st.error(f"حصلت مشكلة: {error}")
