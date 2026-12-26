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
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@300;400;600;700&display=swap');
.stApp {background: radial-gradient(ellipse at top, #1d1b16 0%, #0d0d0f 55%);}
.stApp h1, .stApp p, .stApp li, .stApp h3, .stApp textarea, .stApp button p {font-family: 'Cairo', sans-serif;}
[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 780px; padding-top: 4rem;}
.hero {text-align: center; direction: rtl; margin-bottom: 2rem; animation: fade .9s ease;}
.hero svg {width: 190px; stroke: #c9a45c; fill: none; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round;}
.hero h1 {font-weight: 300; letter-spacing: 6px; color: #f4efe4; direction: ltr; margin: 0;}
.hero h1 b {font-weight: 700; color: #c9a45c;}
.hero p {color: #9d978a; margin: .3rem 0;}
[data-testid="stChatMessage"] {direction: rtl; background: #16161a; border: 1px solid #2c2a25;
  border-radius: 14px; padding: 1rem 1.2rem; animation: fade .5s ease;}
[data-testid="stChatMessage"] h3 {font-size: 1.05rem; color: #c9a45c;}
.stButton button {width: 100%; direction: rtl; border: 1px solid #3a352a; border-radius: 30px;
  background: transparent; transition: .3s;}
.stButton button:hover {border-color: #c9a45c; transform: translateY(-2px);}
[data-testid="stChatInput"] textarea {direction: rtl;}
@keyframes fade {from {opacity: 0; transform: translateY(12px);} to {opacity: 1; transform: none;}}
</style>
"""

HERO = """
<div class="hero">
<svg viewBox="0 0 200 70"><path d="M12 50 L14 40 Q18 34 40 32 L66 17 Q74 13 92 13 L118 14 Q130 16 148 31 L178 36 Q190 39 188 50 L170 50 M138 50 L66 50 M34 50 L12 50 M70 31 L80 19 L100 19 L100 31 Z M108 19 L122 20 L138 31 L108 31 Z"/><circle cx="50" cy="51" r="12"/><circle cx="154" cy="51" r="12"/></svg>
<h1>TOYOTA<b>FIX</b></h1>
<p>مساعدك الذكي لعربيتك الكورولا</p>
</div>
"""

st.set_page_config(page_title="ToyotaFix AI", page_icon="🚘")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown(HERO, unsafe_allow_html=True)

history = st.session_state.setdefault("history", [])
picked = None
if not history:
    examples = ["عربيتي بتسخن أعمل إيه؟", "لمبة الفرامل نورت", "يعني إيه كود P0300؟"]
    for column, example in zip(st.columns(3), examples):
        if column.button(example):
            picked = example

for role, text in history:
    st.chat_message(role).markdown(text)

question = st.chat_input("اسأل عن عربيتك") or picked
if question:
    st.chat_message("user").markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("بدور في الدليل..."):
                answer = chat(question)
            st.markdown(answer)
            history.extend([("user", question), ("assistant", answer)])
        except Exception as error:
            st.error(f"حصلت مشكلة: {error}")
