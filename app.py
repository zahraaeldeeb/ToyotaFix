import base64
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


def data_uri(content, kind):
    return f"data:{kind};base64,{base64.b64encode(content).decode()}"


def svg(body, box):
    text = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}">{body}</svg>'
    return data_uri(text.encode(), "image/svg+xml")


CAR = svg(
    '<path d="M300 78L430 40V104Z" fill="#fff3b0" opacity=".25"/>'
    '<path d="M20 88L24 66Q30 56 66 52L106 24Q118 18 148 18H190Q212 20 240 48L292 56Q312 62 308 88Z" '
    'fill="#e50914" stroke="#ff6b6b" stroke-width="2"/>'
    '<path d="M86 50L116 28H150V50ZM160 28H190Q204 30 222 50H160Z" fill="#8fe9ff"/>'
    '<g fill="#111" stroke="#00e5ff" stroke-width="5"><circle cx="80" cy="90" r="19"/><circle cx="250" cy="90" r="19"/></g>'
    '<rect x="296" y="66" width="12" height="9" rx="3" fill="#fff3b0"/>', "0 0 430 115")

CITY = svg(
    '<path fill="#161b3d" d="M0 200V110H60V60H110V130H160V30H215V100H270V75H330V140H380V45H440V115H500V85H560V20H610V125H670V65H730V105H800V200Z"/>'
    '<path stroke="#ffd166" stroke-width="5" stroke-dasharray="6 18" d="M70 80H105M170 55H210M170 80H210M390 70H435M570 45H605M570 70H605M680 90H725"/>',
    "0 0 800 200")

photo = Path(__file__).parent / "bg.jpg"
if photo.exists():
    BACKGROUND = (f"linear-gradient(rgba(5,6,20,.75), rgba(5,6,20,.9)), "
                  f"url({data_uri(photo.read_bytes(), 'image/jpeg')}) center/cover fixed")
else:
    BACKGROUND = "linear-gradient(180deg, #05061a 0%, #1a1147 55%, #3b1258 100%)"

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700;900&display=swap');
.stApp {background: __BG__;}
.stApp h1, .stApp h3, .stApp p, .stApp li, .stApp textarea {font-family: 'Cairo', sans-serif; color: #fff;}
[data-testid="stHeader"], [data-testid="stBottom"], [data-testid="stBottom"] > div {background: transparent;}
.city, .road, .car {position: fixed; left: 0; pointer-events: none;}
.city {right: 0; bottom: 140px; height: 200px; background: url(__CITY__) repeat-x; animation: city 30s linear infinite; opacity: .8;}
.road {right: 0; bottom: 0; height: 140px; background: #0a0a12; border-top: 3px solid #00e5ff; box-shadow: 0 0 25px #00e5ff;}
.road::after {content: ""; position: absolute; left: 0; right: 0; top: 18px; height: 6px;
  background: repeating-linear-gradient(90deg, #ffd166 0 60px, transparent 60px 120px); animation: road .5s linear infinite;}
.car {width: 300px; height: 82px; bottom: 112px; left: calc(50% - 150px); background: url(__CAR__) no-repeat center/contain;
  animation: bounce .45s ease-in-out infinite alternate, cruise 7s ease-in-out infinite alternate;}
.block-container {max-width: 760px; padding-bottom: 260px; position: relative; z-index: 1;}
.hero {text-align: center; direction: rtl;}
.hero h1 {font-size: 3.4rem; font-weight: 900; direction: ltr; text-shadow: 0 0 10px #ff2d75, 0 0 35px #ff2d75;}
.typing {display: inline-block; overflow: hidden; white-space: nowrap; max-width: 0; color: #00e5ff; font-size: 1.3rem;
  animation: type 4s steps(30) infinite alternate;}
[data-testid="stChatInput"] {border-radius: 40px; padding: 3px; animation: glow 3s linear infinite;
  background: linear-gradient(90deg, #ff2d75, #00e5ff, #ffd166, #ff2d75); background-size: 300%;}
[data-testid="stChatInput"] > div {background: #0d0f24; border-radius: 38px; border: 0;}
[data-testid="stChatInput"] textarea {direction: rtl; font-size: 1.1rem;}
[data-testid="stChatMessage"] {direction: rtl; background: rgba(13,15,36,.85); backdrop-filter: blur(10px);
  border: 1px solid #00e5ff66; border-radius: 20px; box-shadow: 0 0 18px #00e5ff33; animation: up .5s ease;}
.stButton button {width: 100%; direction: rtl; border-radius: 30px; border: 1px solid #ff2d75; background: rgba(13,15,36,.8);}
.stButton button:hover {box-shadow: 0 0 20px #ff2d75; transform: scale(1.05);}
@keyframes city {to {background-position-x: -800px;}}
@keyframes road {to {transform: translateX(-120px);}}
@keyframes bounce {to {margin-bottom: 4px;}}
@keyframes cruise {from {transform: translateX(-60px);} to {transform: translateX(60px);}}
@keyframes type {0% {max-width: 0;} 60%, 100% {max-width: 100%;}}
@keyframes glow {to {background-position: 300%;}}
@keyframes up {from {opacity: 0; transform: translateY(25px);} to {opacity: 1; transform: none;}}
</style>
<div class="city"></div><div class="road"></div><div class="car"></div>
<div class="hero"><h1>TOYOTA FIX</h1><span class="typing">احكيلي.. عربيتك مالها النهارده؟</span></div>
""".replace("__BG__", BACKGROUND).replace("__CITY__", CITY).replace("__CAR__", CAR)

st.set_page_config(page_title="ToyotaFix AI", page_icon="🚘")
st.markdown(STYLE.replace("\n\n", "\n"), unsafe_allow_html=True)

history = st.session_state.setdefault("history", [])
picked = None
if not history:
    examples = ["عربيتي بتسخن أعمل إيه؟", "لمبة الفرامل نورت", "يعني إيه كود P0300؟"]
    for column, example in zip(st.columns(3), examples):
        if column.button(example):
            picked = example

for role, text in history:
    st.chat_message(role).markdown(text)

question = st.chat_input("🔧 اكتب مشكلة عربيتك هنا...") or picked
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
