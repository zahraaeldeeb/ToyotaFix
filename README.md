# 🚀 [Tips Hindawi](https://www.tipshindawi.com/) Challenge (November- December) 2026

> 🏆 This repository is my official submission for the [ **Tips Hindawi** ](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

## 👤 Participant

| Field            | Value                                |
| ---------------- | ------------------------------------ |
| Full Name        | Alzahraa Mohamed                     |
| Project Name     | ToyotaFix AI |
| GitHub Username  | zahraaeldeeb                         |
| Challenge Batch  | November- December 2026              |
| Training Program | Large Language Models (LLMs) Program |
| Organization     | [**Edrak for Ai**](https://edrak4ai.com/en)                         |

---

# 📖 Project Overview

ToyotaFix AI is a RAG assistant for Toyota Corolla owners. Ask about a problem in Egyptian Arabic and get steps and safety warnings based on the Toyota owner's manual, or look up an OBD-II trouble code.

---

# ✨ Features

* Questions and answers in Egyptian Arabic
* Hybrid search (FAISS + BM25) over the manual
* Structured output with a LangChain output parser
* OBD-II trouble code lookup

---

# 🛠️ Technologies Used

Python, LangChain, FAISS, BM25, Sentence Transformers, Pydantic, Gemini API, Streamlit.

---

# ⚙️ Installation

```bash
git clone https://github.com/USERNAME/toyotafix.git
cd toyotafix
pip install -r requirements.txt
```

Put `obd2-codes.csv` in `data/`, then copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your Gemini API key.

---

# 🚀 Usage

```bash
streamlit run app.py
```

Example questions:

* عربيتي كورولا سخنت، أعمل إيه؟
* ما معنى كود P0300؟

---

# 📸 Demo
🔗 https://toyotafix-zahraa.streamlit.app/ 
# 📈 Results

In notebook tests, the assistant returned overheating steps from the manual (pages 539–540) and explained code P0300.

---

# 🔮 Future Improvements

* Evaluate answers on a set of test questions
* Add follow-up questions for unclear symptoms
* Cover more car models

---

# 📚 About the Challenge

This project was developed as part of the [**Tips Hindawi**](https://www.tipshindawi.com/) **Challenge (June–July) 2026**.

[Tips Hindawi](https://www.tipshindawi.com/) is the internships department of [**Edrak for Ai**](https://edrak4ai.com/en), and the challenge encourages participants to build real-world projects, apply practical skills, and showcase their work through GitHub.

For more information about the challenge, training programs, and upcoming batches, visit the official [Tips Hindawi](https://www.tipshindawi.com/) website.

---

# 📄 License

This project is shared for educational and portfolio purposes.
