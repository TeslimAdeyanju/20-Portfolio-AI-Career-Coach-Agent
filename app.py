# -------------------------------
# import api keys
# ------------------------------- 
import os
from dotenv import load_dotenv

# load the .env file into environment variables
load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

# -------------------------------
# 📦 Flask & File Handling
# -------------------------------
import os
from flask import Flask, request, render_template, redirect, url_for
from werkzeug.utils import secure_filename

# -------------------------------
# 📄 PDF Reader
# -------------------------------
import PyPDF2

# -------------------------------
# 🧠 LangChain Core & Components
# -------------------------------
from langchain.prompts import PromptTemplate                # For structured prompt design
from langchain.chains import LLMChain                       # For chaining prompt + LLM
from langchain_openai import ChatOpenAI                     # Connect to OpenAI (e.g. GPT-4o)
from langchain_community.embeddings import HuggingFaceEmbeddings  # Embedder (e.g., MiniLM)
from langchain_community.vectorstores import FAISS          # Vector DB for semantic search
from langchain.chains import RetrievalQA                    # Question answering using LLM + retriever
from langchain.text_splitter import CharacterTextSplitter   # Splits large text into overlapping chunks

# -------------------------------
# ✂️ Text Splitter Configuration
# -------------------------------
text_splitter = CharacterTextSplitter(
    separator='\n',
    chunk_size=2000,
    chunk_overlap=200,
    length_function=len,
)

# -------------------------------
# 🔤 Load Sentence Embedding Model
# -------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# ❓ Question Answer Function using FAISS + LLM
# -------------------------------
def perform_qa(query):
    # Load saved FAISS index
    db = FAISS.load_local("vector_index", embeddings, allow_dangerous_deserialization=True)

    # Convert to retriever
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    # Build RetrievalQA chain (LLM + retriever)
    rqa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

    # Get result from the query
    result = rqa.invoke(query)

    # Return just the text answer
    return result['result']


# -------------------------------
# 🌐 Flask App Initialization
# -------------------------------
app = Flask(__name__)

# -------------------------------
# 💾 File Upload Configuration
# -------------------------------
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create upload folder if it doesn't exist
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# -------------------------------
# 📄 Extract Text From Uploaded PDF
# -------------------------------
def extract_text_from_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page_num in range(len(reader.pages)):
            text += reader.pages[page_num].extract_text()
    return text


# -------------------------------
# 🤖 OpenAI Model Initialization
# -------------------------------
llm = ChatOpenAI(
    model="gpt-4o",       # You can change to "gpt-3.5-turbo" or others
    temperature=0,        # 0 = deterministic, reproducible answers
    api_key="KEY",        # TODO: Replace with env variable in production
)


# -------------------------------
# 📄 Resume Summary Prompt Template
# -------------------------------
resume_summary_template = """
Role: You are an AI Career Coach.

Task: Given the candidate's resume, provide a comprehensive summary that includes the following key aspects:

- Career Objective
- Skills and Expertise
- Professional Experience
- Educational Background
- Notable Achievements

Instructions:
Provide a concise summary of the resume, focusing on the candidate's skills, experience, and career trajectory. Ensure the summary is well-structured, clear, and highlights the candidate's strengths in alignment with industry standards.

Requirements:
{resume}
"""


# -------------------------------
# 🔗 Build Prompt → LLM Chain
# -------------------------------
resume_prompt = PromptTemplate(
    input_variables=["resume"],
    template=resume_summary_template,
)

resume_analysis_chain = LLMChain(
    llm=llm,
    prompt=resume_prompt,
)


# -------------------------------
# 🏠 Homepage Route (Resume Upload Page)
# -------------------------------
@app.route('/')
def index():
    return render_template('index.html')


# -------------------------------
# 📤 Upload & Analyze Resume
# -------------------------------
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(url_for('index'))

    file = request.files['file']

    if file.filename == '':
        return redirect(url_for('index'))

    if file:
        # 1. Save uploaded file
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # 2. Extract resume text
        resume_text = extract_text_from_pdf(file_path)

        # 3. Split into chunks and embed
        splitted_text = text_splitter.split_text(resume_text)
        vectorstore = FAISS.from_texts(splitted_text, embeddings)
        vectorstore.save_local("vector_index")

        # 4. Get resume summary
        resume_analysis = resume_analysis_chain.run(resume=resume_text)

        # 5. Show result page
        return render_template('results.html', resume_analysis=resume_analysis)


# -------------------------------
# ❓ Ask a Question About Resume
# -------------------------------
@app.route('/ask', methods=['GET', 'POST'])
def ask_query():
    if request.method == 'POST':
        query = request.form['query']
        result = perform_qa(query)
        return render_template('qa_results.html', query=query, result=result)

    return render_template('ask.html')


# -------------------------------
# 🚀 Run Flask App (Dev Mode)
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)
