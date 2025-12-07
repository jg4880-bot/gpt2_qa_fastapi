from fastapi import FastAPI
from pydantic import BaseModel

from .gpt2_qa_model import GPT2QAModel


app = FastAPI()

qa_model = GPT2QAModel(model_dir="models/gpt2-squad-qa")


class QARequest(BaseModel):
    question: str
    context: str


class QAResponse(BaseModel):
    answer: str


@app.get("/")
def read_root():
    return {"message": "Fine-tuned GPT2 QA API is running."}


@app.post("/answer", response_model=QAResponse)
def answer_question(request: QARequest):
    raw_answer = qa_model.answer(request.question, request.context)

    formatted = (
        "That is a great question. "
        + raw_answer.strip()
        + " Let me know if you have any other questions."
    )

    return QAResponse(answer=formatted)
