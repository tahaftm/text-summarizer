from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch
import re
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

## initializing the fast api app
app = FastAPI(title = "Texrt Summarization API", description = "This API provides text summarization using T5 model.", version = "1.0.0")

## model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

## device selection
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

## Templating
templates = Jinja2Templates(directory=".")

# Input schema
class InputText(BaseModel):
    text: str

# clean data
def clean_data(text):
    text = re.sub(r"\r\n", " ", text)  # Replace line breaks with space
    text = re.sub(r"\s+", " ", text)  # Replace multiple spaces with a single space
    text = re.sub(r"<.*?>", "", text)  # Remove HTML tags
    text = text.strip().lower()  # Remove leading and trailing spaces and convert to lowercase
    return text

# Summarization function
def summarize_dialogue(dialogue):
    dialogue = clean_data(dialogue)

    inputs = tokenizer(dialogue, return_tensors="pt", max_length=512, truncation=True, padding="max_length")

    model.to(device)
    model.eval()

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        targets = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=150,
            num_beams=4,
            early_stopping=True,
        )

    summary = tokenizer.decode(targets[0], skip_special_tokens=True)

    return summary

@app.post("/summarize")
async def summarize_text(input_text: InputText):
    summary = summarize_dialogue(input_text.text)
    return {"summary":summary}

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html"
    )