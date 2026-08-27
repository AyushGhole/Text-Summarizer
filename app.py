from fastapi import FastAPI, Request 
from pydantic import BaseModel 
from transformers import T5Tokenizer, Trainer, TrainingArguments, T5ForConditionalGeneration 
import torch 
import re 
from fastapi.templating import Jinja2Templates 
from fastapi.responses import HTMLResponse 
from fastapi.staticfiles import StaticFiles 




#initializes our fastapi app 
app  = FastAPI(title="Text Summarizer", description="Text Summarization using T5", version="1.0") 

#model & tokenizer 
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model") 
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")


#device  
import torch 

if torch.backends.mps.is_available(): 
    device = torch.device("mps") 
elif torch.cuda.is_available(): 
    device = torch.device("cuda") 
else: 
    device = torch.device("cpu") 

model.to(device)  

#templating 
templates = Jinja2Templates(directory=".") 

#Input schema for dialogue => string  
class DialogueInput(BaseModel): 
    dialogue: str 

def clean_data(text): 
    text = re.sub(r"\r\n", " ", text)   #lines  removes 
    text = re.sub(r"\s+", " ", text)  #spaces removes  
    text = re.sub(r"<.*?>", " ", text)  #HTML tag removes  
    text = text.strip().lower() 
    return text  


#Summarize Function 

def summarize_dialogue(dialogue: str) -> str: 
    dialogue = clean_data(dialogue)  #clean 

    #token 
    inputs = tokenizer(
        dialogue, 
        padding="max_length", 
        max_lenght=128,
        truncation=True,
        return_tensors="pt" 
    )

    #generate the summary
    model.to(device)
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4,
        early_stopping=True 
    )
    
    #convert the token ids into text
    summary = tokenizer.decode(targets[0], skip_special_tokens=True)
    return summary 


#API Endpoints 
@app.post("/summarize/") 
async def summarize(dialogue_input: DialogueInput):  
    summary = summarize_dialogue(dialogue_input.dialogue) 
    return {"summary": summary}   

@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )
