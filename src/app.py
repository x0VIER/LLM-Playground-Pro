import streamlit as st
import os
from langchain.llms import OpenAI, Anthropic, Ollama
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="LLM Playground Pro", layout="wide")

st.title("Welcome to LLM Playground Pro")

# Sidebar for model selection
st.sidebar.header("Model Selection")
model_name = st.sidebar.selectbox("Choose a model", ["OpenAI (GPT-3.5)", "Anthropic (Claude)", "Ollama (Llama)"])

# API Key input
if model_name == "OpenAI (GPT-3.5)":
    api_key = st.sidebar.text_input("OpenAI API Key", type="password")
    os.environ["OPENAI_API_KEY"] = api_key
    llm = OpenAI(temperature=0.7)
elif model_name == "Anthropic (Claude)":
    api_key = st.sidebar.text_input("Anthropic API Key", type="password")
    os.environ["ANTHROPIC_API_KEY"] = api_key
    llm = Anthropic(temperature=0.7)
else:
    llm = Ollama(model="llama2")

# Prompt input
prompt_text = st.text_area("Enter your prompt here:", height=200)

if st.button("Generate Response"):
    if prompt_text:
        with st.spinner("Generating response..."):
            prompt = PromptTemplate(template=prompt_text, input_variables=[])
            chain = LLMChain(llm=llm, prompt=prompt)
            response = chain.run({})
            st.subheader("Response:")
            st.write(response)
    else:
        st.warning("Please enter a prompt.")

