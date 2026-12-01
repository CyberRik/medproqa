---
title: MedProQA
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
short_description: Phi-3.5 Mini LoRA for clinical multiple-choice questions
models:
- Rik0411/medproqa-phi35-lora
- microsoft/Phi-3.5-mini-instruct
- bartowski/Phi-3.5-mini-instruct-GGUF
preload_from_hub:
- bartowski/Phi-3.5-mini-instruct-GGUF Phi-3.5-mini-instruct-Q4_K_M.gguf
- Rik0411/medproqa-phi35-lora medproqa-phi35-lora-f16.gguf
---

# MedProQA demo

Gradio demo for [Rik0411/medproqa-phi35-lora](https://huggingface.co/Rik0411/medproqa-phi35-lora), a LoRA
fine-tune of Phi-3.5-mini-instruct for clinical multiple-choice questions, compared with the base model.
Runs on CPU with llama-cpp-python (Q4_K_M base GGUF plus the LoRA as GGUF).

**Research demo, not medical advice.**

Source: [github.com/CyberRik/medproqa/tree/main/space](https://github.com/CyberRik/medproqa/tree/main/space)
