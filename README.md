# Bridging the Knowledge-Action Gap by Evaluating LLMs in Dynamic Dental Clinical Scenarios

<div align="center">
  <img src="assets/framework.jpg" width="100%" alt="SCMPE Framework" />
</div>

| Model | Standardized Exams (Accuracy) | Guideline-based Open QA (Score) | Multi-turn Clinical Dialogue (Score) |
| :--- | :---: | :---: | :---: |
| **MedGPT** | **0.9436** | **0.7508** | **0.5030** |
| GPT-5.2 | 0.7472 | 0.6974 | 0.4939 |
| Gemini-3-Pro | 0.9005 | 0.6642 | 0.3873 |
| Claude-Sonnet-4.5 | 0.7344 | 0.5385 | 0.3506 |
| Baichuan-M2 | 0.6871 | 0.6152 | 0.3056 |
| DeepSeek-V3.2-Exp | 0.7613 | 0.6178 | 0.2218 |

<p align="center">
  <a href="https://arxiv.org/pdf/2601.12974">
    <img src="https://img.shields.io/badge/Paper-ArXiv-c71d23.svg" alt="Paper">
  </a>
</p>

[English](./README.md) | [中文](./README_zh.md)

## Introduction

The transition of Large Language Models (LLMs) from passive knowledge retrievers to autonomous clinical agents demands a shift in evaluation—from static accuracy to dynamic behavioral reliability. To explore this boundary in dentistry, a domain where high-quality AI advice uniquely empowers patient-participatory decision-making, we present the **Standardized Clinical Management & Performance Evaluation (SCMPE)** benchmark, which comprehensively assesses performance from knowledge-oriented evaluations (static objective tasks) to workflow-based simulations (multi-turn simulated patient interactions).

Our analysis reveals that while models demonstrate high proficiency in static objective tasks, their performance precipitates in dynamic clinical dialogues, identifying that the primary bottleneck lies not in knowledge retention, but in the critical challenges of active information gathering and dynamic state tracking. Mapping "Guideline Adherence" versus "Decision Quality" reveals a prevalent "High Efficacy, Low Safety" risk in general models. Furthermore, we quantify the impact of Retrieval-Augmented Generation (RAG). While RAG mitigates hallucinations in static tasks, its efficacy in dynamic workflows is limited and heterogeneous, sometimes causing degradation. This underscores that external knowledge alone cannot bridge the reasoning gap without domain-adaptive pre-training. This study empirically charts the capability boundaries of dental LLMs, providing a roadmap for bridging the gap between standardized knowledge and safe, autonomous clinical practice.

## Repository Structure

- `mcqs_agent.py`: Agent for handling standardized multiple-choice questions (MCQs).
- `qa_agent.py`: Agent for guideline-based Open QA tasks.
- `patient_doctor_conversation_agent.py`: Agent for multi-turn clinical dialogue simulations.
- `patient_doctor_agent.py`: Agent for treatment planning.
- `eval_aggregator.py`: Tool for aggregating and analyzing evaluation results.
- `paper_plots_executed.ipynb`: Notebook for plotting figures used in the paper.
- `config_gpt41/`: Configuration files for different evaluation tasks.
- `template/`: Prompt templates for various tasks (en/zh).
- `test_data/`: Dataset files for evaluation.
- `raw_data/`: Source documents organized by task (`open_qa_origin`, `multi_turn_dialogue_origin`, `mcqs_origin`).
- `eval_result/`: Directory to store evaluation results.

## Usage

Below are the commands to run evaluations for different tasks. Ensure you have the necessary dependencies installed and the configuration files are properly set up.

### 1. Standardized Exams (MCQs)

Evaluate the model on multiple-choice questions.

```bash
# Basic evaluation
python mcqs_agent.py --config ./config_gpt41/mcqs.yaml --model <model_name>

# Reliability profiling (Worst@k)
python mcqs_agent.py --config ./config_gpt41/mcqs.yaml --model <model_name> --wak
```

### 2. Guideline-based Open QA

Evaluate the model on open-ended questions based on clinical guidelines.

```bash
# Basic evaluation
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name>

# With RAG (Retrieval-Augmented Generation)
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name> --rag

# Reliability profiling
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name> --wak
```

### 3. Multi-turn Clinical Dialogue

Simulate multi-turn patient-doctor interactions.

```bash
# Basic evaluation
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name>

# With RAG
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name> --rag

# Reliability profiling
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name> --wak
```

### 4. Treatment Planning (Control Experiment)

Evaluate the model's ability to generate treatment plans directly from case vignettes (Direct Input Mode).

```bash
python patient_doctor_agent.py --config ./config_gpt41/treatment.yaml --eval --fix --model <model_name>
```

### 5. Result Aggregation

Aggregate the evaluation results for analysis.

```bash
# For Conversation results
python3 eval_aggregator.py --input ./eval_result/conversation_gpt41/conv_test_<model_name>.json

# For QA results
python eval_aggregator.py --input ./eval_result/qa_gpt41/qa_test_<model_name>.json
```

## 🔑 API Access and Permissions

To access SCMPE evaluation capabilities, you need to obtain API keys and verification prompts permissions. Please follow these steps:

### Request Process

1. **Email Application**: Send your request to `it@medlinker.com`
2. **Include Information**:
   - Your organization/institution name
   - Intended use case for SCMPE
   - Contact information
3. **Response Time**: We will respond within 3-5 business days
4. **Approval**: Once approved, you will receive API keys and access to verification prompts

## Citation

If you find this work useful, please cite our paper:

```bibtex
@article{ma2026bridging,
  title={Bridging the Knowledge-Action Gap by Evaluating LLMs in Dynamic Dental Clinical Scenarios},
  author={Hongyang Ma and Tiantian Gu and Huaiyuan Sun and Huilin Zhu and Yongxin Wang and Jie Li and Wubin Sun and Zeliang Lian and Yinghong Zhou and Yi Gao and Shirui Wang and Zhihui Tang},
  journal={arXiv preprint arXiv:2601.12974},
  year={2026}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
