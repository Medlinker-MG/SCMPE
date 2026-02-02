# Bridging the Knowledge-Action Gap by Evaluating LLMs in Dynamic Dental Clinical Scenarios

<div align="center">
  <img src="assets/framework.jpg" width="100%" alt="SCMPE Framework" />
</div>

| 模型 | 标准化考试 (准确率) | 基于指南的问答 (得分) | 多轮临床对话 (得分) |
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

## 简介

大语言模型（LLM）从被动知识检索器向自主临床智能体（Agent）的转变，要求评估方式发生根本性转变——从静态准确率转向动态行为可靠性。为了探索这一边界，我们选择了牙科这一独特领域，因为高质量的 AI 建议能独特地赋能患者参与决策。我们提出了 **标准化临床管理与绩效评估 (Standardized Clinical Management & Performance Evaluation, SCMPE)** 基准，该基准全面评估了模型从知识导向型评估（静态客观任务）到工作流仿真（多轮模拟患者交互）的性能。

我们的分析表明，虽然模型在静态客观任务中表现出很高的熟练度，但在动态临床对话中其性能急剧下降。这表明主要的瓶颈不在于知识储备，而在于主动信息收集和动态状态跟踪的关键挑战。将“指南依从性”与“决策质量”进行映射，揭示了通用模型中普遍存在的“高效力、低安全性”风险。此外，我们量化了检索增强生成（RAG）的影响。虽然 RAG 减轻了静态任务中的幻觉，但其在动态工作流中的有效性有限且异质，有时甚至会导致性能下降。这强调了如果没有领域适应性预训练，仅靠外部知识无法弥合推理差距。本研究实证性地绘制了牙科 LLM 的能力边界，为弥合标准化知识与安全、自主临床实践之间的差距提供了路线图。

## 仓库结构

- `mcqs_agent.py`: 处理标准化多项选择题 (MCQs) 的智能体。
- `qa_agent.py`: 处理基于指南的开放式问答 (Open QA) 任务的智能体。
- `patient_doctor_conversation_agent.py`: 用于多轮临床对话模拟的智能体。
- `patient_doctor_agent.py`: 用于治疗方案规划的智能体。
- `eval_aggregator.py`: 用于聚合和分析评估结果的工具。
- `paper_plots_executed.ipynb`: 用于绘制论文图像的脚本。
- `config_gpt41/`: 不同评估任务的配置文件。
- `template/`: 各种任务的提示模板 (英文/中文)。
- `test_data/`: 用于评估的数据集文件。
- `raw_data/`: 按任务组织的原始文档 (`open_qa_origin`, `multi_turn_dialogue_origin`, `mcqs_origin`)。
- `eval_result/`: 存储评估结果的目录。

## 使用方法

以下是运行不同任务评估的命令。请确保您已安装必要的依赖项并正确设置了配置文件。

### 1. 标准化考试 (MCQs)

评估模型在多项选择题上的表现。

```bash
# 基础评估
python mcqs_agent.py --config ./config_gpt41/mcqs.yaml --model <model_name>

# 可靠性分析 (Worst@k)
python mcqs_agent.py --config ./config_gpt41/mcqs.yaml --model <model_name> --wak
```

### 2. 基于指南的开放式问答 (Open QA)

评估模型基于临床指南回答开放式问题的能力。

```bash
# 基础评估
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name>

# 带 RAG (检索增强生成)
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name> --rag

# 可靠性分析
python qa_agent.py --config ./config_gpt41/qa.yaml --eval --fix --model <model_name> --wak
```

### 3. 多轮临床对话 (Multi-turn Clinical Dialogue)

模拟多轮医患互动。

```bash
# 基础评估
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name>

# 带 RAG
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name> --rag

# 可靠性分析
python patient_doctor_conversation_agent.py --config ./config_gpt41/conversation.yaml --eval --fix --model <model_name> --wak
```

### 4. 治疗方案规划 (对照实验)

评估模型直接根据病例摘要生成治疗方案的能力（直接输入模式）。

```bash
python patient_doctor_agent.py --config ./config_gpt41/treatment.yaml --eval --fix --model <model_name>
```

### 5. 结果聚合

聚合评估结果以进行分析。

```bash
# 聚合对话结果
python3 eval_aggregator.py --input ./eval_result/conversation_gpt41/conv_test_<model_name>.json

# 聚合问答结果
python eval_aggregator.py --input ./eval_result/qa_gpt41/qa_test_<model_name>.json
```

## 🔑 API 访问与权限

要访问 SCMPE 评估功能，您需要获取 API 密钥和验证提示权限。请按照以下步骤操作：

### 申请流程

1. **邮件申请**: 发送您的请求至 `it@medlinker.com`
2. **包含信息**:
   - 您的组织/机构名称
   - SCMPE 的预期用途
   - 联系信息
3. **响应时间**: 我们将在 3-5 个工作日内回复
4. **审批**: 获批后，您将收到 API 密钥和验证提示的访问权限

## 引用

如果您觉得这项工作有用，请引用我们的论文：

```bibtex
@article{ma2026bridging,
  title={Bridging the Knowledge-Action Gap by Evaluating LLMs in Dynamic Dental Clinical Scenarios},
  author={Hongyang Ma and Tiantian Gu and Huaiyuan Sun and Huilin Zhu and Yongxin Wang and Jie Li and Wubin Sun and Zeliang Lian and Yinghong Zhou and Yi Gao and Shirui Wang and Zhihui Tang},
  journal={arXiv preprint arXiv:2601.12974},
  year={2026}
}
```

## 许可证

本项目采用 [MIT License](LICENSE) 许可证。
