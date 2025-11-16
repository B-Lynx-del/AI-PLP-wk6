# Emerging AI Trends Assignment

## 📌 Objective
This project explores **emerging AI trends** through theoretical analysis, hands-on implementation, and conceptual design.  
Topics covered:
- Edge AI
- AI–IoT integration
- Human–AI collaboration
- Quantum AI
- Personalized Medicine
- Ethical Challenges

The deliverables include essays, code prototypes, diagrams, and reports, all organized for clarity and reproducibility.

---

## 📂 Repository Structure

---

## 📝 Part 1: Theoretical Analysis
- **Essay Q1:** [Edge AI vs Cloud AI](Part1_TheoreticalAnalysis/Essay_Q1_EdgeAI.md)  
- **Essay Q2:** [Quantum AI vs Classical AI](Part1_TheoreticalAnalysis/Essay_Q2_QuantumAI.md)

---

## ⚙️ Part 2: Practical Implementation

### Task 1: Edge AI Prototype
- **Goal:** Train a lightweight image classifier (plastic, paper, metal), convert to TensorFlow Lite, and test inference.  
- **Deliverables:**
  - [Notebook](Part2_PracticalImplementation/notebooks/EdgeAI_Prototype.ipynb)
  - [Training script](Part2_PracticalImplementation/src/train_model.py)
  - [Evaluation script](Part2_PracticalImplementation/src/evaluate_model.py)
  - [Conversion script](Part2_PracticalImplementation/src/convert_to_tflite.py)
  - [Inference script](Part2_PracticalImplementation/src/run_inference.py)
  - [Accuracy report](Part2_PracticalImplementation/reports/accuracy_report.txt)

### Task 2: AI–IoT Concept
- **Scenario:** Smart agriculture simulation system.  
- **Deliverables:**
  - [Concept document](Part2_PracticalImplementation/IoT_Agriculture_Concept.md)
  - [Data flow diagram](diagrams/smart_agri_data_flow.png)

---

## 🚀 Setup & Usage

### 1. Environment
Create a virtual environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
pip install -r requirements.txt

2.Training
python src/train_model.py

3. Evaluation
python src/evaluate_model.py

4. Conversion to TensorFlow Lite
python src/convert_to_tflite.py

5. Inference Test
python src/run_inference.py


📊 Results
Model: MobileNetV2 (transfer learning + fine-tuning)

Classes: Plastic, Paper, Metal

Metrics: Accuracy, Precision, Recall, F1-score (see reports/accuracy_report.txt)

Deployment: FP16 and INT8 TensorFlow Lite models tested successfully in Colab/Raspberry Pi simulation.

🌱 Ethical & Practical Reflections
Edge AI: Improves latency and privacy by processing locally.

Quantum AI: Offers potential breakthroughs in optimization for finance, logistics, pharma, and energy.

AI–IoT: Enhances sustainability in agriculture through smart sensor integration and predictive modeling.

Ethical Challenges: Must address privacy, bias, transparency, and accountability in deployment.

👩🏽‍💻 Author
Prepared by Praise Becklyn 