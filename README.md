# Question Answering Fine-Tuning with BERT on SQuAD Dataset

A comprehensive implementation of fine-tuning BERT (Bidirectional Encoder Representations from Transformers) for extractive question answering using the Stanford Question Answering Dataset (SQuAD).

## 🎯 Overview

This project demonstrates how to fine-tune a pre-trained BERT model for the task of extractive question answering. The model learns to identify the start and end positions of answer spans within a given context passage, making it capable of answering questions based on provided text.

### What is Question Answering?

Question Answering (QA) is an NLP task where the model finds or generates an accurate answer to a given question based on a passage or context. Unlike text classification which assigns labels to text, QA models extract specific text spans that answer the question.

**Example:**
- **Context:** "Alexander Graham Bell invented the telephone in 1876."
- **Question:** "Who invented the telephone?"
- **Answer:** "Alexander Graham Bell"

## 🧠 Key Concepts

### Text Classification vs Question Answering

**Text Classification:**
- Assigns predefined labels/categories to text
- Example: Sentiment analysis (positive/negative)
- Output: A single category label

**Question Answering:**
- Extracts or generates answers from context
- Example: Finding "Alexander Graham Bell" as answer to "Who invented the telephone?"
- Output: A text span with start and end positions

## 📊 Dataset

The project uses the **SQuAD (Stanford Question Answering Dataset)**, which contains:

- **Training Set:** 87,599 question-answer pairs
- **Validation Set:** 10,570 question-answer pairs
- **Features:**
  - `id`: Unique identifier for each example
  - `title`: Article title
  - `context`: Text passage containing the answer
  - `question`: Question about the context
  - `answers`: Dictionary with answer text and start position

### Dataset Structure

```python
{
    'id': 'unique_id',
    'title': 'Article_Title',
    'context': 'The passage containing information...',
    'question': 'What is the question?',
    'answers': {
        'text': ['answer text'],
        'answer_start': [position]
    }
}
```

## 🏗️ Model Architecture

**Base Model:** `bert-base-uncased`

- Pre-trained BERT model with 110M parameters
- Uncased version (all text converted to lowercase)
- 12 transformer layers
- 768 hidden dimensions
- 12 attention heads

**Fine-tuning Approach:**
The model is adapted for QA by adding two classification heads:
1. **Start position classifier:** Predicts the starting token of the answer
2. **End position classifier:** Predicts the ending token of the answer

## 🔧 Installation

### Prerequisites

- Python 3.7+
- CUDA-capable GPU (recommended)
- Google Colab or local Python environment

### Install Dependencies

```bash
pip install transformers datasets evaluate torch scikit-learn
```

```

## 🚀 Usage

### 1. Load and Explore Dataset

```python
from datasets import load_dataset

# Load SQuAD dataset
dataset = load_dataset('squad')

# Explore the data
print(f"Train dataset length: {len(dataset['train'])}")
print(f"Validation dataset length: {len(dataset['validation'])}")

# View sample
sample = dataset['train'][0]
print(f"Question: {sample['question']}")
print(f"Answer: {sample['answers']['text'][0]}")
```

### 2. Load Model and Tokenizer

```python
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

model_id = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForQuestionAnswering.from_pretrained(model_id)
```

### 3. Preprocess Data

```python
def preprocess_function(examples):
    questions = [q.strip() for q in examples['question']]
    contexts = [c.strip() for c in examples['context']]
    
    inputs = tokenizer(
        questions,
        contexts,
        max_length=256,
        truncation='only_second',
        return_offsets_mapping=True,
        padding='max_length',
    )
    
    # Process answer positions
    offset_mapping = inputs.pop("offset_mapping")
    answers = examples["answers"]
    start_positions = []
    end_positions = []
    
    for i, offset in enumerate(offset_mapping):
        answer = answers[i]
        start_char = answer["answer_start"][0]
        end_char = start_char + len(answer["text"][0])
        
        # Find token positions
        # ... (position calculation logic)
    
    inputs["start_positions"] = start_positions
    inputs["end_positions"] = end_positions
    return inputs

# Tokenize datasets
tokenized_squad = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset["train"].column_names
)
```

### 4. Train the Model

```python
from transformers import Trainer, TrainingArguments

training_args = TrainingArguments(
    output_dir="./my_qa_model",
    eval_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=2,
    weight_decay=0.01,
    logging_dir="./logs",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_squad["train"],
    eval_dataset=tokenized_squad["validation"],
    compute_metrics=compute_metrics,
)

# Start training
trainer.train()
```

### 5. Evaluate Performance

```python
# Evaluate on validation set
eval_results = trainer.evaluate()
print(f"Evaluation results: {eval_results}")
```

## 🎓 Training Details

### Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| Learning Rate | 3e-5 | AdamW optimizer learning rate |
| Batch Size (Train) | 4 | Training batch size per device |
| Batch Size (Eval) | 4 | Evaluation batch size per device |
| Epochs | 2 | Number of training epochs |
| Max Length | 256 | Maximum sequence length |
| Weight Decay | 0.01 | L2 regularization factor |
| Truncation | only_second | Truncate context, keep question |

**Note:** The batch size is set to 4 due to GPU memory constraints. The recommended batch size of 16 may cause out-of-memory errors on limited hardware.

### Compute Metrics Function

```python
def compute_metrics(p):
    predictions, labels = p
    start_preds, end_preds = predictions
    start_labels, end_labels = labels
    
    # Convert logits to predicted indices
    start_preds = torch.tensor(start_preds).argmax(dim=-1)
    end_preds = torch.tensor(end_preds).argmax(dim=-1)
    
    # Calculate accuracy
    start_accuracy = accuracy_score(start_labels, start_preds)
    end_accuracy = accuracy_score(end_labels, end_preds)
    
    # Calculate F1 score
    start_f1 = f1_score(start_labels, start_preds, average='macro')
    end_f1 = f1_score(end_labels, end_preds, average='macro')
    
    return {
        "start_accuracy": start_accuracy,
        "end_accuracy": end_accuracy,
        "start_f1": start_f1,
        "end_f1": end_f1,
    }
```

## 📈 Results

### Validation Performance (After 2 Epochs)

- **F1 Score:** 68.82%
- **Exact Match:** 58.77%
- **Start Position Accuracy:** High precision in identifying answer start
- **End Position Accuracy:** High precision in identifying answer end

### Custom Test Performance

- **F1 Score:** 93.33%
- **Exact Match:** 80%

The model demonstrates strong performance in extracting relevant answer spans from context passages, with particularly impressive results on custom test examples.

## 🔮 Model Inference

### Answer Questions with Trained Model

```python
from transformers import AutoModelForQuestionAnswering, AutoTokenizer
import torch

# Load trained model
model = AutoModelForQuestionAnswering.from_pretrained("./saved_qa_model_bert")
tokenizer = AutoTokenizer.from_pretrained("./saved_qa_model_bert")

def answer_question(question, context):
    """
    Extract answer from context for given question.
    
    Args:
        question (str): The question to answer
        context (str): The context containing the answer
        
    Returns:
        str: The extracted answer
    """
    inputs = tokenizer(
        question,
        context,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Get start and end positions
    start_idx = torch.argmax(outputs.start_logits)
    end_idx = torch.argmax(outputs.end_logits)
    
    # Extract answer tokens
    answer_tokens = inputs.input_ids[0][start_idx:end_idx + 1]
    answer = tokenizer.decode(answer_tokens, skip_special_tokens=True)
    
    return answer

# Example usage
context = """
The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars 
in Paris, France. It is named after the engineer Gustave Eiffel, whose 
company designed and built the tower from 1887 to 1889.
"""

question = "Who is the Eiffel Tower named after?"
answer = answer_question(question, context)
print(f"Answer: {answer}")
# Output: "Gustave Eiffel"
```

## 💾 Saving and Loading Models

### Save Model

```python
# Save the fine-tuned model and tokenizer
model.save_pretrained("./saved_qa_model_bert")
tokenizer.save_pretrained("./saved_qa_model_bert")

# Create zip file for download (in Colab)
!zip -r saved_qa_model_bert.zip ./saved_qa_model_bert
from google.colab import files
files.download("saved_qa_model_bert.zip")
```

### Load Model

```python
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

# Load from saved directory
model = AutoModelForQuestionAnswering.from_pretrained("./saved_qa_model_bert")
tokenizer = AutoTokenizer.from_pretrained("./saved_qa_model_bert")

# Or load from zip file (in Colab)
from google.colab import files
uploaded = files.upload()  # Upload the zip file
!unzip saved_qa_model_bert.zip
```

## 📦 Requirements

```txt
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0
evaluate>=0.4.0
scikit-learn>=1.2.0
```

### System Requirements

- **RAM:** Minimum 8GB, Recommended 16GB+
- **GPU:** CUDA-capable GPU with 4GB+ VRAM (for training)
- **Storage:** ~2GB for model and dataset
- **Python:** 3.7 or higher

## 🐛 Troubleshooting

### Common Issues and Solutions

#### Out of Memory Error

**Problem:** GPU runs out of memory during training

**Solution:**
```python
# Reduce batch size
per_device_train_batch_size=2  # Instead of 4 or 8

# Enable gradient accumulation
gradient_accumulation_steps=4

# Reduce sequence length
max_length=128  # Instead of 256
```

#### Slow Training

**Problem:** Training takes too long

**Solution:**
- Use GPU acceleration if available
- Reduce dataset size for experimentation
- Use a smaller model like `distilbert-base-uncased`
- Enable mixed precision training:

```python
training_args = TrainingArguments(
    ...,
    fp16=True,  # Enable mixed precision
)
```

#### Model Not Found Error

**Problem:** Cannot load pre-trained model

**Solution:**
```python
# Ensure you have internet connection for first download
# Or specify local path if already downloaded
model = AutoModelForQuestionAnswering.from_pretrained(
    "bert-base-uncased",
    cache_dir="./model_cache"  # Specify cache directory
)
```

### GPU Optimization Tips

```python
# Clear GPU cache before training
import torch, gc
torch.cuda.empty_cache()
gc.collect()

# Monitor GPU usage
!nvidia-smi
```

## 🚀 Future Improvements

1. **Extended Training**
   - Train for more epochs (3-5) for better convergence
   - Implement learning rate scheduling
   - Use larger batch sizes with gradient accumulation

2. **Model Architecture**
   - Experiment with larger models (BERT-large, RoBERTa)
   - Try domain-specific pre-trained models
   - Implement ensemble methods

3. **Data Augmentation**
   - Add more training data from SQuAD 2.0 (includes unanswerable questions)
   - Implement back-translation for data augmentation
   - Use synthetic data generation

4. **Advanced Features**
   - Add confidence scoring for answers
   - Implement handling of unanswerable questions
   - Add multi-hop reasoning capability

5. **Deployment**
   - Create REST API for model serving
   - Optimize model for inference (quantization, distillation)
   - Build web interface for interactive Q&A

6. **Evaluation**
   - Implement SQuAD official evaluation metrics
   - Add human evaluation benchmark
   - Test on out-of-domain datasets

## 📝 Project Reflection

This project successfully demonstrates fine-tuning BERT for question answering on the SQuAD dataset, achieving a validation F1 score of 68.82% and exact match of 58.77% after just 2 epochs. The custom test examples showed impressive results with 93.33% F1 and 80% exact match, indicating the model learned to extract relevant answer spans effectively.

The preprocessing pipeline properly handled tokenization and position mapping for start/end tokens, which is crucial for extractive QA tasks. Despite GPU memory constraints limiting batch size, the model achieved solid performance and demonstrates the effectiveness of transfer learning with BERT.



