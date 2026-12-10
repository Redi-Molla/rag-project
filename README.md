# Personal RAG Assistant

A Python program that answers questions using information from a CSV file. It finds the most relevant text in the file first, then gives only that text to a small AI model, so answers are based on your data instead of guesses.

## How it works

1. Reads and checks your knowledge base CSV. If something is wrong, it prints the problem and stops.
2. Splits the text into small chunks.
3. Lets you ask questions until you type `quit`. For each question, it finds the chunk with the most matching words and sends it to the model.
4. Saves every question and answer to a log CSV.

## Using your own data

Edit `knowledge_base.csv` or make your own. It needs these two columns, in any order:

| Column  | Description                      |
| ------- | -------------------------------- |
| `topic` | A short name for the topic       |
| `text`  | The information about that topic |

Any other columns are ignored.

## How to run

```
pip install transformers torch
python rag_assistant.py
```

The first run downloads the AI model, so it can take a few minutes.

## How to run the tests

```
python -m unittest rag_assistant
```
