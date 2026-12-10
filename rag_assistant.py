import csv
import os
import sys
import unittest

REQUIRED_COLUMNS = ["topic", "text"]
STOP_WORDS = {"a", "an", "the", "is", "are", "was", "were", "what", "which", "who",
              "does", "did", "do", "and", "or", "of", "to", "in", "at", "for", "on",
              "her", "his", "she", "he", "i", "my", "me", "with", "how", "use", "uses"}


def read_knowledge_base(filename):
    with open(filename, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        headers = reader.fieldnames
        rows = []
        for row in reader:
            rows.append(row)
    return headers, rows


def validate_knowledge_base(headers, rows):
    errors = []
    if headers is None:
        errors.append("The file is empty.")
        return errors

    for column in REQUIRED_COLUMNS:
        if column not in headers:
            errors.append("Missing required column: " + column)
    if len(errors) > 0:
        return errors

    if len(rows) == 0:
        errors.append("The file has headers but no rows of information.")
        return errors

    seen_topics = set()
    row_number = 2
    for row in rows:
        topic = row["topic"]
        text = row["text"]
        if topic is None or topic.strip() == "":
            errors.append("Row " + str(row_number) + ": the topic is empty.")
        elif topic.strip().lower() in seen_topics:
            errors.append("Row " + str(row_number) + ": the topic '" + topic.strip() + "' is used more than once.")
        else:
            seen_topics.add(topic.strip().lower())
        if text is None or text.strip() == "":
            errors.append("Row " + str(row_number) + ": the text is empty.")
        row_number = row_number + 1
    return errors


def split_into_chunks(text, words_per_chunk):
    if type(words_per_chunk) != int or words_per_chunk <= 0:
        raise ValueError("words_per_chunk must be a positive whole number")
    words = text.split()
    chunks = []
    for i in range(0, len(words), words_per_chunk):
        chunk_words = words[i:i + words_per_chunk]
        chunks.append(" ".join(chunk_words))
    return chunks


def build_chunks(rows, words_per_chunk):
    chunks = []
    for row in rows:
        topic = row["topic"].strip()
        for piece in split_into_chunks(row["text"], words_per_chunk):
            chunks.append({"topic": topic, "text": piece})
    return chunks


def get_keywords(text):
    keywords = set()
    for word in text.lower().split():
        word = word.strip(".,!?;:()\"'")
        if word != "" and word not in STOP_WORDS:
            keywords.add(word)
    return keywords


def score_chunk(question, chunk_text):
    question_words = get_keywords(question)
    chunk_words = get_keywords(chunk_text)
    score = 0
    for word in question_words:
        if word in chunk_words:
            score = score + 1
    return score


def find_best_chunk(question, chunks):
    if len(chunks) == 0:
        raise ValueError("chunks must not be empty")
    best_chunk = None
    best_score = 0
    for chunk in chunks:
        score = score_chunk(question, chunk["text"])
        if score > best_score:
            best_score = score
            best_chunk = chunk
    return best_chunk, best_score


def ask_positive_int(prompt, default):
    while True:
        value = input(prompt).strip()
        if value == "":
            return default
        try:
            number = int(value)
            if number > 0:
                return number
            print("Please enter a number bigger than 0.")
        except ValueError:
            print("That is not a whole number. Try again.")


def ask_yes_no(prompt):
    while True:
        answer = input(prompt).strip().lower()
        if answer == "y" or answer == "yes":
            return True
        if answer == "n" or answer == "no":
            return False
        print("Please type y or n.")


def load_model():
    from transformers import pipeline
    return pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")


def generate_answer(generator, question, context):
    messages = [
        {"role": "system", "content": "Answer in one short sentence using ONLY the context. "
                                      "Do not add anything that is not in the context. "
                                      "If the answer is not in the context, say you don't know."},
        {"role": "user", "content": "Context: " + context + "\n\nQuestion: " + question},
    ]
    outputs = generator(messages, max_new_tokens=60, do_sample=False)
    return outputs[0]["generated_text"][-1]["content"].strip()


def save_log(filename, log):
    with open(filename, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["question", "topic", "score", "answer"])
        for entry in log:
            writer.writerow([entry["question"], entry["topic"], entry["score"], entry["answer"]])


def main():
    print("=== Rediet's Personal RAG Assistant ===")
    kb_file = input("Enter the knowledge base CSV filename: ").strip()
    log_file = input("Enter the output log CSV filename: ").strip()

    try:
        headers, rows = read_knowledge_base(kb_file)
    except FileNotFoundError:
        print("Error: could not find the file '" + kb_file + "'.")
        sys.exit(1)
    except UnicodeDecodeError:
        print("Error: '" + kb_file + "' is not a readable text file.")
        sys.exit(1)

    errors = validate_knowledge_base(headers, rows)
    if len(errors) > 0:
        print("The knowledge base has problems:")
        for error in errors:
            print("  - " + error)
        sys.exit(1)

    words_per_chunk = ask_positive_int("Words per chunk (press Enter for 40): ", 40)
    show_context = ask_yes_no("Show the retrieved text with each answer? (y/n): ")
    chunks = build_chunks(rows, words_per_chunk)
    print("Loaded " + str(len(rows)) + " topics split into " + str(len(chunks)) + " chunks.")

    print("Loading the language model, this can take a minute...")
    try:
        generator = load_model()
    except ImportError:
        print("Error: transformers is not installed. Run: pip install transformers torch")
        sys.exit(1)
    except OSError:
        print("Error: the model could not be downloaded. Check your internet connection.")
        sys.exit(1)

    log = []
    question = input("\nAsk a question (or type quit): ").strip()
    while question.lower() != "quit":
        if question == "":
            print("Please type a question.")
        else:
            best_chunk, score = find_best_chunk(question, chunks)
            if best_chunk is None:
                topic = "None"
                answer = "Sorry, I could not find anything about that."
            else:
                topic = best_chunk["topic"]
                if show_context:
                    print("[Retrieved from " + topic + "]: " + best_chunk["text"])
                answer = generate_answer(generator, question, best_chunk["text"])
            print("[Answer]: " + answer)
            log.append({"question": question, "topic": topic, "score": score, "answer": answer})
        question = input("\nAsk a question (or type quit): ").strip()

    if len(log) == 0:
        print("No questions were asked, so no log was saved.")
    else:
        try:
            save_log(log_file, log)
            print("Saved " + str(len(log)) + " answers to " + log_file)
        except OSError:
            print("Error: could not write to '" + log_file + "'.")
            sys.exit(1)

        total = 0
        for entry in log:
            total = total + entry["score"]
        average = total / len(log)
        print("Average match score: " + str(round(average, 2)))

    print("Goodbye!")


class TestRagAssistant(unittest.TestCase):
    def tearDown(self):
        if os.path.exists("test_log.csv"):
            os.remove("test_log.csv")

    def test_split_normal(self):
        self.assertEqual(split_into_chunks("one two three four five", 2), ["one two", "three four", "five"])

    def test_split_empty_text(self):
        self.assertEqual(split_into_chunks("", 5), [])

    def test_split_invalid_size(self):
        with self.assertRaises(ValueError):
            split_into_chunks("one two", 0)
        with self.assertRaises(ValueError):
            split_into_chunks("one two", "2")

    def test_keywords_remove_punctuation_and_stop_words(self):
        self.assertEqual(get_keywords("What is React, JAVASCRIPT!"), {"react", "javascript"})

    def test_score_chunk(self):
        self.assertEqual(score_chunk("React and Docker", "I use React and Docker daily"), 2)
        self.assertEqual(score_chunk("Python", "I use React"), 0)

    def test_find_best_chunk(self):
        chunks = [{"topic": "Frontend", "text": "React and JavaScript"},
                  {"topic": "Backend", "text": "Node.js and MySQL databases"}]
        chunk, score = find_best_chunk("Which databases like MySQL?", chunks)
        self.assertEqual(chunk["topic"], "Backend")
        chunk, score = find_best_chunk("favourite food", chunks)
        self.assertIsNone(chunk)

    def test_find_best_chunk_empty_list(self):
        with self.assertRaises(ValueError):
            find_best_chunk("anything", [])

    def test_validate_good_file_with_extra_column(self):
        rows = [{"topic": "A", "text": "hello", "notes": "x"}]
        self.assertEqual(validate_knowledge_base(["notes", "text", "topic"], rows), [])

    def test_validate_missing_column(self):
        self.assertEqual(validate_knowledge_base(["topic"], []), ["Missing required column: text"])

    def test_validate_empty_file_and_no_rows(self):
        self.assertEqual(validate_knowledge_base(None, []), ["The file is empty."])
        self.assertEqual(len(validate_knowledge_base(["topic", "text"], [])), 1)

    def test_validate_blank_text_and_duplicate_topic(self):
        rows = [{"topic": "Work", "text": "a"}, {"topic": "work", "text": "  "}]
        errors = validate_knowledge_base(["topic", "text"], rows)
        self.assertEqual(errors, ["Row 3: the topic 'work' is used more than once.", "Row 3: the text is empty."])

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            read_knowledge_base("does_not_exist.csv")

    def test_save_log(self):
        save_log("test_log.csv", [{"question": "Q?", "topic": "A", "score": 3, "answer": "Yes"}])
        with open("test_log.csv", "r", encoding="utf-8") as file:
            lines = file.read().splitlines()
        self.assertEqual(lines, ["question,topic,score,answer", "Q?,A,3,Yes"])


if __name__ == "__main__":
    main() 