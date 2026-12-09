# Deep Learning + NLP - Task 2: BERT vs GPT
# BERT is an encoder model; GPT-2 is a decoder model.

from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    AutoModelForCausalLM,
    pipeline,
)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def run_bert_fill_mask():
    print("\n===== 1. BERT - FILL MASK PIPELINE =====")

    model_name = "bert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForMaskedLM.from_pretrained(model_name)

    fill_mask = pipeline("fill-mask", model=model, tokenizer=tokenizer)

    sentences = [
        "The capital of France is [MASK].",
        "A doctor works in a [MASK].",
        "Python is a popular programming [MASK].",
    ]

    for number, sentence in enumerate(sentences, start=1):
        predictions = fill_mask(sentence, top_k=3)
        print(f"\nSentence {number}: {sentence}")
        print("Top predictions:")
        for prediction in predictions:
            print(
                f"  {prediction['token_str'].strip()} "
                f"(score: {prediction['score']:.4f})"
            )

    return model


def run_gpt_generation():
    print("\n===== 2. GPT-2 - TEXT GENERATION PIPELINE =====")

    model_name = "gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    generator = pipeline("text-generation", model=model, tokenizer=tokenizer)

    prompts = [
        "Artificial intelligence is changing the world because",
        "A good customer support team should always",
        "Deep learning allows computers to",
    ]

    for number, prompt in enumerate(prompts, start=1):
        result = generator(
            prompt,
            max_new_tokens=30,
            temperature=0.7,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        print(f"\nPrompt {number}: {prompt}")
        print("Generated text:")
        print(result[0]["generated_text"])

    return model


def show_comparison(bert_parameters, gpt_parameters):
    print("\n===== 3. BERT VS GPT - COMPARISON TABLE =====")
    print(f"{'Feature':<20} {'BERT':<27} {'GPT':<27}")
    print("-" * 75)
    print(f"{'Architecture':<20} {'Encoder-only':<27} {'Decoder-only':<27}")
    print(f"{'Reads/Writes':<20} {'Reads both directions':<27} {'Generates left to right':<27}")
    print(f"{'Best for':<20} {'Understanding text':<27} {'Generating text':<27}")
    print(f"{'Example tasks':<20} {'Classification, NER':<27} {'Drafting, completion':<27}")

    print("\n===== 4. MODEL PARAMETER COUNTS =====")
    print(f"BERT-base-uncased parameters: {bert_parameters:,} ({bert_parameters / 1_000_000:.2f}M)")
    print(f"GPT-2 parameters:             {gpt_parameters:,} ({gpt_parameters / 1_000_000:.2f}M)")


def explain_model_selection():
    print("\n===== 5. WHY CHOOSE BERT OR GPT? =====")
    lines = [
        "1. I would choose BERT for ticket classification because it understands context from both directions.",
        "2. BERT is effective at identifying intent, categories, and important information in tickets.",
        "3. I would choose GPT for drafting replies because it generates natural, coherent text.",
        "4. GPT can use ticket context to create helpful and readable customer responses.",
    ]
    for line in lines:
        print(line)


def main():
    bert_model = run_bert_fill_mask()
    gpt_model = run_gpt_generation()

    bert_parameters = count_parameters(bert_model)
    gpt_parameters = count_parameters(gpt_model)

    show_comparison(bert_parameters, gpt_parameters)
    explain_model_selection()

    print("\n===== TASK 2 COMPLETED SUCCESSFULLY =====")


if __name__ == "__main__":
    main()
