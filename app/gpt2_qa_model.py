from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


class GPT2QAModel:
    def __init__(self, model_dir: str = "models/gpt2-squad-qa"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model.eval()

    @torch.no_grad()
    def answer(self, question: str, context: str, max_new_tokens: int = 64) -> str:
        prompt = (
            f"Question: {question}\n"
            f"Context: {context}\n"
            f"Answer:"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt")

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_p=0.9,
            temperature=0.8,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        full_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        if "Answer:" in full_text:
            answer_part = full_text.split("Answer:", 1)[1].strip()
        else:
            answer_part = full_text.strip()

        return answer_part
