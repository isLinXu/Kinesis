"""Offline, bounded visual-language grounding. No model-generated code or poses."""
from functools import lru_cache
from pathlib import Path
import os

MODEL = Path(os.getenv("KINESIS_QWEN_DIR",Path.home()/"Models/Qwen3-VL-2B-Instruct")).expanduser()
OPTIONS = "ABCDE"


@lru_cache(maxsize=1)
def load():
    if not (MODEL/"config.json").is_file():
        raise ValueError("请设置 KINESIS_QWEN_DIR 指向本地 Qwen3-VL-2B-Instruct 目录")
    try:
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    except ImportError as exc:
        raise ValueError("请安装支持 Qwen3-VL 的 Transformers 和 PyTorch") from exc
    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(MODEL,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL,local_files_only=True,dtype=torch.float32).eval()
    return processor,model


@lru_cache(maxsize=64)
def infer(rgb,width,height,text,left,right):
    processor,model = load()
    import torch
    from PIL import Image
    instruction = f"""Look at the two colored blocks. Choose the requested pick-and-place action.
A: pick the {left} block, place in left bin (A区).
B: pick the {left} block, place in right bin (B区).
C: pick the {right} block, place in left bin (A区).
D: pick the {right} block, place in right bin (B区).
E: ambiguous, invalid or negative instruction. Reply with just one letter.
Request: """+text
    image = Image.frombytes("RGB",(width,height),rgb)
    messages = [dict(role="user",content=[dict(type="image",image=image),dict(type="text",text=instruction)])]
    batch = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                          return_dict=True,return_tensors="pt")
    with torch.inference_mode():
        logits = model(**batch,logits_to_keep=1).logits[0,-1]
        ids = [processor.tokenizer.encode(x,add_special_tokens=False)[0] for x in OPTIONS]
        scores = logits[ids].softmax(-1)
    return tuple(round(float(x),6) for x in scores)


def score(bgr,text,rows):
    if not isinstance(text,str) or not 1<=len(text)<=160:
        raise ValueError("invalid instruction")
    try:
        return list(infer(bgr[:,:,::-1].tobytes(),bgr.shape[1],bgr.shape[0],text,*(r["color"] for r in rows)))
    except OSError as exc:
        raise ValueError("无法读取本地 Qwen3-VL 权重或预处理器") from exc
