"""Open text box queries with seeded foreground segmentation, RGB only."""
import hashlib
import cv2
import numpy as np
import torch
from PIL import Image

MODEL_ID = "IDEA-Research/grounding-dino-tiny"


def segment(image,box):
    h,w = image.shape[:2]
    x,y,r,b = np.rint(box).astype(int)
    x,y,r,b = max(1,x),max(1,y),min(w-1,r),min(h-1,b)
    mask = np.zeros((h,w),np.uint8)
    if min(r-x,b-y)<4:
        return mask
    cv2.setRNGSeed(350)
    cv2.grabCut(image,mask,(x,y,r-x,b-y),None,None,2,cv2.GC_INIT_WITH_RECT)
    return mask & 1


def descriptor(image,mask):
    hist = cv2.calcHist([image],[0,1,2],mask,[4,4,4],[0,256]*3).ravel()
    return hist/max(1.,np.linalg.norm(hist))


class Grounder:
    def __init__(self):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.processor = AutoProcessor.from_pretrained(MODEL_ID,local_files_only=True)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            MODEL_ID,local_files_only=True).eval()
        self.cache = {}

    @torch.no_grad()
    def detect(self,image,phrases):
        prompt = ". ".join(dict.fromkeys(s.strip().lower().strip(".") for s in phrases))+"."
        key = (hashlib.sha256(image.tobytes()).digest(),prompt)
        if key in self.cache:
            return self.cache[key]
        inputs = self.processor(images=Image.fromarray(image),text=prompt,
                                size={"shortest_edge":384,"longest_edge":384},return_tensors="pt")
        output = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            output,inputs.input_ids,threshold=.16,text_threshold=.14,target_sizes=[image.shape[:2]])[0]
        detections = []
        for i in result["scores"].argsort(descending=True).tolist():
            box = result["boxes"][i].numpy()
            if np.prod(box[2:]-box[:2])>image.shape[0]*image.shape[1]*.38:
                continue
            center = (box[:2]+box[2:])/2
            if any(np.linalg.norm(d["uv"]-center)<6 for d in detections):
                continue
            mask = segment(image,box)
            y,x = np.where(mask)
            if len(x)<8:
                continue
            detections.append(dict(label=result["text_labels"][i],score=float(result["scores"][i]),
                                   mask=mask,uv=np.array([x.mean(),y.mean()]),box=box,
                                   appearance=descriptor(image,mask)))
            if len(detections)>=10:
                break
        if len(self.cache)>=32:
            self.cache.clear()
        self.cache[key] = detections
        return detections
