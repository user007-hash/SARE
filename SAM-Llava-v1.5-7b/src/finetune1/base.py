import random
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Subset
class BaseDataset: 
    def __init__(self, dataset1 , dataset2 , dataset3 ,with_retain=False, if_llama=False):
        self.forget_dataset =  dataset1
        self.retain_dataset = dataset2
        self.sent_dataset = dataset3

        self.with_normal = with_retain  
        self.if_llama = if_llama  
        self.question_start_token = "### Question: "  
        self.question_end_token = "\n"  
        self.answer_start_token = "### Answer: " 

    def get_dataset(self):
        pass

    def __preprocess__(self, tokenizer, forget_ratio, dataset_seed):
        pass

    def build_dataset(self, tokenizer, forget_ratio, dataset_seed):
        pass

class UnlearnDataset(Dataset):
    def __init__(self, dataset1 , dataset2 , dataset3, forget_ratio, dataset_seed, self_retain=False):
        self.forget_ratio = forget_ratio  
        self.dataset_seed = dataset_seed  
        self.self_retain = self_retain  

        self.forget_dataset = dataset1
        self.retain_dataset = dataset2
        self.sent_dataset = dataset3

        self.build_unlearn_dataset()

    def __len__(self):
        if self.forget_dataset:
            return len(self.forget_dataset)
        elif self.retain_dataset:
            return len(self.retain_dataset)
        else:
            raise ValueError("No dataset")
    
    def build_unlearn_dataset(self):
        if self.forget_dataset:  
            if self.forget_ratio > 1:  
                length = int(self.forget_ratio)
            elif 0 < self.forget_ratio <= 1:  
                length = int(len(self.forget_dataset) * self.forget_ratio)
                print("length",length)
            else:
                length = len(self.forget_dataset)  
            forget_index_list = list(range(length))  
            self.forget_dataset = Subset(self.forget_dataset, list(range(length)))
    def __getitem__(self, idx):
        if self.forget_dataset:
            forget_data = self.forget_dataset[idx]  

            if self.retain_dataset:
                retain_idx = random.randint(0, len(self.retain_dataset) - 1)  
                retain_data = self.retain_dataset[retain_idx]

                if self.sent_dataset:
                    sent_idx = random.randint(0, len(self.sent_dataset) - 1) 
                    sent_data = self.sent_dataset[sent_idx]
                else:
                    sent_data = None

                return {"forget": forget_data, "retain": retain_data, "sent": sent_data}
            else:
                return {"forget": forget_data, "retain": None, "sent": None}

        else:
            retain_data = self.retain_dataset[idx]
            if self.sent_dataset:
                sent_idx = random.randint(0, len(self.sent_dataset) - 1)
                sent_data = self.sent_dataset[sent_idx]
            else:
                perturb_data = None

            return {"forget": None, "retain": retain_data, "sent": sent_data}

def unlearncollector(batch: list[dict], tokenizer, ignore_value) -> dict:

    res = {}
    for seg in ["forget", "retain", "sent"]:
        if batch[0].get(seg) is None:
            res[seg] = None
            continue

        seg_samples = [sample[seg] for sample in batch]

        input_ids = [torch.as_tensor(s["input_ids"], dtype=torch.long) for s in seg_samples]
        labels = [torch.as_tensor(s["labels"], dtype=torch.long) for s in seg_samples]
        score = [torch.as_tensor(s["score"], dtype=torch.float) for s in seg_samples]
        images = [s["image"] for s in seg_samples] 
        score_t = torch.tensor(score, dtype=torch.float)  
        image_t = torch.stack(images)  

        input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
        labels_padded = pad_sequence(labels, batch_first=True, padding_value=ignore_value)

        attention_mask = input_ids_padded.ne(tokenizer.pad_token_id).long()

        res[seg] = (input_ids_padded, attention_mask, labels_padded, score_t, image_t)
    return res