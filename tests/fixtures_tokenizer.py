"""仅用于CPU微型解码测试的分词器。"""
import torch
class Tokenizer:
    pad_token_id=0
    eos_token_id=1
    unk_token_id=2
    all_special_ids=[0,1,2]
    words={'up':(10,11),'down':(10,12),'left':(13,),'right':(14,15)}
    def encode(self,text,add_special_tokens=False):return [i for w in text.split() for i in self.words[w]]
    def decode(self,tokens,**kwargs):
        result=[];tokens=list(tokens)
        while tokens:
            for w,ids in self.words.items():
                if tokens[:len(ids)]==list(ids):result.append(w);tokens=tokens[len(ids):];break
            else:return '<bad>'
        return ' '.join(result)
    def __call__(self,text,**kwargs):
        from transformers import BatchEncoding
        return BatchEncoding({'input_ids':torch.tensor([[4,1]]),'attention_mask':torch.ones(1,2,dtype=torch.long)})
