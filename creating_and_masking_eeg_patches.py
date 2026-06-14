import numpy as np
import torch
import random
import pickle
import sys
import copy
from transformers import BertModel , BertTokenizer
from dataloader import normalize, dataloader

PATCH_SIZE=200
OVERLAP=60
STRIDE=PATCH_SIZE-OVERLAP

def find_submatrix(large_matrix, target_matrix):
    
    target = np.round(target_matrix, 4).astype(np.float32)[:10, :10]
    large = np.round(large_matrix, 4).astype(np.float32)

    th, tw = target.shape

    anchor = target[0, 0]
    candidates = np.argwhere(np.isclose(large, anchor, atol=1e-4))

    for i, j in candidates:
        if i + th > large.shape[0] or j + tw > large.shape[1]:
            continue
        
        if np.allclose(large[i:i+th, j:j+tw], target, atol=1e-4):
            return j  

    return -1  

def align_text(eeg,word_eeg):
    words={}
    for word in word_eeg.keys():
        b=find_submatrix(eeg,word_eeg[word][0])
        d=find_submatrix(eeg,word_eeg[word][-1])+word_eeg[word][-1].shape[1]-1
        words[word]=(b,d)

    return words

def create_eeg_patches(eeg):
    eeg_patches={}
    L=eeg.shape[1]
    d=0
    p=0
    while(d<L):
        b=p*STRIDE
        d=min(b+PATCH_SIZE,L)
        
        if eeg[:,b:d].shape[1]<PATCH_SIZE:
            d=b+PATCH_SIZE
            eeg_patches[(b,d)]=np.concatenate([eeg[:,b:d],np.zeros(shape=(105,200-eeg[:,b:d].shape[1]))],axis=1)
        else:
            eeg_patches[(b,d)]=eeg[:,b:d]
        p+=1

    return eeg_patches

def tokens_to_words(tokens, scores):
    curr_scores = []
    curr_word = ""
    word_scores = []
    words = []

    for token, sc in zip(tokens, scores):
        if token.startswith("##"):
            curr_scores.append(sc.item())
            curr_word += token[2:]
        else:
            if curr_word != "":
                words.append(normalize(curr_word))
                word_scores.append(sum(curr_scores)/len(curr_scores))
            curr_word = token
            curr_scores = [sc.item()]

    if curr_word != "":
        words.append(normalize(curr_word))
        word_scores.append(sum(curr_scores)/len(curr_scores))

    word_scores = np.array(word_scores)
    word_scores = word_scores / word_scores.sum()

    return dict(zip(words, word_scores))

def word_attention_score(word_set,model,tokenizer):
    with torch.no_grad():
        inputs=tokenizer(word_set,is_split_into_words=True,return_tensors="pt")
        output=model(**inputs,output_hidden_states=True)
        num_layers=len(model.encoder.layer)
        word_attention_vector=torch.zeros(size=(inputs["input_ids"].shape[1]-2,))
        for layer in range(num_layers):
            attention_layer=model.encoder.layer[layer].attention.self
            hidden_states=output.hidden_states[layer]

            q=attention_layer.query(hidden_states)[0][1:-1,:]
            k=attention_layer.key(hidden_states)[0][1:-1,:]

            num_heads=attention_layer.num_attention_heads
            head_dim=attention_layer.attention_head_size
            
            Qh=q.view(num_heads,q.shape[0],-1)
            Kh=k.view(num_heads,k.shape[0],-1)

            score=torch.matmul(Qh,Kh.transpose(1,2))
            ah=torch.softmax(score,dim=-1)
            Ah=torch.mean(ah,dim=1)
            A_raw=torch.mean(Ah,dim=0)
            A_vector=A_raw/A_raw.sum()
            word_attention_vector+=A_vector

        tokens=tokenizer.convert_ids_to_tokens(inputs["input_ids"][0][1:-1])

    return tokens_to_words(tokens,word_attention_vector/num_layers)

def intersection(interval1,interval2):
    if (interval1[1]<interval2[0]) or (interval2[1]<interval1[0]):
        return False
    else:
        return True
    
def patch_attention_score(eeg_patches,word_attention_vector,words):
    patch_attention={}
    for eeg_interval in eeg_patches.keys():
        attention_score=0
        for word in words.keys():
            word_interval=words[word]
            if intersection(eeg_interval,word_interval):
                attention_score+=word_attention_vector[normalize(word)]
        patch_attention[eeg_interval]=attention_score

    return patch_attention

def text_guided_patch_masking(
eeg_patches,
words,
bert_model,
tokenizer,
high_patch_fraction=0.40,
high_mask_ratio=0.75,
low_mask_ratio=0.25,
):
    P=len(eeg_patches)
    K=int(np.ceil(P*high_patch_fraction))
    word_attention_vector=word_attention_score(list(words.keys()),bert_model,tokenizer)
    patch_score=patch_attention_score(eeg_patches,word_attention_vector,words)
    ranked_patches=list(dict(sorted(patch_score.items(),key=lambda item:item[1],reverse=True)).keys())
    top_patches=ranked_patches[:K]
    other_patches=ranked_patches[K:]
    masked_patches=copy.deepcopy(eeg_patches)
    binary_mask={}
    for patches in top_patches:
        m=int(np.ceil(high_mask_ratio*105))
        binary_mask[patches]=([1]*m+[0]*(105-m))
        random.shuffle(binary_mask[patches])
        for i in range(105):
            if binary_mask[patches][i]==1:
                masked_patches[patches][i]*=0

    for patches in other_patches:
        m=int(np.ceil(low_mask_ratio*105))
        binary_mask[patches]=([1]*m+[0]*(105-m))
        random.shuffle(binary_mask[patches])
        for i in range(105):
            if binary_mask[patches][i]==1:
                masked_patches[patches][i]*=0

    return ranked_patches,patch_score,masked_patches,binary_mask

def main():
    rootdir="C:/Users/SOHAM NANDI/NeuroInk/Assignment_2/Data/mat/"
    data=dataloader(rootdir)
    model=BertModel.from_pretrained('bert-large-uncased')
    tokenizer=BertTokenizer.from_pretrained('bert-large-uncased')
    subjects=list(data.keys())
    results={}
    eeg_patch_data={}
    for subject in subjects:
        per_sentence_result={}
        per_sentence_eeg_patch={}
        total=len(data[subject])
        i=0
        for sentence in data[subject].keys():
            eeg=data[subject][sentence][0]
            word_eeg=data[subject][sentence][1]
            eeg_patches=create_eeg_patches(eeg)
            per_sentence_eeg_patch[sentence]=eeg_patches
            words=align_text(eeg,word_eeg)
            per_sentence_result[sentence]=[text_guided_patch_masking(eeg_patches,words=words,bert_model=model,tokenizer=tokenizer)]

            progress = (i + 1) / total * 100
            sys.stdout.write(f"\rSentence done: {i+1}/{total} ({progress:.1f}%)")
            sys.stdout.flush()
            i+=1
        
        results[subject]=per_sentence_result
        eeg_patch_data[subject]=per_sentence_eeg_patch
        print("\n############################################")
        print(f"---------------{subject} done---------------")
        print("############################################")

    with open("eeg_patches.pkl","wb") as f:
        pickle.dump(eeg_patch_data,f)

    print(".....EEG Patches Saved.....")

    with open("masked_eeg.pkl","wb") as f:
        pickle.dump(results,f)

    print(".....Masked EEG Patches Saved.....")

    
if __name__=="__main__":
        main()