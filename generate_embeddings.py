import os
import torch
import sys
import numpy as np
import pickle
from braindecode.models import CBraMod

def dict_to_cbramod_input(eeg_dict):
    patch_list=[patch for (_,patch) in eeg_dict.items()]
    patch_array=np.stack(patch_list,axis=0)
    patch_array=np.transpose(patch_array,(1,0,2))
    x=torch.tensor(patch_array,dtype=torch.float32)
    x=x.unsqueeze(0)
    return x

def main():
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    with open("eeg_patches.pkl","rb") as f:
        eeg_patches=pickle.load(f)

    with open("masked_eeg.pkl","rb") as f:
        masked_patches=pickle.load(f)

    model = CBraMod.from_pretrained(
        "braindecode/cbramod-pretrained", return_encoder_output=True
    ).to(device)
    model.eval()

    output_embeddings={}
    for subject in masked_patches.keys():
        sentence_embeddings={}
        i=0
        total=total=len(masked_patches[subject])
        for sentence in masked_patches[subject].keys():
            data=masked_patches[subject][sentence][0][2]
            x=dict_to_cbramod_input(data).to(device)
            with torch.no_grad():
                output=model(x)
            sentence_embeddings[sentence]=output.squeeze(0).cpu().detach()
            sys.stdout.write(f"\rSentence done: {i+1}/{total}")
            sys.stdout.flush()
            i+=1

        output_embeddings[subject]=sentence_embeddings
        print(f"\n--------------------{subject} done--------------------")

    with open("eeg_embeddings.pkl" , "wb") as f:
        pickle.dump(output_embeddings,f)

if __name__ == "__main__":
    main()