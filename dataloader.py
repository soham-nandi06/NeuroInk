import h5py
import numpy as np
import os
import sys
import re
from unidecode import unidecode

def ascii_to_text(ascii_arr):
    text=u''.join(chr(c) for c in ascii_arr)
    return text

def normalize(word):
    return unidecode(re.sub(r'[^\w]', '', word.lower()))

def dataloader(rootdir):
    data={}
    for file in os.listdir(rootdir):
        file_path=rootdir+file
        subject=file.split("ts")[1].split("_")[0]
        
        with h5py.File(file_path,rdcc_nbytes=0) as f:
            sentence_data=f["sentenceData"]
            content_ref=sentence_data["content"][()]
            raw_data_ref=sentence_data["rawData"][()]
            words_ref=sentence_data["word"][()]
            sentence={}

            total=content_ref.shape[0]
            for i in range(content_ref.shape[0]):
                sentence_text=ascii_to_text(f[content_ref[i][0]][()].reshape(-1,))
                raw_data=f[raw_data_ref[i][0]][()].astype(np.float32).T
                if not (np.isnan(raw_data[0][0])):
                    words=f[words_ref[i][0]]
                    if "rawEEG" not in words.keys():
                        continue
                    word_content_ref=words["content"][()]
                    word_eeg_ref=words["rawEEG"][()]
                    word_eeg={}
                    for j in range(word_content_ref.shape[0]):
                        if len(f[words["rawEEG"][()][j][0]][()].shape)==2:
                            word_content=normalize(ascii_to_text(f[word_content_ref[j][0]][()].reshape(-1,)))
                            if word_content=='':
                                continue
                            word_raw_eeg=[]
                            for k in range(f[words["rawEEG"][()][j][0]][()].shape[0]):
                                word_raw_eeg.append(f[f[word_eeg_ref[j][0]][()][k][0]][()].T)
                            if word_content in word_eeg.keys():
                                word_eeg[word_content].extend(word_raw_eeg)
                            else:
                                word_eeg[word_content]=word_raw_eeg

                    
                    sentence[sentence_text]=[raw_data,word_eeg]  
                del raw_data

                progress = (i + 1) / total * 100
                sys.stdout.write(f"\rSentence loaded: {i+1}/{total} ({progress:.1f}%)")
                sys.stdout.flush()
            
        data[subject]=sentence
        print("\n############################################")
        print(f"---------------{subject} done---------------")
        print("############################################")

    return data