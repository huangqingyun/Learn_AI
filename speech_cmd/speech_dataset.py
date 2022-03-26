import os
from typing import Tuple,Optional
import torchaudio
from torch.utils.data import Dataset
import torch.nn as nn
from torch import Tensor
import pandas as pd


HASH_DIVIDER = "_splitsmble_"
MAX_WAVLEN = 80000

def cmd_padding_zero(y):
        if y.size()[1] > MAX_WAVLEN:
            y = y[:,:MAX_WAVLEN]
        elif y.size()[1] < MAX_WAVLEN:
            temp = MAX_WAVLEN - y.size()[1]
            y = nn.ZeroPad2d((0,temp,0,0))(y)
        return y

def load_speechcommands_item(mate_data: Tuple[str,str,str,str]) -> Tuple[Tensor, int, Tensor,str, str, str]:
        waveform, sample_rate = torchaudio.load(mate_data[0])
        # print(f"{mate_data[3]}:{waveform.size()}")
        waveform = cmd_padding_zero(waveform)
        mfcc = torchaudio.transforms.MFCC()(waveform)
        return waveform, sample_rate, mfcc, mate_data[2], mate_data[1], mate_data[3]

class CMDData(Dataset):
    def __init__(self,
                root_dir,
                subset: Optional[str] = None,
                lable_col_index = 3,
                ) -> None:
        assert subset is None or subset in ["training", "validation", "testing"], (
            "When `subset` not None, it must take a value from "
            + "{'training', 'validation', 'testing'}."
        )
        
        self._lable_col_index = lable_col_index
        self._path = os.path.abspath(root_dir)
        if subset == "validation":
            self._walker = self._load_list(self._path, "validation.xlsx")
        elif subset == "testing":
            self._walker = self._load_list(self._path, "testing.xlsx")
        elif subset == "training":
            self._walker  = self._load_list(self._path, "training.xlsx")

    def _load_list(self,root, *filenames):
        output = []
        for filename in filenames:
            filepath = os.path.join(root,filename)
            datas = pd.read_excel(filepath).values
            for row in datas:
                # if row is None:
                #     print(row)
                speaker_id  = str(row[1]).split('_')[0].strip()
                if str.isspace(speaker_id) or len(speaker_id) == 0:
                # if speaker_id == '/':
                    print(speaker_id)
                    continue

                prefix = os.path.join(root,speaker_id)
                audio_path = os.path.join(prefix,row[1])

                if os.path.exists(audio_path) and os.path.isfile(audio_path):
                    label = row[self._lable_col_index]
                    output.append((audio_path,speaker_id,label,row[1]))
        return output

    
    def __getitem__(self, n: int) -> Tuple[Tensor, int,Tensor,str, str, str]:
        """Load the n-th sample from the dataset.

        Args:
            n (int): The index of the sample to be loaded

        Returns:
            (Tensor, int, str, str, int):
            ``(waveform, sample_rate, label, speaker_id, utterance_number)``
        """
        fileid = self._walker[n]
        return load_speechcommands_item(fileid)

    def __len__(self) -> int:
        return len(self._walker)

# if __name__=='__main__':
#      _convert_format_file_("./speech_data/对照.xlsx")
