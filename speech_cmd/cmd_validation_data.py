import os
from typing import Tuple
import torchaudio
from torch.utils.data import Dataset
import torch.nn as nn
from torch import Tensor

MAX_WAVLEN = 80000

def cmd_padding_zero(y):
        if y.size()[1] > MAX_WAVLEN:
            y = y[:,:MAX_WAVLEN]
        elif y.size()[1] < MAX_WAVLEN:
            temp = MAX_WAVLEN - y.size()[1]
            y = nn.ZeroPad2d((0,temp,0,0))(y)
        return y
class CMDValidationData(Dataset):
    def __init__(self,
                root_dir
                ) -> None:
        self._path = os.path.abspath(root_dir)
        self._walker = os.listdir(self._path)
        
    def __getitem__(self, n: int) -> Tuple[Tensor, int,Tensor,str, str, str]:
        """Load the n-th sample from the dataset.

        Args:
            n (int): The index of the sample to be loaded

        Returns:
            (Tensor, int, str, str, int):
            ``(waveform, sample_rate, label, speaker_id, utterance_number)``
        """
        fileid = self._walker[n]
        path = os.path.join(self._path,fileid)
        waveform, sample_rate = torchaudio.load(path)
        waveform = cmd_padding_zero(waveform)
        mfcc = torchaudio.transforms.MFCC()(waveform)
        # print(f"mfcc:{mfcc.size()}")
        return waveform, sample_rate, mfcc, fileid
    def __len__(self) -> int:
        return len(self._walker)

# if __name__=='__main__':
#      _convert_format_file_("./speech_data/对照.xlsx")
