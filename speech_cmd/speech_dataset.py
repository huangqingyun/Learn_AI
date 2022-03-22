import os
from pathlib import Path
from typing import Tuple,Optional
import torchaudio
from torch.utils.data import Dataset
from torch import Tensor
import pandas as pd


HASH_DIVIDER = "_splitsmble_"
def _load_list(root, *filenames):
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
                label = row[2]
                output.append((audio_path,speaker_id,label))
    return output

def load_speechcommands_item(mate_data: Tuple[str,str,str]) -> Tuple[Tensor, int, str, str]:
    # if str.isspace(mate_data[0]) or len(mate_data[0]) == 0:
    
    waveform, sample_rate = torchaudio.load(mate_data[0])
    return waveform, sample_rate, mate_data[2], mate_data[1]
    

class CMDData(Dataset):
    def __init__(self,
                root_dir, 
                subset: Optional[str] = None,
                ) -> None:
        assert subset is None or subset in ["training", "validation", "testing"], (
            "When `subset` not None, it must take a value from "
            + "{'training', 'validation', 'testing'}."
        )
        
        self._path = os.path.abspath(root_dir)
        if subset == "validation":
            self._walker = _load_list(self._path, "validation.xlsx")
        elif subset == "testing":
            self._walker = _load_list(self._path, "testing.xlsx")
        elif subset == "training":
            self._walker  = _load_list(self._path, "training.xlsx")


    def __getitem__(self, n: int) -> Tuple[Tensor, int, str, str]:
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
