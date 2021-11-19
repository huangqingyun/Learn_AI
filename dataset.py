from torch.utils.data import DataLoader,Dataset
import os
import torch
import numpy as np
import librosa

max_wavlen = 64000
class VoiceCmdData(Dataset): #继承Dataset
    def __init__(self, root_dir, metafile, n_mfcc, transform=None): #__init__是初始化该类的一些基础参数
        self.n_mfcc = n_mfcc
        self.root_dir = root_dir   #文件目录
        self.transform = transform #变换
        self.voices = self.build_list(root_dir, metafile)
    
    def build_list(self,root_dir,metafile):
        out = list()

        with open(os.path.join(root_dir, metafile), encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                wav_path = os.path.join(root_dir, '', parts[0])
                label = int(parts[1])
                out.append({'wavfile':wav_path,'label':label})

        return out
    def padding_zero(self,y):
        if y.size>max_wavlen:
            y = y[:max_wavlen]
        elif y.size<max_wavlen:
            y = np.pad(y,(0,max_wavlen - y.size),'constant',constant_values=(0,0))
        return y
               
    def __len__(self):#返回整个数据集的大小
        return len(self.voices)
    
    def __getitem__(self,index):#根据索引index返回dataset[index]
        voice_index = self.voices[index]#根据索引index获取该语音
        y, sr = librosa.load(voice_index['wavfile'],sr=None)
        y = self.padding_zero(y)
        mfccs = librosa.feature.mfcc(y=y, sr=sr,n_mfcc=self.n_mfcc)        
        #mfccs = mfccs / np.max(mfccs)
        mfccs = torch.torch.from_numpy(mfccs)
        mfccs = mfccs.t()
        
        if self.transform:
            mfccs = self.transform(mfccs)#对样本进行变换
            
        sample = (mfccs,voice_index['label'])
        

        return sample #返回该样本

if __name__=='__main__':
    data = VoiceCmdData('data','train.csv',28,transform=None)#初始化类，设置数据集所在路径以及变换   
    print(data.__len__())
    print(len(data))
    dataloader = DataLoader(data,batch_size=128,shuffle=True)#使用DataLoader加载数据
    
    for i_batch,(images, labels) in enumerate(dataloader):
        print(i_batch)#打印batch编号
        print(images.size())#打印样本
        print(labels)#打印编号

