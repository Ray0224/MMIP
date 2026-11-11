import argparse
from d_system_one import train
if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Train FP32 safe System-One-style 5-class router')
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--accum',type=int,default=8)
    p.add_argument('--lr',type=float,default=2e-5)
    p.add_argument('--max-len',type=int,default=128)
    a=p.parse_args()
    train(epochs=a.epochs,batch=a.batch,accum=a.accum,lr=a.lr,max_len=a.max_len)
