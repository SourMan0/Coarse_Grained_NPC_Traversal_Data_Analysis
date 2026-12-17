#!/usr/bin/env python3
import pandas as pd
import statsmodels.api as sm
import ast
from pathlib import Path
p=Path(__file__).resolve().parent / 'average_speeds.csv'
df=pd.read_csv(p)
df=df.rename(columns={'version':'Version','vector representation':'Vector Representation','average speed through pore':'avg_speed','average hang time fraction':'hang_time'})

def get_v2(s):
    try:
        lst=ast.literal_eval(s)
        return int(lst[2])
    except Exception:
        return 0

df['v2']=df['Vector Representation'].apply(get_v2)
th=df['hang_time'].quantile(0.75)
df['top_hang']=(df['hang_time']>=th).astype(int)

X=sm.add_constant(df[['v2']])
model1=sm.Logit(df['top_hang'], X).fit(disp=0)

X2=sm.add_constant(df[['v2','avg_speed']])
model2=sm.Logit(df['top_hang'], X2).fit(disp=0)

out = []
out.append(f'Top hang threshold: {th}\n')
out.append('UNADJUSTED model (top_hang ~ v2):\n')
out.append(model1.summary().as_text()+"\n")
out.append('ADJUSTED model (top_hang ~ v2 + avg_speed):\n')
out.append(model2.summary().as_text()+"\n")

# conditional probabilities by avg_speed tertile
bins=pd.qcut(df['avg_speed'],3,labels=False)
out.append('\nConditional P(top|v2=1) across avg_speed tertiles:\n')
for b in range(3):
    sub=df[bins==b]
    denom=sub[sub['v2']==1].shape[0]
    if denom>0:
        p=sub[(bins==b)&(df['v2']==1)]['top_hang'].mean()
        out.append(f' tertile {b}: n={denom}, P(top|v2=1)={p:.3f}\n')
    else:
        out.append(f' tertile {b}: n=0\n')

text = ''.join(out)
print(text)
with open(Path(__file__).resolve().parent / 'logistic_v2_results.txt','w') as fh:
    fh.write(text)
