import pandas as pd, ast
from scipy import stats

DF = pd.read_csv('average_speeds.csv')

def parse_vec(s):
    try:
        if pd.isna(s):
            return []
        s = s.strip()
        if s == '[]':
            return []
        return [int(float(x)) for x in ast.literal_eval(s)]
    except Exception:
        return []

vecs = DF['vector representation'].apply(parse_vec)
DF['bind_count'] = vecs.apply(sum)
DF['hang'] = DF['average hang time fraction'].astype(float)
DF['avg_speed'] = DF['average speed through pore'].astype(float)

pearson = stats.pearsonr(DF['bind_count'], DF['hang'])
spearman = stats.spearmanr(DF['bind_count'], DF['hang'])
pearson_speed = stats.pearsonr(DF['bind_count'], DF['avg_speed'])

thr = DF['hang'].quantile(0.75)
prop = DF.assign(top=(DF['hang']>=thr)).groupby('bind_count')['top'].agg(['sum','count'])
prop['prop_top'] = prop['sum']/prop['count']

group = DF.groupby('bind_count')['hang'].agg(['count','mean','median']).sort_index()

print('pearson_bind_hang: {:.4f}, p={:.3g}'.format(pearson[0], pearson[1]))
print('spearman_bind_hang: {:.4f}, p={:.3g}'.format(spearman.correlation, spearman.pvalue))
print('pearson_bind_avg_speed: {:.4f}, p={:.3g}'.format(pearson_speed[0], pearson_speed[1]))
print('\nTop-quartile hang threshold: {:.6f}'.format(thr))
print('\nGroup counts and mean hang:')
for idx,row in group.iterrows():
    print(' count={} -> n={}, mean={:.4f}, median={:.4f}'.format(idx,row['count'],row['mean'],row['median']))

print('\nProportion top-quartile by bind_count:')
for idx,row in prop.iterrows():
    print(' count={} -> n={}, prop_top={:.3f}'.format(idx,int(row['count']),row['prop_top']))

# simple ANOVA p-value (Kruskal)
groups = [g['hang'].values for name,g in DF.groupby('bind_count') if len(g)>1]
kw = stats.kruskal(*groups)
print('\nKruskal-Wallis H={:.3f}, p={:.3g}'.format(kw.statistic, kw.pvalue))
