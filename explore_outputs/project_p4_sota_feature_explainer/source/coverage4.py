"""Attach structural path depth to independent results without using outcomes for enrollment."""
from core4 import *
def main():
    recs=[r for r in read('COHORT_MANIFEST.json') if r['dataset']=='wiki' and r['split']=='test']
    rows=sum([c3.checks.depth(r) for r in recs],[]);depth=pd.DataFrame(rows);table('confirmed_depths.csv',depth)
    z=pd.read_csv(OUT/'tables/by_query.csv');z=z[(z.dataset=='wiki')&z.method.isin(['P2','P3','P4','matched'])]
    z=z.merge(depth.groupby('query').max_depth.max(),on='query')
    table('depth_outcomes.csv',z[['query','method','max_depth','panel','unseen','suppression']])
if __name__=='__main__':main()
