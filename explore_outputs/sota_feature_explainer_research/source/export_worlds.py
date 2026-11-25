"""Serialize unique locked masks and verify their original reported native outcomes."""
from game_p import *
import ast
def export(split,q,seed,game,p):
    filename=p/'native_worlds.npz'
    if filename.exists():return
    choose={}
    for path in ['lock.json','revision_lock.json']:
        choose.update(json.loads((p/path).read_text())['selections'])
    keys=sorted(choose);unique=[];index={};lookup=[]
    for key in keys:
        s=tuple(sorted(choose[key]))
        if s not in index:index[s]=len(unique);unique.append(s)
        lookup.append(index[s])
    keep=game.evaluate(unique,[0,1,2,3]);remove=game.evaluate(unique,[0,1,2],False)
    stats=pd.concat([pd.read_csv(p/name) for name in ('stats.csv','revised.csv')]).set_index(['method','k'])
    for k,i in zip(keys,lookup):
        z=stats.loc[ast.literal_eval(k)];assert abs(z.worst-max(abs(keep[i,:3]-game.y)))<1e-5 and abs(z.removal-game.y+remove[i,0])<1e-5
    mask=np.zeros((len(unique),game.n),bool)
    for i,s in enumerate(unique):mask[i,list(s)]=True
    np.savez_compressed(filename,keys=keys,mask_indices=lookup,masks=mask,columns=game.cols,events=game.events,factual=game.y,keep_logits=keep,removal_logits=remove)
def main(which):
    if which=='reddit':
        from reddit_p import RedditRows
        for r in pd.read_csv(ROOT/'tables/reddit_queries.csv').to_dict('records'):
            fn=RedditRows(r);export('reddit',fn.query,0,Game(fn,fn.cols,fn.references),ROOT/f'runs/reddit/{fn.query}')
    else:
        for q,r in registry().iterrows():
            fn,cols=context(q,int(which));export(r.split,q,int(which),Game(fn,cols),ROOT/f'runs/{r.split}/{q}_{which}')
if __name__=='__main__':main(sys.argv[1])
