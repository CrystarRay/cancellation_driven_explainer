from figures import *
def draw():
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    cc=[('wiki','TGN'),('reddit','TGAT')];p=readtab('performance')
    f,aa=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
    for ax,c in zip(aa,cc):
        for name,color,tag in [('P6',colors[0],'P6'),('gradient_search',colors[1],'Grad. + search'),('owen_complete_search',colors[2],'Owen + search')]:
            row=scope(p,c).query('method==@name').iloc[0]
            ax.scatter(row.online_s,row.panel,s=75,color=color,zorder=3)
            ax.annotate(tag,(row.online_s,row.panel),xytext=((8,2) if name=='P6' else (0,8)),textcoords='offset points',ha='left' if name=='P6' else 'center',fontsize=10,color=color)
        ax.set(xscale='log',xlabel='Online time per explanation (seconds)',ylabel='Mean panel error');ax.margins(x=.33,y=.38);ax.set_title(label(c),loc='left',weight='bold');ax.grid(alpha=.15)
    f.savefig(ROOT/'slides/compute_focus.pdf',bbox_inches='tight');plt.close(f)
    f,aa=plt.subplots(1,2,figsize=(10,3.2),layout='constrained')
    for ax,c in zip(aa,cc):
        stats=[]
        for fpath in (ROOT/'runs/low').glob(f'{c[0]}_{c[1]}_*/traces.json'):
            rec=json.loads(fpath.read_text())['P6.8'];best=np.inf;traj=[]
            for j in range(3):
                best=min([best]+[r['error'] for r in rec if r['stage']==j]);traj.append(best)
            stats.append(traj)
        v=np.mean(stats,axis=0);ax.plot(range(3),v,'o-',lw=2.5,color=colors[0]);ax.set_xticks(range(3),['Initial','Round 1','Round 2']);ax.set_title(label(c),loc='left',weight='bold');ax.set_ylabel('Mean retained-logit error');ax.grid(alpha=.17)
    f.savefig(ROOT/'slides/search_focus.pdf',bbox_inches='tight');plt.close(f)
if __name__=='__main__':draw()
