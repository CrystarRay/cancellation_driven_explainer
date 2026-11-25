from data import *
def run():
    rows=[]
    for f in sorted((ROOT/'tables/clocks').glob('*.json')):
        z=json.loads(f.read_text());rows.append(dict(dataset=z['dataset'],model=z['model'],seed=z['seed'],d=z['d'],k=z['k'],method=z['method'],first_query=z['queries'][0],cold_process_s=z['cold_process_s'],warm_online_s=np.mean(z['times'][1:]),amortized_four_s=z['amortized_four_s'],host_prepare_s=z['host_prepare'],worlds=np.mean(z['worlds']),backward=np.mean(z['backward']),peak_mib=z['peak_mib']))
    assert len(rows)==96
    pd.DataFrame(rows).to_csv(ROOT/'tables/baseline_serving.csv',index=False)
if __name__=='__main__':run()
