"""Join independently executed stages and regenerate the complete benchmark outputs."""
from pathlib import Path
import time,sys,subprocess
D=Path(__file__).resolve().parents[1]
def count(pattern):return sum(1 for _ in D.glob(pattern))
def call(script,*args):
    subprocess.run([sys.executable,str(D/'source'/script),*args],check=True)
def await_files(requirements):
    while True:
        missing={p:(count(p),n) for p,n in requirements if count(p)!=n}
        if not missing:return
        print(time.strftime('%FT%T'),missing,flush=True)
        time.sleep(30)
def main():
    await_files([('runs/main/*/other_refs/measurements.json',128),('runs/main/*/owen/metrics.csv',128)])
    call('panel_b.py','finish')
    await_files([('runs/main/*/greedy/metrics.csv',128),('runs/main/*/high/attempts.json',16),('runs/main/*/paths/metrics.csv',128),('runs/main/*/core/metrics.csv',128),('runs/main/*/medium/metrics.csv',128),('runs/main/*/ig64/metrics.csv',128),('runs/main/*/mixture/metrics.csv',128),('runs/fresh/*/owen/metrics.csv',8),('runs/main/*/clocks.csv',128),('tables/cold_native.csv',1),('tables/extra_isolated_clocks.csv',1),('tables/isolated_clocks.csv',1),('tables/probes_*.csv',10)])
    for script in ['analyze_b.py','details_b.py','multiplicity_b.py','figures_b.py','report_b.py','check_b.py']:call(script)
    call('state_b.py','--final')
if __name__=='__main__':main()
