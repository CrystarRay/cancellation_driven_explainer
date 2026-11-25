"""Bounded G2 repair: the original tournament component filter screened pairs on retention only."""
from control3 import *
import shutil,run3
def main():
    for ph in ['combine','refine']:
        shutil.move(OUT/'runs'/ph,OUT/'runs'/(ph+'_first'))
        shutil.copyfile(OUT/f'locks/{ph}.json',OUT/f'locks/{ph}_first.json')
        shutil.copyfile(OUT/f'tables/{ph}_summary.csv',OUT/f'tables/{ph}_first_summary.csv')
    shutil.copyfile(OUT/'RESEARCH_STATE.json',OUT/'tables/first_controller.json')
    lock=read('locks/combine_first.json');win=Policy(**lock['variants']['winner'])
    df=summary('tournament').groupby('method').attain.mean()
    if df['D_pair']<=df[lock['winner']]:raise ValueError('No complementary suppression evidence')
    lock.update(rationale='The two-feature move had higher tournament floor attainment. The first admission filter checked this move on retention alone.',variants={'winner':asdict(win),'component':asdict(VAR['D_pair']),'combined':asdict(replace(win,move='pair'))})
    write('locks/combine.json',lock)
    record('G2.screen','REPAIR','A complement can improve suppression while costing retention.','The initial screen tested two-feature moves on the wrong endpoint for this rationale. Preserved first combination and refinement runs.','three-arm component comparison',retry=1)
    run3.run('combine');combine();run3.run('refine');refine()
if __name__=='__main__':main()
