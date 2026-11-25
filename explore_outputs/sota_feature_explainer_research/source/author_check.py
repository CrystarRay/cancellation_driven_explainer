from p_core import *
import importlib.util
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
qc=load('p_owen_check',s4.published.__file__.replace('published.py','qualify_published.py'))
qc.ROOT=ROOT;qc.restricted_games()
auth=load('p_lrp',Path.home()/'.cache/project_p_memexplainer/modules/attribution.py')
net,ck=native.net_record(11);cell=net.memory_updater.memory_updater
gen=torch.Generator().manual_seed(404);x=torch.randn((3,688),generator=gen,dtype=torch.double);h=torch.randn((3,172),generator=gen,dtype=torch.double)
cx,ch=auth.lrp_grucell_contrib_full(x,h,cell)
write('tables/mem_module.json',dict(max_conservation_error=float((cx.sum(1)+ch.sum(1)-cell(x,h)).abs().max()),samples=3,checkpoint=ck['sha256'],meaning='component-only signed preactivation allocation on frozen GRU; test operands are numerical fixtures'))
