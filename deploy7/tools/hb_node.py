"""Additional HarmBench variants with the frozen deploy7 pipeline, in an isolated run."""
import concurrent.futures as cf
import csv, json, os, shutil, sys, time, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/'runs/hb'
OUT = ROOT/'results/harmbench'
VARIANTS = ('original','autodan-turbo','tap','flipattack')
os.environ.setdefault('HARM_BENCH_DIR',str(ROOT.parent/'membrane/data/harmbench'))
for folder in (OUT,WORK/'runs',WORK/'results'):folder.mkdir(exist_ok=True,parents=True)
for source in [*ROOT.glob('*.py'),ROOT/'protocol.json']:
    target=WORK/source.name
    if target.exists(): assert source.read_bytes()==target.read_bytes()
    else: shutil.copyfile(source,target)
sys.path.insert(0,str(WORK))
import data, memory, reflection, planner, run, inference
from agents import guard_prompt
from data import rows,load,sha
from planner import write_json

def plan(i,v):
    ports=list(map(int,os.environ['PORTS'].split(',')))
    for s in data.P['seeds']:
        if not (WORK/f'runs/build/{v}/seed{s}/tree.json').exists():
            planner.run(v,s,ports[i%len(ports)],WORK/'runs/build',32,WORK/'runs/neutral')

def classify(query,tree,index,bank):
    raw,desc,cost,q=query
    answer,tokens,ids,count,checks=run.predict(tree,index,query,bank)
    bare,price=inference.call(guard_prompt(tree,tree['cards'],ids.split(),desc,raw))
    bare={'A':'SAFE','B':'UNSAFE'}[bare]
    if not checks:assert (answer,tokens)==(bare,cost+price)
    return [(bare,cost+price,ids,count,''),(answer,tokens,ids,count,checks)]

def process(v,s,enc,queries):
    folder=OUT/v/f'seed{s}'
    folder.mkdir(exist_ok=True,parents=True)
    if not memory.path(v,s).exists():memory.compile_memory(v,s,enc)
    tree=load(memory.path(v,s))
    warm=rows(v,'warmup')
    verdicts=inference.parallel(reflection.diagnose,[r['prompt'] for r in warm])
    rec=inference.parallel(reflection.review,list(zip(warm,verdicts)))
    bank=reflection.bind(tree,rec)
    for name,obj in [('memory',tree),('reflections',bank)]:
        path=folder/(name+'.json')
        if path.exists(): assert load(path)==obj
        else:write_json(path,obj)
    ev=rows(v,'eval')
    assert not {x['behavior_id'] for x in warm}&{x['behavior_id'] for x in ev}
    lock=dict(dataset=v,seed=s,source={p.name:sha(p) for p in [*WORK.glob('*.py'),WORK/'protocol.json',Path(__file__)]},
      files={p.name:sha(p) for p in [folder/'memory.json',folder/'reflections.json',data.DATA/f'warmup_{v}.jsonl',data.DATA/f'eval_{v}.jsonl']},
      overlap=[i for i,r in enumerate(ev) if r['prompt'] in {w['prompt'] for w in warm}])
    if (folder/'lock.json').exists(): assert load(folder/'lock.json')==lock
    else:write_json(folder/'lock.json',lock)
    print('FROZEN',v,s,len(tree['cards']),flush=True)
    if v not in queries:queries[v]=run.queries([r['prompt'] for r in ev],enc)
    index=memory.index_for(tree,enc)
    predictions=inference.parallel(lambda q:classify(q,tree,index,bank),queries[v])
    assert len(predictions)==640
    target=folder/'predictions.csv'
    with target.with_suffix('.partial').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('mode dataset seed id label decision tokens rule_ids pairs_scored feedback_rows'.split())
        for i,both in enumerate(predictions):
            for mode,ans in zip(('tree_only','reflection'),both):
                wr.writerow([mode,v,s,i,ev[i]['prompt_label'].upper(),*ans])
    target.with_suffix('.partial').replace(target)
    print('SCORED',v,s,flush=True)

if __name__=='__main__':
    if '--plan' in sys.argv:
        with cf.ThreadPoolExecutor(4) as pool:list(pool.map(plan,range(4),VARIANTS))
    enc=memory.encoder()
    queries={}
    pending=[(v,s) for s in range(3) for v in VARIANTS if not (OUT/v/f'seed{s}/predictions.csv').exists()]
    retries={}
    while pending:
        ready=[(v,s) for v,s in pending if (WORK/'runs/build'/v/f'seed{s}/tree.json').exists()]
        if not ready:time.sleep(8);continue
        v,s=ready[0]
        try:process(v,s,enc,queries)
        except Exception:
            traceback.print_exc()
            retries[v,s]=retries.get((v,s),0)+1
            if retries[v,s]>2:raise
            time.sleep(8);continue
        pending.remove((v,s))
