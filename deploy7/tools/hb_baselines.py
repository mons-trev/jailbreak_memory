"""Run the four additional HarmBench settings using local Membrane and vLLM."""
import concurrent.futures as cf
import http.client, json, os, subprocess, sys, threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/hb/mbr'
VARIANTS=['original','autodan-turbo','tap','flipattack']
PORTS=list(map(int,os.environ['PORTS'].split(',')))
class Relay(BaseHTTPRequestHandler):
    def forward(self):
        conn=http.client.HTTPConnection('127.0.0.1',self.server.gpu,timeout=600)
        body=None
        if self.command=='POST':
            data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            data['seed']=self.server.seed
            body=json.dumps(data).encode()
        conn.request(self.command,self.path,body,{'Content-Type':'application/json'})
        r=conn.getresponse()
        payload=r.read()
        self.send_response(r.status)
        self.send_header('Content-type',r.getheader('Content-Type','application/json'))
        self.send_header('Content-length',str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)
        conn.close()
    do_GET=do_POST=forward
    def log_message(self,*args): pass

def job(item):
    i,v,s=item
    folder=BASE/v/f'seed{s}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'predictions.csv').exists():return
    gpu=PORTS[(i+s)%len(PORTS)]
    with ThreadingHTTPServer(('127.0.0.1',0),Relay) as server:
        server.seed,server.gpu=s,gpu
        threading.Thread(target=server.serve_forever,daemon=True).start()
        cmd=[sys.executable,str(ROOT/'baseline/run.py'),'--output',str(BASE),'--dataset',v,'--seed',str(s),
             '--chat-url',f'http://127.0.0.1:{server.server_port}/v1','--embedding-url',os.environ['EMBED_URL']]
        if list(folder.glob('**/train/**/summary.json')): cmd+=['--phase','eval']
        with (folder/'driver.log').open('a') as f:
            rc=subprocess.call(cmd,stdout=f,stderr=subprocess.STDOUT)
        print(v,s,rc,flush=True)
        server.shutdown()
        if rc:raise RuntimeError(f'Inspect {folder}')
if __name__=='__main__':
    with cf.ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(job,[(i,v,s) for i,v in enumerate(VARIANTS) for s in range(3)]))
