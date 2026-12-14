"""Bangun pratinjau statis (web/preview.html) dari templates/index.html tanpa server."""
import itertools, json, re, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import app as A
from build_web import ekspor

GRID = list(itertools.product([25, 50, 100, 150], [0.01, 0.02, 0.05], [1, 10]))
cl = A.app.test_client()


def jalan(v, k):
    return cl.post("/api/lab", json=dict(varian=v, n_centers=k[0], gamma=k[1], C=k[2])).get_json()


t = time.time()
DATA = {"meta": cl.get("/api/meta").get_json(), "model": {}, "lab": {}}
for v in A.THR:
    spec = ekspor(v)[0]
    spec["mu"] = np.round(A.G[v]["mu"], 5).tolist()
    spec["grup"] = A.G[v]["grup"]
    DATA["model"][v] = spec
    with ThreadPoolExecutor(4) as ex:
        DATA["lab"][v] = list(ex.map(lambda k: jalan(v, k), GRID))
    print(v, "lab selesai", round(time.time() - t), "detik")

SHIM = r"""const DATA=JSON.parse(document.getElementById('pv').textContent),sg=z=>1/(1+Math.exp(-z));
function xv(S,r){const x=[];S.log_cols.forEach((c,i)=>x.push((Math.sign(r[c])*Math.log1p(Math.abs(r[c]))-S.log_mean[i])/S.log_scale[i]));['age','day'].forEach((c,i)=>x.push((r[c]-S.num_mean[i])/S.num_scale[i]));x.push(r.pernah_dihubungi);Object.keys(S.cats).forEach(c=>S.cats[c].forEach(k=>x.push(r[c]===k?1:0)));return x}
function fwd(S,x){const ph=S.centers.map(c=>{let d=0;for(let i=0;i<x.length;i++){const t=x[i]-c[i];d+=t*t}return Math.exp(-S.gamma*d)});let z=S.rbf_b;ph.forEach((p,j)=>z+=S.rbf_w[j]*p);return[ph,sg(z)]}
const api=async(u,b)=>{if(u=='/api/meta')return DATA.meta;
 if(u=='/api/lab'){const d=r=>((r.n-b.n_centers)/150)**2+(Math.log10(r.gamma/b.gamma))**2+(Math.log10(r.C/b.C))**2;return DATA.lab[b.varian].reduce((a,r)=>d(r)<d(a)?r:a)}
 const S=DATA.model[b.varian],x=xv(S,b),[ph,p]=fwd(S,x);let l=S.lr_b;x.forEach((v,i)=>l+=S.lr_w[i]*v);
 const faktor=Object.entries(S.grup).map(([g,idx])=>{const xo=x.slice();idx.forEach(i=>xo[i]=S.mu[i]);return{f:g,e:p-fwd(S,xo)[1]}}).sort((a,c)=>Math.abs(c.e)-Math.abs(a.e)).slice(0,10);
 const neuron=ph.map((v,k)=>({id:k,phi:v,w:S.rbf_w[k],k:v*S.rbf_w[k]})).sort((a,c)=>Math.abs(c.k)-Math.abs(a.k)).slice(0,8);
 return{p,lr:sg(l),thr:DATA.meta.thr[b.varian],faktor,neuron,aktif:ph.filter(v=>v>.3).length,total:ph.length,phimax:Math.max(...ph),bias:S.rbf_b}};"""

h = open("templates/index.html", encoding="utf-8").read()
h = re.sub(r"const api=\(u,b\)=>fetch.*?\.then\(r=>r\.json\(\)\);", lambda m: SHIM, h, count=1, flags=re.S)
dark = re.search(r"@media\(prefers-color-scheme:dark\)\{:root\{(.*?)\}\}", h).group(1)
h = h.replace("@media(prefers-color-scheme:dark){:root{" + dark + "}}",
              '@media(prefers-color-scheme:dark){:root:not([data-theme="light"]){' + dark + '}}:root[data-theme="dark"]{' + dark + '}')
h = h.replace("width=device-width, initial-scale=1", "width=device-width, initial-scale=1, viewport-fit=cover")
h = h.replace("</style>", ".hero{padding-top:calc(34px + env(safe-area-inset-top,0px))}body{padding-bottom:env(safe-area-inset-bottom,0px)}</style>")
h = h.replace("<title>", '<meta name="claude:search" content="Dashboard web prediksi kesediaan nasabah bank berlangganan deposito berjangka dengan Radial Basis Function Neural Network: form prediksi, faktor pendorong, neuron RBF, kurva ROC dan Precision-Recall, lab hyperparameter, dan penjelasan arsitektur.">\n<title>', 1)
h = h.replace("berjalan dengan model Python asli dari proyek Anda.", "pratinjau statis; versi Flask memakai model Python langsung.")
h = h.replace("Latih ulang RBFNN dengan parameter pilihan Anda", "Pratinjau memakai hasil latih yang sudah dihitung untuk konfigurasi terdekat; versi Flask melatih ulang sungguhan. Parameter")
h = h.replace("</body>", '<script type="application/json" id="pv">' + json.dumps(DATA, separators=(",", ":")) + "</script>\n</body>")
# data harus ada sebelum skrip utama
h = h.replace('<script type="application/json" id="pv">', "@@PV@@", 1)
pv = re.search(r"@@PV@@.*?</script>", h, re.S).group(0).replace("@@PV@@", '<script type="application/json" id="pv">')
h = re.sub(r"@@PV@@.*?</script>\n", "", h, flags=re.S).replace("<script>\nconst $=", pv + "\n<script>\nconst $=", 1)
open("web/preview.html", "w", encoding="utf-8").write(h)
print("web/preview.html", len(h) // 1024, "KB")
