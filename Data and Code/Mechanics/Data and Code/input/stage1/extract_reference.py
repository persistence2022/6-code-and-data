from pathlib import Path
import argparse,base64,hashlib,json,csv,math,urllib.request
import numpy as np
from datetime import datetime
ROOT=Path(__file__).resolve().parent/'reference'
COMMIT='da77a393569b6c5ddf7aa424e5b0a92d37eba833'
repo='mmrocze2/IEA-15-240-RWT'
sub='OpenFAST/IEA-15-240-RWT-Jacket_60m_water_depth/'
links='https://github.com/'+repo+'/blob/'+COMMIT+'/'
url='https://api.github.com/repos/'+repo+'/git/'
SOURCE='https://doi.org/10.5194/wes-8-807-2023'
files=['IEA-15-240-RWT-Jacket_ElastoDyn.dat','IEA-15-240-RWT-Jacket_ElastoDyn_tower.dat',
       'IEA-15-240-RWT-Jacket_HydroDyn.dat','IEA-15-240-RWT-Jacket_SubDyn.dat',
       'Jacket_SSI.txt','README.md','_IEA-15-240-RWT-Jacket.fst']
def getobj(q):
    with urllib.request.urlopen(urllib.request.Request(url+q,headers={'User-Agent':'Wind-Engineering-Reference-Audit/1.0'}),timeout=35)as s:
        return json.load(s)
def save(name,cols,data):
    with (ROOT/name).open('w',encoding='utf-8',newline='') as f:
        out=csv.writer(f);out.writerow(cols);out.writerows(data)
def main():
    ap=argparse.ArgumentParser()
    sel=ap.add_mutually_exclusive_group(required=True)
    sel.add_argument('--cache',type=Path)
    sel.add_argument('--fetch',action='store_true')
    a=ap.parse_args()
    ROOT.mkdir(exist_ok=True)
    tree=json.loads((a.cache/'tree.json').read_text('utf8')) if a.cache else getobj('trees/'+COMMIT+'?recursive=1')
    assert tree['sha']==COMMIT and not tree['truncated']
    nodes={o['path']:o for o in tree['tree']}
    lines={}; inventory=[]
    for n in files+['LICENSE']:
        key=(sub if n!='LICENSE' else '')+n
        o=nodes[key]
        if a.cache: b=(a.cache/(n if n!='LICENSE' else 'license.txt')).read_bytes()
        else: b=base64.b64decode(getobj('blobs/'+o['sha'])['content'])
        assert len(b)==o['size']
        assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==o['sha']
        inventory.append([n,links+key,o['sha'],len(b),hashlib.sha256(b).hexdigest()])
        if n=='LICENSE':(ROOT/'LICENSE.txt').write_bytes(b)
        else: lines[n]=b.decode('utf-8-sig',errors='replace').splitlines()
    save('reference_inputs.csv',['input','source_link','git_blob_id','bytes','sha256'],inventory)
    j=lines[files[3]]; ed=lines[files[0]]
    entries=lambda i,n,m:[v.split()[:m]for v in j[i-1:i+n-1]]
    xyz=entries(28,30,4); members=entries(76,63,6); props=entries(143,9,6)
    assert [int(x[0])for x in xyz]==list(range(1,31))
    assert all(r[3]==r[4] and r[5]=='1'for r in members)
    assert all(r.split()[4]=='1' for r in j[27:57])
    assert all('Jacket_SSI.txt'in r and r.split()[1:7]==6*['0'] for r in j[61:64])
    assert [int(r.split()[0])for r in j[61:64]]==[16,17,18]
    assert [r.split()[:7]for r in j[68:71]]==[[str(i)]+6*['1']for i in [1,2,3]]
    save('joints.csv',['ID','X_m','Y_m','Z_m'],xyz)
    save('members.csv',['ID','a','b','sectionA','sectionB','type'],members)
    save('properties.csv',['ID','E_Pa','G_Pa','rho_kg_m3','OD_m','wall_m'],props)
    k={r.split()[1]:float(r.split()[0])for r in lines['Jacket_SSI.txt'] if r and not r.startswith('!')}
    co=['x','y','z','tx','ty','tz']
    K=np.zeros((6,6))
    for i,u in enumerate(co):
        for b,v in enumerate(co):
            K[i,b]=k['K'+u+v]if i<=b else k['K'+v+u]
    assert np.all(np.linalg.eigvalsh(K)>0)
    save('pile_stiffness.csv',co,K)
    get=lambda s:float(next(l for l in ed if len(l.split())>=2 and l.split()[1]==s).split()[0])
    z0=get('TowerBsHt');zt=get('TowerHt')
    xyz=np.array(xyz,float)[:,1:]
    mass=[]
    for row in members:
        n,i,jj,part,_,_=map(int,row)
        L=np.linalg.norm(xyz[i-1]-xyz[jj-1])
        rho,od,t=map(float,props[part-1][3:6])
        mass.append([n,part,L,math.pi*t*(od-t)*rho*L/1000])
    save('mass_by_member.csv',['member','section','length_m','mass_t'],mass)
    tube=math.pi*0.05*(3-0.05)*7850/1000
    mTP=sum(float(r.split()[1]) for r in j[171:174])/1000
    summary=[('jacket_top_elevation','m',xyz[0,2]),('mudline_elevation','m',xyz[15,2]),
             ('nodal_height','m',xyz[0,2]-xyz[15,2]),('transition_height','m',z0-xyz[0,2]),
             ('transition_mass','t',mTP),('tower_base_elevation','m',z0),('tower_top_elevation','m',zt),
             ('tower_length','m',zt-z0),('frame_section_mass_all','t',sum(q[3]for q in mass)),
             ('frame_without_lower_stubs','t',sum(q[3]for q in mass if q[1]!=5)),
             ('half_embedded_65m','t',.5*tube*65),('half_total_66m','t',.5*tube*66),
             ('three_piles_total_66m','t',3*tube*66),('lump_Mxx','t',k['Mxx']/1000),
             ('head_ux_fixed_rotation','N/m',K[0,0]),('head_ux_zero_My','N/m',K[0,0]-K[0,4]**2/K[4,4]),
             ('coupling_factor','1',abs(K[0,4])/math.sqrt(K[0,0]*K[4,4]))]
    save('reference_checks.csv',['quantity','unit','value'],summary)
    print(SOURCE,len(xyz),'nodes',len(members),'members',len(props),'sections')
    for k,u,x in summary:print(k,round(x,6),u)
if __name__=='__main__':main()
